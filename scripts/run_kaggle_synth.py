"""Full Synthetic-3D v2 experiment runner for single-GPU or 2xT4 Kaggle setups.

Runs all 7 methods x 3 seeds (21 runs total), automatically parallelizing
across GPUs when torch.cuda.device_count() >= 2, then runs evaluation across
all 4 test splits and writes RESULTS_V2.md + table_synth.tex.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physcot3d import METHODS  # noqa: E402


def _make_env(gpu_id: int | None) -> dict:
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{prev_pp}" if prev_pp else src_path
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def _is_done(method: str, seed: int) -> bool:
    ckpt = ROOT / "checkpoints" / "v2" / f"{method}_s{seed}_best.pt"
    log = ROOT / "results" / "v2" / "logs" / f"train_{method}_s{seed}.json"
    return ckpt.exists() and log.exists()


def _train_cmd(method: str, seed: int, args: argparse.Namespace) -> List[str]:
    return [
        sys.executable,
        "-m",
        "physcot3d.train",
        "--method",
        method,
        "--seed",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--minutes",
        str(args.minutes),
        "--batch-size",
        str(args.batch_size),
    ]


def _run_parallel_multi_gpu(jobs: List[Tuple[str, int]], n_gpus: int, args: argparse.Namespace) -> None:
    pending = list(jobs)
    active: dict[int, Tuple[subprocess.Popen, str, int]] = {}

    while pending or active:
        for gpu_id in range(n_gpus):
            if gpu_id not in active and pending:
                method, seed = pending.pop(0)
                print(f"[kaggle_runner] GPU {gpu_id} <- {method} seed={seed}", flush=True)
                proc = subprocess.Popen(_train_cmd(method, seed, args), cwd=ROOT, env=_make_env(gpu_id))
                active[gpu_id] = (proc, method, seed)

        time.sleep(2.0)
        finished = []
        for gpu_id, (proc, method, seed) in active.items():
            ret = proc.poll()
            if ret is not None:
                if ret != 0:
                    for other_proc, _, _ in active.values():
                        if other_proc.poll() is None:
                            other_proc.terminate()
                    raise RuntimeError(f"Training failed for {method} seed={seed} on GPU {gpu_id} (exit {ret})")
                print(f"[kaggle_runner] GPU {gpu_id} finished {method} seed={seed}", flush=True)
                finished.append(gpu_id)
        for gpu_id in finished:
            del active[gpu_id]


def _run_sequential(jobs: List[Tuple[str, int]], args: argparse.Namespace) -> None:
    env = _make_env(None)
    for idx, (method, seed) in enumerate(jobs, 1):
        print(f"[kaggle_runner] ({idx}/{len(jobs)}) {method} seed={seed}", flush=True)
        subprocess.run(_train_cmd(method, seed, args), cwd=ROOT, env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    jobs = [
        (m, s)
        for m in args.methods
        for s in args.seeds
        if not (args.skip_existing and _is_done(m, s))
    ]
    n_gpus = torch.cuda.device_count()
    print(f"[kaggle_runner] detected {n_gpus} GPU(s); {len(jobs)} training job(s) queued", flush=True)

    t0 = time.time()
    if jobs:
        if n_gpus >= 2:
            if any(m != "NonLLM" for m, _ in jobs):
                from transformers import GPT2Model

                GPT2Model.from_pretrained("gpt2")
            _run_parallel_multi_gpu(jobs, n_gpus, args)
        else:
            _run_sequential(jobs, args)

    env = _make_env(0 if n_gpus >= 1 else None)
    print("[kaggle_runner] running held-out evaluation across all splits", flush=True)
    subprocess.run([sys.executable, "-m", "physcot3d.evaluate", "--method", "all"], cwd=ROOT, env=env, check=True)

    print("[kaggle_runner] generating Markdown + IEEE LaTeX report", flush=True)
    subprocess.run([sys.executable, "-m", "physcot3d.report"], cwd=ROOT, env=env, check=True)
    print(f"[kaggle_runner] completed in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
