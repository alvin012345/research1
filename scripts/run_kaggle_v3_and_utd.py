"""Overnight Kaggle v3 + UTD-MHAD runner with automatic 2-GPU parallelization.

Stage 1 (Synthetic-3D v3):
  NonLLM_Robust, A_matched, C_Robust, D, PhysCoT_Robust, PhysCoT_LoRA (3 seeds)
  -> evaluate across clean / se3_rotated / noisy / dropout
  -> RESULTS_SYNTH_V3.md & table_synth_v3.tex
  -> physcot3d.verifier (verifier_results.json, VERIFIER.md, table_verifier.tex)

Stage 2 (UTD-MHAD 27-class 20-joint skeleton):
  Auto-detects *_skeleton.mat under --utd-dir or /kaggle/input/
  NonLLM_Robust, A, A_matched, B, C_Robust, D, PhysCoT_Robust, PhysCoT_LoRA (3 seeds)
  -> evaluate across clean / se3_rotated / noisy / dropout
  -> RESULTS_UTD.md & table_utd.tex

Finally packages all of results/v3/ into /kaggle/working/v3_outputs.zip
(or v3_outputs.zip locally).
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGE1_METHODS = ["NonLLM_Robust", "A_matched", "C_Robust", "D", "PhysCoT_Robust", "PhysCoT_LoRA"]
STAGE2_METHODS = ["NonLLM_Robust", "A", "A_matched", "B", "C_Robust", "D", "PhysCoT_Robust", "PhysCoT_LoRA"]


def _make_env(gpu_id: int | None) -> dict:
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{prev_pp}" if prev_pp else src_path
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def detect_utd_dir(explicit_dir: Optional[str]) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    candidates.append(Path("/kaggle/input/human-action-recognition-dataset"))
    candidates.append(ROOT / "data")

    for cand in candidates:
        if cand.exists() and any(cand.rglob("*_skeleton.mat")):
            return cand

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for child in sorted(kaggle_input.iterdir()):
            if child.is_dir() and any(child.rglob("*_skeleton.mat")):
                return child
    return None


def _is_done(dataset: str, method: str, seed: int) -> bool:
    ckpt = ROOT / "checkpoints" / "v3" / dataset / f"{method}_s{seed}_best.pt"
    log = ROOT / "results" / "v3" / dataset / "logs" / f"train_{method}_s{seed}.json"
    return ckpt.exists() and log.exists()


def _train_cmd(
    dataset: str,
    method: str,
    seed: int,
    epochs: int,
    minutes: float,
    patience: int,
    batch_size: int,
    utd_dir: Optional[Path] = None,
) -> List[str]:
    cmd = [
        sys.executable,
        "-m",
        "physcot3d.train",
        "--dataset",
        dataset,
        "--method",
        method,
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--minutes",
        str(minutes),
        "--patience",
        str(patience),
        "--batch-size",
        str(batch_size),
    ]
    if utd_dir is not None:
        cmd += ["--utd-dir", str(utd_dir)]
    return cmd


def _run_jobs(jobs: List[Tuple[str, int, List[str]]], n_gpus: int, label: str) -> None:
    if not jobs:
        return
    if n_gpus < 2:
        env = _make_env(None)
        for idx, (m, s, cmd) in enumerate(jobs, 1):
            print(f"[{label}] ({idx}/{len(jobs)}) {m} seed={s}", flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        return

    pending = list(jobs)
    active: dict[int, Tuple[subprocess.Popen, str, int]] = {}
    while pending or active:
        for gpu_id in range(n_gpus):
            if gpu_id not in active and pending:
                m, s, cmd = pending.pop(0)
                print(f"[{label}] GPU {gpu_id} <- {m} seed={s}", flush=True)
                proc = subprocess.Popen(cmd, cwd=ROOT, env=_make_env(gpu_id))
                active[gpu_id] = (proc, m, s)
        time.sleep(2.0)
        done_gpus = []
        for gpu_id, (proc, m, s) in active.items():
            ret = proc.poll()
            if ret is not None:
                if ret != 0:
                    for op, _, _ in active.values():
                        if op.poll() is None:
                            op.terminate()
                    raise RuntimeError(f"[{label}] {m} seed={s} failed on GPU {gpu_id} (exit {ret})")
                print(f"[{label}] GPU {gpu_id} finished {m} seed={s}", flush=True)
                done_gpus.append(gpu_id)
        for gpu_id in done_gpus:
            del active[gpu_id]


def _zip_v3_outputs() -> Path:
    v3_dir = ROOT / "results" / "v3"
    kaggle_working = Path("/kaggle/working")
    zip_path = (kaggle_working / "v3_outputs.zip") if kaggle_working.exists() else (ROOT / "v3_outputs.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(v3_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(ROOT))
    return zip_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utd-dir", type=str, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--stage", default="both", choices=["both", "1", "2"])
    args = ap.parse_args()

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    print(f"[v3_runner] detected {n_gpus} GPU(s)", flush=True)

    # Warm up GPT-2 Hugging Face cache once before launching parallel workers
    from transformers import GPT2Model

    print("[v3_runner] warming up gpt2 Hugging Face cache...", flush=True)
    GPT2Model.from_pretrained("gpt2")

    eval_env = _make_env(0 if n_gpus >= 1 else None)

    if args.stage in ("both", "1"):
        s1_jobs = [
            (
                m,
                s,
                _train_cmd("synth", m, s, epochs=40, minutes=12.0, patience=8, batch_size=args.batch_size),
            )
            for m in STAGE1_METHODS
            for s in args.seeds
            if not (args.skip_existing and _is_done("synth", m, s))
        ]
        _run_jobs(s1_jobs, n_gpus, "stage1_synth")
        subprocess.run(
            [sys.executable, "-m", "physcot3d.evaluate", "--dataset", "synth", "--method", "all"],
            cwd=ROOT,
            env=eval_env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "physcot3d.report", "--dataset", "synth"],
            cwd=ROOT,
            env=eval_env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "physcot3d.verifier"],
            cwd=ROOT,
            env=eval_env,
            check=True,
        )

    if args.stage in ("both", "2"):
        utd_path = detect_utd_dir(args.utd_dir)
        if utd_path is None:
            print("[v3_runner] WARNING: UTD-MHAD *_skeleton.mat not found; skipping Stage 2", flush=True)
        else:
            print(f"[v3_runner] detected UTD-MHAD at {utd_path}", flush=True)
            s2_jobs = [
                (
                    m,
                    s,
                    _train_cmd(
                        "utd",
                        m,
                        s,
                        epochs=50,
                        minutes=10.0,
                        patience=10,
                        batch_size=args.batch_size,
                        utd_dir=utd_path,
                    ),
                )
                for m in STAGE2_METHODS
                for s in args.seeds
                if not (args.skip_existing and _is_done("utd", m, s))
            ]
            _run_jobs(s2_jobs, n_gpus, "stage2_utd")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "physcot3d.evaluate",
                    "--dataset",
                    "utd",
                    "--utd-dir",
                    str(utd_path),
                    "--method",
                    "all",
                ],
                cwd=ROOT,
                env=eval_env,
                check=True,
            )
            subprocess.run(
                [sys.executable, "-m", "physcot3d.report", "--dataset", "utd"],
                cwd=ROOT,
                env=eval_env,
                check=True,
            )

    zip_path = _zip_v3_outputs()
    print(f"[v3_runner] all stages completed in {(time.time() - t0) / 60:.1f} min -> {zip_path}", flush=True)


if __name__ == "__main__":
    main()
