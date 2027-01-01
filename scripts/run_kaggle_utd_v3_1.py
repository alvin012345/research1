"""Fast UTD-MHAD v3.1 Kaggle runner across 2 GPUs in parallel.

Runs ONLY UTD-MHAD (27-class, subject-disjoint) for 6 methods x 3 seeds (0, 1, 2):
  A_matched, NonLLM_Canon, C_Canon, D_Canon, PhysCoT_Canon, PhysCoT_Canon_LoRA
with epochs=120, patience=25, batch_size=16, minutes=8 per job.

Evaluates clean, se3_rotated, noisy (std=0.05), and dropout (15% joint dropout),
saves all outputs to results/v3_1/ and checkpoints/v3_1/, writes
RESULTS_UTD_V3_1.md and table_utd_v3_1.tex, and zips results/v3_1/ into
/kaggle/working/utd_v3_1_outputs.zip (or utd_v3_1_outputs.zip locally).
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

V3_1_METHODS = [
    "A_matched",
    "NonLLM_Canon",
    "C_Canon",
    "D_Canon",
    "PhysCoT_Canon",
    "PhysCoT_Canon_LoRA",
]


def _make_env(gpu_id: int | None) -> dict:
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{prev_pp}" if prev_pp else src_path
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def detect_utd_dir(explicit_dir: Optional[str]) -> Path:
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

    raise FileNotFoundError(
        "Could not find UTD-MHAD *_skeleton.mat files; pass --utd-dir explicitly."
    )


def _is_done(method: str, seed: int) -> bool:
    ckpt = ROOT / "checkpoints" / "v3_1" / "utd" / f"{method}_s{seed}_best.pt"
    log = ROOT / "results" / "v3_1" / "utd" / "logs" / f"train_{method}_s{seed}.json"
    return ckpt.exists() and log.exists()


def _train_cmd(method: str, seed: int, utd_dir: Path, args: argparse.Namespace) -> List[str]:
    return [
        sys.executable,
        "-m",
        "physcot3d.train",
        "--dataset",
        "utd",
        "--utd-dir",
        str(utd_dir),
        "--out-version",
        "v3_1",
        "--method",
        method,
        "--seed",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--batch-size",
        str(args.batch_size),
        "--minutes",
        str(args.minutes),
    ]


def _run_jobs(jobs: List[Tuple[str, int, List[str]]], n_gpus: int) -> None:
    if not jobs:
        return
    if n_gpus < 2:
        env = _make_env(None)
        for idx, (m, s, cmd) in enumerate(jobs, 1):
            print(f"[utd_v3_1] ({idx}/{len(jobs)}) {m} seed={s}", flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        return

    pending = list(jobs)
    active: dict[int, Tuple[subprocess.Popen, str, int]] = {}
    while pending or active:
        for gpu_id in range(n_gpus):
            if gpu_id not in active and pending:
                m, s, cmd = pending.pop(0)
                print(f"[utd_v3_1] GPU {gpu_id} <- {m} seed={s}", flush=True)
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
                    raise RuntimeError(f"[utd_v3_1] {m} seed={s} failed on GPU {gpu_id} (exit {ret})")
                print(f"[utd_v3_1] GPU {gpu_id} finished {m} seed={s}", flush=True)
                done_gpus.append(gpu_id)
        for gpu_id in done_gpus:
            del active[gpu_id]


def _zip_v3_1_outputs() -> Path:
    v3_1_dir = ROOT / "results" / "v3_1"
    kaggle_working = Path("/kaggle/working")
    zip_path = (
        (kaggle_working / "utd_v3_1_outputs.zip")
        if kaggle_working.exists()
        else (ROOT / "utd_v3_1_outputs.zip")
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(v3_1_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(ROOT))
    return zip_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utd-dir", type=str, default=None)
    ap.add_argument("--methods", nargs="+", default=V3_1_METHODS, choices=V3_1_METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    utd_path = detect_utd_dir(args.utd_dir)
    print(f"[utd_v3_1] detected {n_gpus} GPU(s); UTD-MHAD at {utd_path}", flush=True)

    # Warm up GPT-2 cache once before parallel jobs
    from transformers import GPT2Model

    print("[utd_v3_1] warming up gpt2 cache...", flush=True)
    GPT2Model.from_pretrained("gpt2")

    jobs = [
        (m, s, _train_cmd(m, s, utd_path, args))
        for m in args.methods
        for s in args.seeds
        if not (args.skip_existing and _is_done(m, s))
    ]
    _run_jobs(jobs, n_gpus)

    eval_env = _make_env(0 if n_gpus >= 1 else None)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "physcot3d.evaluate",
            "--dataset",
            "utd",
            "--utd-dir",
            str(utd_path),
            "--out-version",
            "v3_1",
            "--method",
            "all",
            "--batch-size",
            str(args.batch_size),
        ],
        cwd=ROOT,
        env=eval_env,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "physcot3d.report", "--dataset", "utd", "--out-version", "v3_1"],
        cwd=ROOT,
        env=eval_env,
        check=True,
    )

    zip_path = _zip_v3_1_outputs()
    print(f"[utd_v3_1] finished in {(time.time() - t0) / 60:.1f} min -> {zip_path}", flush=True)


if __name__ == "__main__":
    main()
