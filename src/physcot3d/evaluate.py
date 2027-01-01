"""Held-out evaluation for PhysCoT-3D v3 checkpoints across four test splits
(clean, se3_rotated, noisy, dropout), isolating GPU VRAM measurement per model
via explicit deletion + gc.collect() + empty_cache() + reset_peak_memory_stats().
"""
import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from physcot3d import CLASS_NAMES, METHODS
from physcot3d.data import TrajectoryDataset
from physcot3d.losses import compute_phys_supervision_loss
from physcot3d.model import PhysCoTModel
from physcot3d.utd_data import UTD_CLASS_NAMES, UTDMHADDataset

ROOT = Path(__file__).resolve().parents[2]
CKPT_PATTERN = re.compile(r"^(?P<method>.+)_s(?P<seed>\d+)_best\.pt$")


def _macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / num_classes)


def _eval_loader(
    model: PhysCoTModel,
    loader: DataLoader,
    class_names: List[str],
    device: str,
    measure_timing: bool = False,
) -> Tuple[Dict, torch.Tensor]:
    model.eval()
    n_classes = len(class_names)
    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    probe_losses: List[float] = []

    if measure_timing:
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= 3:
                    break
                model(batch[0].to(device), batch[1].to(device))
        if device == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

    with torch.no_grad():
        for batch in loader:
            p, t, y, phys_targets = (
                batch[0].to(device),
                batch[1].to(device),
                batch[2],
                batch[3].to(device),
            )
            if model.probes is not None:
                logits, aux = model(p, t, return_aux=True)
                if aux["phys_pred"] is not None:
                    probe_losses.append(compute_phys_supervision_loss(aux["phys_pred"], phys_targets).item())
            else:
                logits = model(p, t)
            all_preds.append(logits.argmax(-1).cpu())
            all_targets.append(y.cpu())

    latency_ms = None
    peak_vram_mb = None
    if measure_timing:
        if device == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        else:
            peak_vram_mb = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_samples = sum(x.numel() for x in all_targets)
        latency_ms = float(elapsed_ms / max(1, total_samples))

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    per_class = {}
    for c, name in enumerate(class_names):
        mask = targets == c
        if mask.any():
            per_class[name] = float((preds[mask] == c).float().mean().item())

    metrics = dict(
        accuracy=float((preds == targets).float().mean().item()),
        macro_f1=_macro_f1(preds, targets, n_classes),
        per_class_accuracy=per_class,
    )
    if probe_losses:
        metrics["probe_smooth_l1"] = float(sum(probe_losses) / len(probe_losses))
    if latency_ms is not None:
        metrics["latency_ms_per_sample"] = latency_ms
        metrics["peak_vram_mb"] = peak_vram_mb
    return metrics, preds


def _discover_checkpoints(ckpt_dir: Path, method_filter: str, seed_filter: int | None) -> List[Path]:
    paths = []
    for p in sorted(ckpt_dir.glob("*_best.pt")):
        m = CKPT_PATTERN.match(p.name)
        if not m:
            continue
        method = m.group("method")
        seed = int(m.group("seed"))
        if method_filter != "all" and method != method_filter:
            continue
        if seed_filter is not None and seed != seed_filter:
            continue
        paths.append(p)
    return paths


def evaluate_checkpoint(
    ckpt_path: Path,
    splits: Dict[str, DataLoader],
    class_names: List[str],
    default_joints: int,
    device: str,
) -> Dict:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    method = ckpt["method"]
    seed = int(ckpt["seed"])
    num_classes = int(ckpt.get("num_classes", len(class_names)))
    num_joints = int(ckpt.get("num_joints", default_joints))

    model = PhysCoTModel(num_classes=num_classes, method=method, num_joints=num_joints).to(device)
    model.tokenizer.load_state_dict(ckpt["tokenizer"])
    if model.lps is not None and ckpt.get("lps") is not None:
        model.lps.load_state_dict(ckpt["lps"])
    if model.probes is not None and ckpt.get("probes") is not None:
        model.probes.load_state_dict(ckpt["probes"])
    if ckpt.get("lora") is not None:
        model.load_lora_state_dict(ckpt["lora"])
    model.classifier.load_state_dict(ckpt["classifier"])
    model.eval()

    n_trainable = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())

    split_results = {}
    split_preds = {}
    for split_name, loader in splits.items():
        metrics, preds = _eval_loader(
            model,
            loader,
            class_names,
            device,
            measure_timing=(split_name == "clean"),
        )
        split_results[split_name] = metrics
        split_preds[split_name] = preds

    se3_agreement = float((split_preds["clean"] == split_preds["se3_rotated"]).float().mean().item())
    clean_metrics = split_results["clean"]

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return dict(
        method=method,
        seed=seed,
        n_trainable_params=n_trainable,
        n_total_params=n_total,
        best_val_acc_at_checkpoint=float(ckpt["val_acc"]),
        checkpoint_epoch=int(ckpt["epoch"]),
        latency_ms_per_sample=clean_metrics["latency_ms_per_sample"],
        peak_vram_mb=clean_metrics["peak_vram_mb"],
        se3_pred_agreement=se3_agreement,
        splits=split_results,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synth", choices=["synth", "utd"])
    ap.add_argument("--utd-dir", type=str, default=None)
    ap.add_argument("--out-version", type=str, default="v3")
    ap.add_argument("--method", default="all", choices=METHODS + ["all"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--test-per-class", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = ROOT / "checkpoints" / args.out_version / args.dataset
    out_dir = ROOT / "results" / args.out_version / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts = _discover_checkpoints(ckpt_dir, args.method, args.seed)
    if not ckpts:
        raise FileNotFoundError(f"No matching checkpoints found in {ckpt_dir}")

    if args.dataset == "synth":
        class_names = CLASS_NAMES
        default_joints = 1
        split_datasets = {
            "clean": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.01, seed=7),
            "se3_rotated": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.01, se3_transform=True, seed=7),
            "noisy": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.08, seed=7),
            "dropout": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.01, dropout_rate=0.15, seed=7),
        }
    else:
        if not args.utd_dir:
            raise ValueError("--utd-dir is required when --dataset utd")
        class_names = UTD_CLASS_NAMES
        default_joints = 20
        split_datasets = {
            "clean": UTDMHADDataset(args.utd_dir, split="test", T=args.seq_len, noise_std=0.0, seed=7),
            "se3_rotated": UTDMHADDataset(args.utd_dir, split="test", T=args.seq_len, noise_std=0.0, se3_transform=True, seed=7),
            "noisy": UTDMHADDataset(args.utd_dir, split="test", T=args.seq_len, noise_std=0.05, seed=7),
            "dropout": UTDMHADDataset(args.utd_dir, split="test", T=args.seq_len, noise_std=0.0, dropout_rate=0.15, seed=7),
        }

    splits = {name: DataLoader(ds, batch_size=args.batch_size) for name, ds in split_datasets.items()}

    for ckpt_path in ckpts:
        result = evaluate_checkpoint(ckpt_path, splits, class_names, default_joints, device)
        out_path = out_dir / f"eval_{result['method']}_s{result['seed']}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        s = result["splits"]
        print(
            f"[eval:{args.dataset}:{result['method']}:s{result['seed']}] "
            f"clean={s['clean']['accuracy']:.3f} se3={s['se3_rotated']['accuracy']:.3f} "
            f"noisy={s['noisy']['accuracy']:.3f} drop={s['dropout']['accuracy']:.3f} "
            f"lat={result['latency_ms_per_sample']:.3f}ms/sample vram={result['peak_vram_mb']:.1f}MB"
        )


if __name__ == "__main__":
    main()
