"""Held-out evaluation (spec Sec. 11.4 Stage 5): loads the best checkpoint for
a method and reports test accuracy + per-class accuracy on a seed disjoint
from train/val.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from physcot3d import CLASS_NAMES
from physcot3d.data import TrajectoryDataset
from physcot3d.model import PhysCoTModel

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--test-per-class", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = ROOT / "checkpoints" / f"{args.method}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=args.method).to(device)
    model.tokenizer.load_state_dict(ckpt["tokenizer"])
    if model.lps is not None:
        model.lps.load_state_dict(ckpt["lps"])
    model.classifier.load_state_dict(ckpt["classifier"])
    model.eval()

    test_ds = TrajectoryDataset(args.test_per_class, T=args.seq_len, seed=7)  # disjoint seed, spec Sec. 5.5
    loader = DataLoader(test_ds, batch_size=args.batch_size)

    n_classes = len(CLASS_NAMES)
    correct = torch.zeros(n_classes)
    total = torch.zeros(n_classes)
    overall_correct, overall_total = 0, 0
    with torch.no_grad():
        for p, t, y in loader:
            p, t, y = p.to(device), t.to(device), y.to(device)
            pred = model(p, t).argmax(-1).cpu()
            y_cpu = y.cpu()
            for c in range(n_classes):
                mask = y_cpu == c
                total[c] += mask.sum()
                correct[c] += (pred[mask] == c).sum()
            overall_correct += (pred == y_cpu).sum().item()
            overall_total += y_cpu.numel()

    per_class = {CLASS_NAMES[c]: (correct[c] / total[c]).item() for c in range(n_classes)}
    result = dict(
        method=args.method,
        test_accuracy=overall_correct / overall_total,
        per_class_accuracy=per_class,
        best_val_acc_at_checkpoint=ckpt["val_acc"],
        checkpoint_epoch=ckpt["epoch"],
    )
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / f"eval_{args.method}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
