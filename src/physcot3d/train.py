"""Stage 0/1 pilot trainer (spec Sec. 11.4): backbone frozen throughout, only
the tokenizer/LPS/classifier are optimized. Bounded by wall-clock minutes so
an unattended overnight run has a predictable resource footprint.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from physcot3d import CLASS_NAMES
from physcot3d.data import TrajectoryDataset
from physcot3d.model import PhysCoTModel

ROOT = Path(__file__).resolve().parents[2]


def evaluate_split(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for p, t, y in loader:
            p, t, y = p.to(device), t.to(device), y.to(device)
            logits = model(p, t)
            correct += (logits.argmax(-1) == y).sum().item()
            total += y.numel()
    model.train()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--max-epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-per-class", type=int, default=1000)
    ap.add_argument("--val-per-class", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    train_ds = TrajectoryDataset(args.train_per_class, T=args.seq_len, seed=42)
    val_ds = TrajectoryDataset(args.val_per_class, T=args.seq_len, seed=123)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=args.method).to(device)
    trainable = list(model.trainable_parameters())
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[train:{args.method}] device={device} trainable_params={n_trainable:,} total_params={n_total:,}")

    opt = torch.optim.AdamW(trainable, lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)

    history = []
    best_val = -1.0
    t_start = time.time()
    deadline = t_start + args.minutes * 60

    for epoch in range(args.max_epochs):
        running_loss, running_correct, running_n = 0.0, 0, 0
        for p, t, y in train_loader:
            p, t, y = p.to(device), t.to(device), y.to(device)
            logits = model(p, t)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += loss.item() * y.numel()
            running_correct += (logits.argmax(-1) == y).sum().item()
            running_n += y.numel()

        val_acc = evaluate_split(model, val_loader, device)
        train_loss = running_loss / running_n
        train_acc = running_correct / running_n
        elapsed = time.time() - t_start
        history.append(
            dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc, val_acc=val_acc, elapsed_sec=elapsed)
        )
        print(f"[train:{args.method}] epoch={epoch} loss={train_loss:.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f} elapsed={elapsed:.0f}s")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "method": args.method,
                    "tokenizer": model.tokenizer.state_dict(),
                    "lps": model.lps.state_dict() if model.lps is not None else None,
                    "classifier": model.classifier.state_dict(),
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                ROOT / "checkpoints" / f"{args.method}_best.pt",
            )

        if time.time() > deadline:
            print(f"[train:{args.method}] time budget of {args.minutes} min reached, stopping")
            break

    meta = dict(
        method=args.method,
        n_trainable_params=n_trainable,
        n_total_params=n_total,
        best_val_acc=best_val,
        wall_clock_sec=time.time() - t_start,
        device=device,
        history=history,
    )
    with open(ROOT / "results" / "logs" / f"train_{args.method}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train:{args.method}] done, best_val_acc={best_val:.3f}")


if __name__ == "__main__":
    main()
