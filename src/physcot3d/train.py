"""PhysCoT-3D v2 trainer: trains a single method/seed with CosineAnnealingLR,
gradient clipping, early stopping, and (for PhysCoT) composite physics,
orthogonality, and SE(3) consistency losses.

Outputs go exclusively to checkpoints/v2/ and results/v2/logs/.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from physcot3d import CLASS_NAMES, METHODS
from physcot3d.data import TrajectoryDataset, apply_random_se3
from physcot3d.losses import (
    compute_phys_supervision_loss,
    compute_se3_consistency_loss,
    compute_slot_orthogonality_loss,
)
from physcot3d.model import PhysCoTModel

ROOT = Path(__file__).resolve().parents[2]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_split(model: PhysCoTModel, loader: DataLoader, device: str) -> float:
    was_training = model.training
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            p, t, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            logits = model(p, t)
            correct += (logits.argmax(-1) == y).sum().item()
            total += y.numel()
    model.train(was_training)
    return correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-per-class", type=int, default=1000)
    ap.add_argument("--val-per-class", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()

    _seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = TrajectoryDataset(args.train_per_class, T=args.seq_len, return_physics=True, seed=42)
    val_ds = TrajectoryDataset(args.val_per_class, T=args.seq_len, return_physics=True, seed=123)
    loader_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=args.method).to(device)
    trainable = list(model.trainable_parameters())
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[train:{args.method}:s{args.seed}] device={device} trainable={n_trainable:,} total={n_total:,}")

    opt = torch.optim.AdamW(trainable, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    log_dir = ROOT / "results" / "v2" / "logs"
    ckpt_dir = ROOT / "checkpoints" / "v2"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.method}_s{args.seed}_best.pt"

    history = []
    best_val = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    t_start = time.time()
    deadline = t_start + args.minutes * 60.0

    for epoch in range(args.epochs):
        model.train()
        running_loss, running_task, running_phys, running_orth, running_inv = 0.0, 0.0, 0.0, 0.0, 0.0
        running_correct, running_n = 0, 0

        for p, t, y, phys_targets in train_loader:
            p = p.to(device)
            t = t.to(device)
            y = y.to(device)
            phys_targets = phys_targets.to(device)

            if args.method == "PhysCoT":
                logits, aux = model(p, t, return_aux=True)
                p_rot = apply_random_se3(p)
                logits_rot, aux_rot = model(p_rot, t, return_aux=True)
                l_task = F.cross_entropy(logits, y)
                l_phys = compute_phys_supervision_loss(aux["phys_pred"], phys_targets)
                l_orth = compute_slot_orthogonality_loss(aux["post_lps"])
                l_inv = compute_se3_consistency_loss(logits, logits_rot, aux["post_lps"], aux_rot["post_lps"])
                loss = l_task + 0.2 * l_phys + 0.1 * l_orth + 0.5 * l_inv
                running_phys += l_phys.item() * y.numel()
                running_orth += l_orth.item() * y.numel()
                running_inv += l_inv.item() * y.numel()
            else:
                logits = model(p, t)
                l_task = F.cross_entropy(logits, y)
                loss = l_task

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()

            n_batch = y.numel()
            running_loss += loss.item() * n_batch
            running_task += l_task.item() * n_batch
            running_correct += (logits.argmax(-1) == y).sum().item()
            running_n += n_batch

        scheduler.step()
        val_acc = evaluate_split(model, val_loader, device)
        train_loss = running_loss / running_n
        train_acc = running_correct / running_n
        elapsed = time.time() - t_start

        entry = dict(
            epoch=epoch,
            train_loss=train_loss,
            task_loss=running_task / running_n,
            train_acc=train_acc,
            val_acc=val_acc,
            lr=scheduler.get_last_lr()[0],
            elapsed_sec=elapsed,
        )
        if args.method == "PhysCoT":
            entry.update(
                phys_loss=running_phys / running_n,
                orth_loss=running_orth / running_n,
                inv_loss=running_inv / running_n,
            )
        history.append(entry)
        print(
            f"[train:{args.method}:s{args.seed}] epoch={epoch} loss={train_loss:.4f} "
            f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} elapsed={elapsed:.0f}s"
        )

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "method": args.method,
                    "seed": args.seed,
                    "tokenizer": model.tokenizer.state_dict(),
                    "lps": model.lps.state_dict() if model.lps is not None else None,
                    "probes": model.probes.state_dict() if model.probes is not None else None,
                    "classifier": model.classifier.state_dict(),
                    "val_acc": val_acc,
                    "epoch": epoch,
                    "n_trainable_params": n_trainable,
                    "n_total_params": n_total,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= args.patience:
            print(f"[train:{args.method}:s{args.seed}] early stopping at epoch {epoch} (patience={args.patience})")
            break

        if time.time() > deadline:
            print(f"[train:{args.method}:s{args.seed}] time budget {args.minutes}m reached, stopping")
            break

    meta = dict(
        method=args.method,
        seed=args.seed,
        n_trainable_params=n_trainable,
        n_total_params=n_total,
        best_val_acc=best_val,
        best_epoch=best_epoch,
        wall_clock_sec=time.time() - t_start,
        device=device,
        history=history,
    )
    with open(log_dir / f"train_{args.method}_s{args.seed}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train:{args.method}:s{args.seed}] done, best_val_acc={best_val:.3f} (epoch {best_epoch})")


if __name__ == "__main__":
    main()
