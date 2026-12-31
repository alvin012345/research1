"""Deterministic Physical Consistency Verifier and Counterfactual Benchmark.

Provides:
  - DeterministicPhysicsVerifier for (T, 3) trajectories
  - bone_stretch counterfactual helper for (T, J, 3) multi-joint skeletons
  - CounterfactualTrajectoryDataset (balanced valid vs. teleport_jump,
    sign_flip_accel, and time_warp_spike anomalies)
  - CLI (`python -m physcot3d.verifier`) evaluating Synthetic-3D checkpoints in
    checkpoints/v3/ for contradiction rate, flagged-error precision/recall, and
    counterfactual anomaly AUROC/F1 vs. softmax-entropy baseline.
"""
import argparse
import gc
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from physcot3d import CLASS_NAMES, KINECT_V1_EDGES, METHODS
from physcot3d.data import _GENERATORS, TrajectoryDataset, compute_physics_targets
from physcot3d.losses import scale_physics_targets
from physcot3d.model import PhysCoTModel

ROOT = Path(__file__).resolve().parents[2]
CKPT_PATTERN = re.compile(r"^(?P<method>.+)_s(?P<seed>\d+)_best\.pt$")


def _smooth_np(positions: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Reflect-padded 1D Gaussian smoothing along time axis for (T, 3) arrays."""
    pos = np.asarray(positions, dtype=np.float64)
    T = pos.shape[0]
    if T < 3:
        return pos
    half = kernel_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(pos, ((half, half), (0, 0)), mode="reflect")
    out = np.empty_like(pos)
    for c in range(pos.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    return out


def bone_stretch(
    positions: np.ndarray,
    rng: np.random.Generator | None = None,
    scale_range: Tuple[float, float] = (1.8, 3.0),
) -> np.ndarray:
    """Counterfactual helper for (T, J, 3) skeletons: stretches a random
    Kinect v1 limb bone length over the second half of the clip, violating
    rigid-body bone constancy.
    """
    rng = rng or np.random.default_rng()
    out = np.asarray(positions, dtype=np.float32).copy()
    T = out.shape[0]
    parent, child = KINECT_V1_EDGES[int(rng.integers(0, len(KINECT_V1_EDGES)))]
    scale = float(rng.uniform(*scale_range))
    t0 = T // 2
    bone_vec = out[t0:, child] - out[t0:, parent]
    out[t0:, child] = out[t0:, parent] + scale * bone_vec
    return out


class DeterministicPhysicsVerifier:
    """Rule-based physical consistency verifier for (T, 3) trajectories."""

    def __init__(self, consistency_threshold: float = 1.0):
        self.consistency_threshold = consistency_threshold

    def compute_invariants(self, positions: np.ndarray) -> Dict[str, float]:
        pos = np.asarray(positions, dtype=np.float64)
        smooth = _smooth_np(pos)

        raw_v = np.diff(pos, axis=0)
        raw_steps = np.linalg.norm(raw_v, axis=-1)
        med_step = float(np.median(raw_steps)) + 1e-4
        jump_ratio = float(np.max(raw_steps) / med_step) if raw_steps.size > 0 else 1.0
        if raw_v.shape[0] >= 2:
            raw_dv = np.linalg.norm(np.diff(raw_v, axis=0), axis=-1)
            dv_ratio = float(np.max(raw_dv) / (float(np.mean(raw_steps)) + 1e-4))
        else:
            dv_ratio = 0.0

        v = np.diff(smooth, axis=0)
        speeds = np.linalg.norm(v, axis=-1)
        path_len = float(speeds.sum())
        net_disp = float(np.linalg.norm(smooth[-1] - smooth[0]))
        linearity = float(net_disp / (path_len + 1e-6))

        mean_speed = float(speeds.mean()) if speeds.size > 0 else 0.0
        speed_cv = float(speeds.std() / (mean_speed + 1e-6)) if speeds.size > 0 else 0.0

        if v.shape[0] >= 2:
            a = np.diff(v, axis=0)
            v_mid = 0.5 * (v[:-1] + v[1:])
            v_norm = np.linalg.norm(v_mid, axis=-1, keepdims=True)
            u_v = v_mid / np.maximum(v_norm, 1e-6)
            tang_acc = float(np.mean(np.sum(a * u_v, axis=-1)))
            half = speeds.shape[0] // 2
            speed_ratio = float(speeds[half:].mean() / (speeds[:half].mean() + 1e-4))

            n1 = np.linalg.norm(v[:-1], axis=-1)
            n2 = np.linalg.norm(v[1:], axis=-1)
            cos_sim = np.sum(v[:-1] * v[1:], axis=-1) / np.maximum(n1 * n2, 1e-8)
            cos_sim = np.clip(cos_sim, -1.0, 1.0)
            turns = 1.0 - cos_sim
            max_turn = float(np.max(turns))
            mean_turn = float(np.mean(turns))
            min_cos = float(np.min(cos_sim))
        else:
            tang_acc = 0.0
            speed_ratio = 1.0
            max_turn = 0.0
            mean_turn = 0.0
            min_cos = 1.0

        return dict(
            linearity=linearity,
            tang_acc=tang_acc,
            mean_speed=mean_speed,
            speed_cv=speed_cv,
            speed_ratio=speed_ratio,
            max_turn=max_turn,
            mean_turn=mean_turn,
            min_cos=min_cos,
            jump_ratio=jump_ratio,
            dv_ratio=dv_ratio,
        )

    def plausibility_score(self, positions: Union[np.ndarray, torch.Tensor]) -> Tuple[float, str]:
        """Score trajectory physical continuity regardless of predicted class."""
        pos = positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else np.asarray(positions)
        inv = self.compute_invariants(pos)
        score = 0.0
        reasons: List[str] = []

        if inv["jump_ratio"] > 4.0:
            score += (inv["jump_ratio"] - 4.0) * 0.5
            reasons.append("discontinuous_step_jump")
        if inv["dv_ratio"] > 3.2:
            score += (inv["dv_ratio"] - 3.2) * 0.6
            reasons.append("velocity_impulse_spike")
        return float(score), (",".join(reasons) if reasons else "plausible")

    def verify(
        self,
        positions: Union[np.ndarray, torch.Tensor],
        pred_class: Union[int, str],
    ) -> Tuple[bool, float, str]:
        """Check if `positions` (T, 3) is consistent with `pred_class`."""
        pos = positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else np.asarray(positions)
        cls_name = CLASS_NAMES[pred_class] if isinstance(pred_class, (int, np.integer)) else pred_class
        inv = self.compute_invariants(pos)

        plaus_score, plaus_reason = self.plausibility_score(pos)
        score = plaus_score
        reasons: List[str] = [] if plaus_reason == "plausible" else [plaus_reason]

        lin = inv["linearity"]
        cv = inv["speed_cv"]
        t_acc = inv["tang_acc"]
        ratio = inv["speed_ratio"]
        max_turn = inv["max_turn"]

        if cls_name == "constant_velocity":
            if lin < 0.85:
                score += (0.85 - lin) * 3.0
                reasons.append("non_linear_path")
            if cv > 0.35:
                score += (cv - 0.35) * 2.5
                reasons.append("non_constant_speed")
            if max_turn > 0.35:
                score += (max_turn - 0.35) * 2.0
                reasons.append("excessive_turning")
        elif cls_name == "uniform_acceleration":
            if lin < 0.85:
                score += (0.85 - lin) * 3.0
                reasons.append("non_linear_path")
            if t_acc <= 0.0 and ratio < 1.05:
                score += max(0.0, -t_acc) * 80.0 + max(0.0, 1.05 - ratio) * 2.5
                reasons.append("missing_positive_acceleration")
            if max_turn > 0.50:
                score += (max_turn - 0.50) * 1.5
                reasons.append("excessive_turning")
        elif cls_name == "uniform_deceleration":
            if lin < 0.85:
                score += (0.85 - lin) * 3.0
                reasons.append("non_linear_path")
            if t_acc >= 0.0 and ratio > 0.95:
                score += max(0.0, t_acc) * 80.0 + max(0.0, ratio - 0.95) * 2.5
                reasons.append("missing_deceleration")
            if max_turn > 0.50:
                score += (max_turn - 0.50) * 1.5
                reasons.append("excessive_turning")
        elif cls_name == "circular":
            if lin > 0.88:
                score += (lin - 0.88) * 4.0
                reasons.append("path_too_straight_for_circle")
            if max_turn > 0.55:
                score += (max_turn - 0.55) * 2.0
                reasons.append("sharp_corner_for_circle")
            if cv > 0.45:
                score += (cv - 0.45) * 2.0
                reasons.append("erratic_speed_for_circle")
        elif cls_name == "approach_retreat":
            if lin > 0.45:
                score += (lin - 0.45) * 3.0
                reasons.append("missing_return_displacement")
            if max_turn < 0.80:
                score += (0.80 - max_turn) * 2.0
                reasons.append("missing_reversal_for_approach_retreat")
        elif cls_name == "piecewise":
            if lin > 0.96 and max_turn < 0.15:
                score += (lin - 0.96) * 5.0 + (0.15 - max_turn) * 3.0
                reasons.append("single_straight_segment")

        is_consistent = score < self.consistency_threshold
        return is_consistent, float(score), (",".join(reasons) if reasons else "consistent")


class CounterfactualTrajectoryDataset(Dataset):
    """Balanced dataset of valid (label=0) and physically corrupted (label=1)
    trajectories spanning `teleport_jump`, `sign_flip_accel`, and `time_warp_spike`.
    """

    CORRUPTIONS = ("teleport_jump", "sign_flip_accel", "time_warp_spike")

    def __init__(self, n_per_half: int = 300, T: int = 32, noise_std: float = 0.01, seed: int = 77):
        rng = np.random.default_rng(seed)
        positions, labels, sources, corruptions = [], [], [], []

        for i in range(n_per_half):
            cls_idx = i % len(_GENERATORS)
            p_valid = _GENERATORS[cls_idx](rng, T) + rng.normal(0.0, noise_std, size=(T, 3))
            positions.append(p_valid.astype(np.float32))
            labels.append(0)
            sources.append(cls_idx)
            corruptions.append("valid")

        for i in range(n_per_half):
            corr = self.CORRUPTIONS[i % len(self.CORRUPTIONS)]
            # For sign_flip_accel, pick accelerating/decelerating/constant-vel primitives
            cls_idx = int(rng.choice([1, 2, 0])) if corr == "sign_flip_accel" else (i % len(_GENERATORS))
            p = _GENERATORS[cls_idx](rng, T).copy()
            t0 = int(rng.integers(max(4, T // 4), max(5, 3 * T // 4)))

            if corr == "teleport_jump":
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                p[t0:] += d[None, :] * rng.uniform(1.5, 3.0)
            elif corr == "sign_flip_accel":
                # Instantaneously reverse velocity and invert acceleration scale at t0
                dp = np.diff(p, axis=0)
                dp[t0 - 1 :] = -2.2 * dp[t0 - 1 :]
                p_bad = np.empty_like(p)
                p_bad[0] = p[0]
                p_bad[1:] = p[0] + np.cumsum(dp, axis=0)
                p = p_bad
            elif corr == "time_warp_spike":
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                p[t0] += d * rng.uniform(1.0, 2.0)

            p = p + rng.normal(0.0, noise_std, size=(T, 3))
            positions.append(p.astype(np.float32))
            labels.append(1)
            sources.append(cls_idx)
            corruptions.append(corr)

        order = rng.permutation(len(labels))
        self.P = np.stack(positions)[order]
        self.is_invalid = np.array(labels, dtype=np.int64)[order]
        self.source_cls = np.array(sources, dtype=np.int64)[order]
        self.corruption_type = [corruptions[idx] for idx in order]
        self.t = np.tile((np.arange(T, dtype=np.float32) / T), (len(labels), 1))

    def __len__(self) -> int:
        return len(self.is_invalid)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.P[i]),
            torch.from_numpy(self.t[i]),
            int(self.is_invalid[i]),
            int(self.source_cls[i]),
        )


def _compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via rank / Mann-Whitney U statistic."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(s, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    u_stat = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _best_f1(labels: np.ndarray, scores: np.ndarray) -> float:
    """Best binary F1 over candidate thresholds."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    best = 0.0
    for thr in np.unique(np.quantile(s, np.linspace(0.05, 0.95, 50))):
        pred = (s >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            best = max(best, 2 * tp / denom)
    return float(best)


def _find_synth_checkpoints() -> List[Path]:
    for candidate in (ROOT / "checkpoints" / "v3" / "synth", ROOT / "checkpoints" / "v3"):
        if candidate.exists():
            ckpts = [p for p in sorted(candidate.glob("*_best.pt")) if CKPT_PATTERN.match(p.name)]
            if ckpts:
                return ckpts
    raise FileNotFoundError("No Synthetic-3D checkpoints found in checkpoints/v3/synth or checkpoints/v3/")


def _load_model_from_ckpt(ckpt_path: Path, device: str) -> Tuple[PhysCoTModel, str, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    method = ckpt["method"]
    seed = int(ckpt["seed"])
    model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=method).to(device)
    model.tokenizer.load_state_dict(ckpt["tokenizer"])
    if model.lps is not None and ckpt.get("lps") is not None:
        model.lps.load_state_dict(ckpt["lps"])
    if model.probes is not None and ckpt.get("probes") is not None:
        model.probes.load_state_dict(ckpt["probes"])
    if ckpt.get("lora") is not None:
        model.load_lora_state_dict(ckpt["lora"])
    model.classifier.load_state_dict(ckpt["classifier"])
    model.eval()
    return model, method, seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-per-class", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    verifier = DeterministicPhysicsVerifier()
    ckpts = _find_synth_checkpoints()

    splits = {
        "clean": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.01, seed=7),
        "se3_rotated": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.01, se3_transform=True, seed=7),
        "noisy": TrajectoryDataset(args.test_per_class, T=args.seq_len, noise_std=0.08, seed=7),
    }
    cf_ds = CounterfactualTrajectoryDataset(n_per_half=300, T=args.seq_len, noise_std=0.01, seed=77)
    cf_loader = DataLoader(cf_ds, batch_size=args.batch_size)

    records = []
    for ckpt_path in ckpts:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        model, method, seed = _load_model_from_ckpt(ckpt_path, device)

        split_stats = {}
        for sp_name, ds in splits.items():
            loader = DataLoader(ds, batch_size=args.batch_size)
            preds_list, targets_list = [], []
            with torch.no_grad():
                for p, t, y, _ in loader:
                    logits = model(p.to(device), t.to(device))
                    preds_list.append(logits.argmax(-1).cpu())
                    targets_list.append(y)
            preds = torch.cat(preds_list).numpy()
            targets = torch.cat(targets_list).numpy()

            flagged = np.zeros(len(preds), dtype=bool)
            for idx in range(len(preds)):
                ok, _, _ = verifier.verify(ds.P[idx], int(preds[idx]))
                flagged[idx] = not ok

            errors = preds != targets
            tp = int((flagged & errors).sum())
            fp = int((flagged & (~errors)).sum())
            fn = int(((~flagged) & errors).sum())
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
            split_stats[sp_name] = dict(
                contradiction_rate=float(flagged.mean()),
                error_rate=float(errors.mean()),
                flagged_precision=prec,
                flagged_recall=rec,
            )

        # Counterfactual anomaly detection: Softmax Entropy vs. Deterministic Verifier + LPS Residual
        entropies, det_scores, lps_residuals, cf_labels = [], [], [], []
        offset = 0
        with torch.no_grad():
            for p_b, t_b, is_inv, _ in cf_loader:
                p_dev, t_dev = p_b.to(device), t_b.to(device)
                if model.probes is not None:
                    logits, aux = model(p_dev, t_dev, return_aux=True)
                    phys_pred = aux["phys_pred"]
                else:
                    logits = model(p_dev, t_dev)
                    phys_pred = None

                probs = F.softmax(logits.float(), dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).cpu().numpy()
                preds_b = logits.argmax(-1).cpu().numpy()
                entropies.append(ent)
                cf_labels.append(is_inv.numpy())

                p_np = p_b.numpy()
                for k in range(len(preds_b)):
                    _, v_score, _ = verifier.verify(p_np[k], int(preds_b[k]))
                    det_scores.append(v_score)
                    if phys_pred is not None:
                        obs_phys = torch.from_numpy(compute_physics_targets(p_np[k])).unsqueeze(0)
                        obs_scaled = scale_physics_targets(obs_phys).squeeze(0).numpy()
                        pred_scaled = phys_pred[k].detach().cpu().numpy()
                        lps_residuals.append(float(np.mean(np.abs(pred_scaled - obs_scaled))))
                    else:
                        lps_residuals.append(0.0)
                offset += len(preds_b)

        cf_y = np.concatenate(cf_labels)
        ent_arr = np.concatenate(entropies)
        det_arr = np.asarray(det_scores, dtype=np.float64)
        res_arr = np.asarray(lps_residuals, dtype=np.float64)
        combined_arr = det_arr + res_arr

        records.append(
            dict(
                method=method,
                seed=seed,
                splits=split_stats,
                counterfactual=dict(
                    entropy_auroc=_compute_auroc(cf_y, ent_arr),
                    entropy_f1=_best_f1(cf_y, ent_arr),
                    verifier_lps_auroc=_compute_auroc(cf_y, combined_arr),
                    verifier_lps_f1=_best_f1(cf_y, combined_arr),
                    det_only_auroc=_compute_auroc(cf_y, det_arr),
                ),
            )
        )
        del model

    out_dir = ROOT / "results" / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verifier_results.json").write_text(json.dumps(records, indent=2))

    by_method: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_method[r["method"]].append(r)

    present = [m for m in METHODS if m in by_method]
    md_lines = [
        "# PhysCoT-3D v3 Physical Consistency Verifier & Counterfactual Benchmark",
        "",
        "| Method | Clean Contradict | SE(3) Contradict | Noisy Contradict | Noisy Flag Prec / Rec | Entropy AUROC | Verifier+LPS AUROC | Verifier+LPS F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Physical Consistency Verifier Contradiction Rate and Counterfactual Anomaly Detection}",
        "\\label{tab:verifier_v3}",
        "\\small",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Clean Cont.} & \\textbf{SE(3) Cont.} & \\textbf{Noisy Cont.} & \\textbf{Flag P/R (Noisy)} & \\textbf{Ent. AUROC} & \\textbf{Ver.+LPS AUROC} & \\textbf{Ver.+LPS F1} \\\\",
        "\\midrule",
    ]

    for m in present:
        rs = by_method[m]
        c_cont = np.mean([r["splits"]["clean"]["contradiction_rate"] for r in rs]) * 100
        s_cont = np.mean([r["splits"]["se3_rotated"]["contradiction_rate"] for r in rs]) * 100
        n_cont = np.mean([r["splits"]["noisy"]["contradiction_rate"] for r in rs]) * 100
        n_prec = np.mean([r["splits"]["noisy"]["flagged_precision"] for r in rs]) * 100
        n_rec = np.mean([r["splits"]["noisy"]["flagged_recall"] for r in rs]) * 100
        e_auc = np.mean([r["counterfactual"]["entropy_auroc"] for r in rs])
        v_auc = np.mean([r["counterfactual"]["verifier_lps_auroc"] for r in rs])
        v_f1 = np.mean([r["counterfactual"]["verifier_lps_f1"] for r in rs])
        md_lines.append(
            f"| {m} | {c_cont:.1f}% | {s_cont:.1f}% | {n_cont:.1f}% | {n_prec:.1f}% / {n_rec:.1f}% | {e_auc:.3f} | {v_auc:.3f} | {v_f1:.3f} |"
        )
        m_tex = m.replace("_", "\\_")
        tex_lines.append(
            f"{m_tex} & {c_cont:.1f}\\% & {s_cont:.1f}\\% & {n_cont:.1f}\\% & {n_prec:.0f}/{n_rec:.0f}\\% & {e_auc:.3f} & {v_auc:.3f} & {v_f1:.3f} \\\\"
        )

    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (out_dir / "VERIFIER.md").write_text("\n".join(md_lines) + "\n")
    (out_dir / "table_verifier.tex").write_text("\n".join(tex_lines) + "\n")
    print(f"wrote verifier outputs in {out_dir}")


if __name__ == "__main__":
    main()
