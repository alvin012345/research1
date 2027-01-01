"""UTD-MHAD 20-joint 3D skeleton dataset loader.

Recursively discovers `*_skeleton.mat` files (supporting per-action subfolders
such as `a1/a1_s1_t1_skeleton.mat`), loads `d_skel` `(20, 3, T) -> (T, 20, 3)`,
handles short/NaN sequences, resamples uniformly to T=32, centers relative to
the hip-center joint (index 3) at t=0, computes 8 SE(3)-invariant whole-body
physical targets, and enforces strict subject-disjoint train/val/test splits
(odd subjects {1,3,5,7} -> train + 15% stratified val; even {2,4,6,8} -> test).
"""
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset

from physcot3d.data import _random_rotation

UTD_CLASS_NAMES = [f"a{i}" for i in range(1, 28)]
_STEM_RE = re.compile(r"^a(\d+)_s(\d+)_t(\d+)_skeleton$", re.IGNORECASE)

# Kinect v1 20-joint torso indices (0-indexed from UTD-MHAD d_skel)
HIP_CENTER_IDX = 3
SHOULDER_CENTER_IDX = 1
LEFT_SHOULDER_IDX = 4
RIGHT_SHOULDER_IDX = 8
LEFT_HIP_IDX = 12
RIGHT_HIP_IDX = 16


def _clean_and_resample_skeleton(raw: np.ndarray, target_T: int = 32) -> np.ndarray:
    """Normalize raw d_skel array into finite (target_T, 20, 3) float64 coords."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (20, 3):
        skel = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[0] == 20 and arr.shape[1] == 3:
        skel = np.transpose(arr, (2, 0, 1))
    elif arr.ndim == 3 and arr.shape[1] == 20 and arr.shape[2] == 3:
        skel = arr
    elif arr.ndim == 3 and arr.shape[0] == 20 and arr.shape[2] == 3:
        skel = np.transpose(arr, (1, 0, 2))
    else:
        raise ValueError(f"Unexpected d_skel shape: {arr.shape}")

    T, J, C = skel.shape
    if T == 0:
        return np.zeros((target_T, J, C), dtype=np.float64)

    # Interpolate non-finite frames per joint/axis
    if not np.isfinite(skel).all():
        t_idx = np.arange(T)
        skel = skel.copy()
        for j in range(J):
            for c in range(C):
                col = skel[:, j, c]
                finite = np.isfinite(col)
                if finite.all():
                    continue
                if finite.any():
                    skel[:, j, c] = np.interp(t_idx, t_idx[finite], col[finite])
                else:
                    skel[:, j, c] = 0.0

    if T == 1:
        return np.repeat(skel, target_T, axis=0)
    if T == target_T:
        return skel.copy()

    src_t = np.linspace(0.0, 1.0, T)
    dst_t = np.linspace(0.0, 1.0, target_T)
    out = np.empty((target_T, J, C), dtype=np.float64)
    for j in range(J):
        for c in range(C):
            out[:, j, c] = np.interp(dst_t, src_t, skel[:, j, c])
    return out


def compute_skeleton_physics_targets(skel: np.ndarray) -> np.ndarray:
    """Compute 8 SE(3)-invariant whole-body physical targets for (T, 20, 3)
    skeletons matching [GEOM(2), KIN(2), TEMP(2), REL(2)].
    """
    pos = np.asarray(skel, dtype=np.float64)
    v = np.diff(pos, axis=0)  # (T-1, J, 3)
    speeds = np.linalg.norm(v, axis=-1)  # (T-1, J)

    joint_path_len = speeds.sum(axis=0)
    joint_net_disp = np.linalg.norm(pos[-1] - pos[0], axis=-1)
    mean_path_len = float(joint_path_len.mean())
    mean_linearity = float(np.mean(joint_net_disp / (joint_path_len + 1e-6)))

    mean_speed = float(speeds.mean()) if speeds.size > 0 else 0.0
    if v.shape[0] >= 2:
        a = np.diff(v, axis=0)  # (T-2, J, 3)
        v_mid = 0.5 * (v[:-1] + v[1:])
        v_norm = np.linalg.norm(v_mid, axis=-1, keepdims=True)
        u_v = v_mid / np.maximum(v_norm, 1e-6)
        tang_acc = float(np.mean(np.sum(a * u_v, axis=-1)))
    else:
        tang_acc = 0.0

    if speeds.shape[0] >= 2:
        half = speeds.shape[0] // 2
        early_speed = float(speeds[:half].mean())
        late_speed = float(speeds[half:].mean())
        speed_ratio = float(late_speed / (early_speed + 1e-4))
        j_act = int(np.argmax(joint_path_len))
        vj = v[:, j_act, :]
        n1 = np.linalg.norm(vj[:-1], axis=-1)
        n2 = np.linalg.norm(vj[1:], axis=-1)
        cos_sim = np.sum(vj[:-1] * vj[1:], axis=-1) / np.maximum(n1 * n2, 1e-8)
        cos_sim = np.clip(cos_sim, -1.0, 1.0)
        max_turn = float(1.0 - np.min(cos_sim))
    else:
        speed_ratio = 1.0
        max_turn = 0.0

    mean_net_disp = float(joint_net_disp.mean())
    hip_pos = pos[:, HIP_CENTER_IDX : HIP_CENTER_IDX + 1, :]
    max_hip_spread = float(np.max(np.linalg.norm(pos - hip_pos, axis=-1)))

    return np.array(
        [
            mean_path_len,
            mean_linearity,
            mean_speed,
            tang_acc,
            speed_ratio,
            max_turn,
            mean_net_disp,
            max_hip_spread,
        ],
        dtype=np.float32,
    )


def _apply_joint_dropout(rng: np.random.Generator, skel: np.ndarray, dropout_rate: float) -> np.ndarray:
    """Zero out individual (frame, joint) observations at `dropout_rate`."""
    out = skel.copy()
    mask = rng.random(out.shape[:2]) < dropout_rate
    out[mask] = 0.0
    return out


def _stratified_odd_split(
    records: List[Tuple[Path, int, int]],
    val_fraction: float = 0.15,
    split_seed: int = 42,
) -> Tuple[List[Tuple[Path, int, int]], List[Tuple[Path, int, int]]]:
    by_action: Dict[int, List[Tuple[Path, int, int]]] = defaultdict(list)
    for rec in records:
        by_action[rec[1]].append(rec)

    rng = np.random.default_rng(split_seed)
    train_recs, val_recs = [], []
    for action in sorted(by_action):
        items = list(by_action[action])
        perm = rng.permutation(len(items))
        items = [items[i] for i in perm]
        if len(items) <= 1:
            train_recs.extend(items)
            continue
        n_val = max(1, min(len(items) - 1, int(round(val_fraction * len(items)))))
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])
    return train_recs, val_recs


class UTDMHADDataset(Dataset):
    """27-class 20-joint UTD-MHAD skeleton dataset with subject-disjoint splits."""

    def __init__(
        self,
        utd_dir: str | Path,
        split: str = "train",
        T: int = 32,
        noise_std: float = 0.0,
        dropout_rate: float = 0.0,
        se3_transform: bool = False,
        return_physics: bool = True,
        seed: int = 0,
        split_seed: int = 42,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.T = T
        self.return_physics = return_physics
        root = Path(utd_dir)

        mat_files = sorted(root.rglob("*_skeleton.mat"))
        odd_records, even_records = [], []
        for path in mat_files:
            m = _STEM_RE.match(path.stem)
            if not m:
                continue
            action = int(m.group(1)) - 1
            subject = int(m.group(2))
            if subject in (1, 3, 5, 7):
                odd_records.append((path, action, subject))
            elif subject in (2, 4, 6, 8):
                even_records.append((path, action, subject))

        if split in ("train", "val"):
            train_recs, val_recs = _stratified_odd_split(odd_records, val_fraction=0.15, split_seed=split_seed)
            selected = train_recs if split == "train" else val_recs
        else:
            selected = even_records

        if not selected:
            raise FileNotFoundError(f"No UTD-MHAD *_skeleton.mat records found for split={split!r} in {root}")

        rng_noise = np.random.default_rng(seed + 10_000)
        rng_drop = np.random.default_rng(seed + 20_000)
        rng_se3 = np.random.default_rng(seed + 30_000)

        skels, labels, physics = [], [], []
        for path, action, _ in selected:
            mat = scipy.io.loadmat(str(path))
            if "d_skel" not in mat:
                continue
            skel = _clean_and_resample_skeleton(mat["d_skel"], target_T=T)
            # Center relative to hip-center joint (index 3) at t=0
            skel = skel - skel[0:1, HIP_CENTER_IDX : HIP_CENTER_IDX + 1, :]
            phys = compute_skeleton_physics_targets(skel)

            if noise_std > 0.0:
                skel = skel + rng_noise.normal(0.0, noise_std, size=skel.shape)
            if dropout_rate > 0.0:
                skel = _apply_joint_dropout(rng_drop, skel, dropout_rate)
            if se3_transform:
                rot = _random_rotation(rng_se3)
                trans = rng_se3.uniform(-2.0, 2.0, size=3)
                skel = skel @ rot.T + trans[None, None, :]

            skels.append(skel.astype(np.float32))
            labels.append(action)
            physics.append(phys)

        self.P = np.stack(skels)
        self.y = np.array(labels, dtype=np.int64)
        self.phys = np.stack(physics)
        self.t = np.tile((np.arange(T, dtype=np.float32) / T), (len(labels), 1))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        p_t = torch.from_numpy(self.P[i])
        t_t = torch.from_numpy(self.t[i])
        y_i = int(self.y[i])
        if self.return_physics:
            return p_t, t_t, y_i, torch.from_numpy(self.phys[i])
        return p_t, t_t, y_i
