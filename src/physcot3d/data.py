"""Synthetic 3D trajectory generator and SE(3) physical invariant utilities.

Provides six controlled motion primitives with randomized anchor positions
(eliminating origin-distance shortcuts), deterministic 8-dim physical invariant
targets, batched SO(3)+translation transforms, and paired evaluation splits
covering clean, SE(3)-rotated, noisy, and frame-dropout regimes.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from physcot3d import CLASS_NAMES


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    return q


def _gen_constant_velocity(rng: np.random.Generator, T: int) -> np.ndarray:
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    v = d * rng.uniform(0.05, 0.25)
    t = np.arange(T)
    return p0[None, :] + v[None, :] * t[:, None]


def _gen_uniform_acceleration(rng: np.random.Generator, T: int) -> np.ndarray:
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    v0 = d * rng.uniform(0.01, 0.05)
    a = d * rng.uniform(0.01, 0.03)
    t = np.arange(T)
    return p0[None, :] + v0[None, :] * t[:, None] + 0.5 * a[None, :] * (t[:, None] ** 2)


def _gen_uniform_deceleration(rng: np.random.Generator, T: int) -> np.ndarray:
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    v0 = d * rng.uniform(0.15, 0.25)
    a = -d * rng.uniform(0.003, 0.006)  # stays positive-speed over full window
    t = np.arange(T)
    return p0[None, :] + v0[None, :] * t[:, None] + 0.5 * a[None, :] * (t[:, None] ** 2)


def _gen_circular(rng: np.random.Generator, T: int) -> np.ndarray:
    center = rng.uniform(-1, 1, size=3)
    radius = rng.uniform(0.3, 1.0)
    omega = rng.uniform(0.1, 0.3) * rng.choice([-1, 1])
    phi0 = rng.uniform(0, 2 * np.pi)
    t = np.arange(T)
    circle = np.stack(
        [radius * np.cos(omega * t + phi0), radius * np.sin(omega * t + phi0), np.zeros(T)],
        axis=1,
    )
    return center[None, :] + circle @ _random_rotation(rng).T


def _gen_approach_retreat(rng: np.random.Generator, T: int) -> np.ndarray:
    # Randomize the closest-approach anchor point so trajectories do not always
    # pass near the origin, and use abs(t) so the trajectory approaches the
    # anchor and retreats back along an SE(3)-invariant turnaround rather than
    # collapsing onto constant_velocity under translation invariance.
    center = rng.uniform(-2, 2, size=3)
    d1 = rng.normal(size=3)
    d1 /= np.linalg.norm(d1)
    closest = rng.uniform(0.1, 0.4)
    d2 = rng.normal(size=3)
    d2 -= d2.dot(d1) * d1
    d2 /= np.linalg.norm(d2)
    far = rng.uniform(1.0, 2.0)
    t = np.linspace(-1, 1, T)
    base = center + d1 * closest
    return base[None, :] + (np.abs(t)[:, None] * far) * d2[None, :]


def _gen_piecewise(rng: np.random.Generator, T: int) -> np.ndarray:
    n_seg = int(rng.integers(3, 5))
    bounds = np.linspace(0, T, n_seg + 1).astype(int)
    P = np.zeros((T, 3))
    p = rng.uniform(-2, 2, size=3)
    for i in range(n_seg):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        speed = rng.uniform(0.05, 0.25)
        for k in range(bounds[i], bounds[i + 1]):
            P[k] = p
            p = p + d * speed
    return P


_GENERATORS = [
    _gen_constant_velocity,
    _gen_uniform_acceleration,
    _gen_uniform_deceleration,
    _gen_circular,
    _gen_approach_retreat,
    _gen_piecewise,
]
assert len(_GENERATORS) == len(CLASS_NAMES)


def compute_physics_targets(positions: np.ndarray) -> np.ndarray:
    """Compute an 8-dim float32 vector of SE(3)-invariant physical quantities:
    [GEOM(2), KIN(2), TEMP(2), REL(2)].

    positions: (T, 3) array.
    """
    pos = np.asarray(positions, dtype=np.float64)
    v = np.diff(pos, axis=0)  # (T-1, 3)
    speeds = np.linalg.norm(v, axis=-1)

    # GEOM (2): total path length, linearity ratio
    path_len = float(speeds.sum())
    net_disp = float(np.linalg.norm(pos[-1] - pos[0]))
    linearity = float(net_disp / (path_len + 1e-6))

    # KIN (2): mean speed, signed tangential acceleration trend
    mean_speed = float(speeds.mean()) if len(speeds) > 0 else 0.0
    if len(v) >= 2:
        a = np.diff(v, axis=0)  # (T-2, 3)
        v_mid = 0.5 * (v[:-1] + v[1:])
        v_mid_norm = np.linalg.norm(v_mid, axis=-1, keepdims=True)
        u_v = v_mid / np.maximum(v_mid_norm, 1e-6)
        tang_acc = float(np.mean(np.sum(a * u_v, axis=-1)))
    else:
        tang_acc = 0.0

    # TEMP (2): late-vs-early speed ratio, max turning angle (1 - min cos sim)
    if len(speeds) >= 2:
        half = len(speeds) // 2
        early_speed = float(speeds[:half].mean())
        late_speed = float(speeds[half:].mean())
        speed_ratio = float(late_speed / (early_speed + 1e-4))
        n1 = np.linalg.norm(v[:-1], axis=-1)
        n2 = np.linalg.norm(v[1:], axis=-1)
        cos_sim = np.sum(v[:-1] * v[1:], axis=-1) / np.maximum(n1 * n2, 1e-8)
        cos_sim = np.clip(cos_sim, -1.0, 1.0)
        max_turn = float(1.0 - np.min(cos_sim))
    else:
        speed_ratio = 1.0
        max_turn = 0.0

    # REL (2): net displacement norm, max distance from trajectory centroid
    centroid = pos.mean(axis=0, keepdims=True)
    max_centroid_dist = float(np.max(np.linalg.norm(pos - centroid, axis=-1)))

    return np.array(
        [
            path_len,
            linearity,
            mean_speed,
            tang_acc,
            speed_ratio,
            max_turn,
            net_disp,
            max_centroid_dist,
        ],
        dtype=np.float32,
    )


def apply_random_se3(positions: torch.Tensor) -> torch.Tensor:
    """Apply random batch-wise proper rotations R in SO(3) (det=+1) and
    translations b ~ U(-2, 2)^3 to (B, T, 3) or (T, 3) coordinates.
    """
    squeeze = positions.ndim == 2
    if squeeze:
        positions = positions.unsqueeze(0)
    b_size = positions.shape[0]
    a = torch.randn(b_size, 3, 3, device=positions.device, dtype=positions.dtype)
    q, r = torch.linalg.qr(a)
    diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(1)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q = torch.cat([q[:, :, :2], q[:, :, 2:3] * flip.view(-1, 1, 1)], dim=-1)

    trans = torch.empty(b_size, 1, 3, device=positions.device, dtype=positions.dtype).uniform_(-2.0, 2.0)
    out = torch.bmm(positions, q.transpose(1, 2)) + trans
    return out.squeeze(0) if squeeze else out


def _apply_dropout(rng: np.random.Generator, p: np.ndarray, dropout_rate: float) -> np.ndarray:
    """Drop frames at `dropout_rate` and linearly interpolate missing frames
    along each coordinate axis (preserving SE(3) equivariance).
    """
    T = p.shape[0]
    drop = rng.random(T) < dropout_rate
    if (~drop).sum() < 2:
        keep_idx = rng.choice(T, size=min(2, T), replace=False)
        drop[keep_idx] = False
    valid_idx = np.flatnonzero(~drop)
    all_idx = np.arange(T)
    out = p.copy()
    for axis in range(p.shape[1]):
        out[:, axis] = np.interp(all_idx, valid_idx, p[valid_idx, axis])
    return out


class TrajectoryDataset(Dataset):
    """Balanced synthetic motion-primitive classification set.

    Split isolation follows spec Sec. 5.5: distinct `seed` per split so no
    trajectory is shared between train/val/test. Stress transforms (noise,
    dropout, SE(3)) use deterministic derived RNGs so base clean trajectories
    match across evaluation conditions for the same `seed`.
    """

    def __init__(
        self,
        n_per_class: int,
        T: int = 32,
        noise_std: float = 0.01,
        dropout_rate: float = 0.0,
        se3_transform: bool = False,
        return_physics: bool = True,
        seed: int = 0,
    ):
        self.T = T
        self.return_physics = return_physics

        rng_base = np.random.default_rng(seed)
        rng_noise = np.random.default_rng(seed + 10_000)
        rng_drop = np.random.default_rng(seed + 20_000)
        rng_se3 = np.random.default_rng(seed + 30_000)

        positions, labels, physics = [], [], []
        for label, gen in enumerate(_GENERATORS):
            for _ in range(n_per_class):
                p_clean = gen(rng_base, T)
                phys = compute_physics_targets(p_clean)
                p = p_clean + rng_noise.normal(0, noise_std, size=(T, 3))
                if dropout_rate > 0.0:
                    p = _apply_dropout(rng_drop, p, dropout_rate)
                if se3_transform:
                    rot = _random_rotation(rng_se3)
                    trans = rng_se3.uniform(-2, 2, size=3)
                    p = p @ rot.T + trans[None, :]
                positions.append(p.astype(np.float32))
                labels.append(label)
                physics.append(phys)

        order = rng_base.permutation(len(labels))
        self.P = np.stack(positions)[order]
        self.y = np.array(labels, dtype=np.int64)[order]
        self.phys = np.stack(physics)[order]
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
