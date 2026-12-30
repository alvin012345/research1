"""Synthetic 3D trajectory generator (spec Sec. 5.3: controlled motion primitives
with exact ground truth). Six primitives that require distinguishing geometry
+ kinematics, not just endpoint position, so Method A (raw XYZ) vs Method D
(explicit kinematic features + LPS) is a meaningful comparison.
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


def _gen_constant_velocity(rng, T):
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    v = d * rng.uniform(0.05, 0.25)
    t = np.arange(T)
    return p0[None, :] + v[None, :] * t[:, None]


def _gen_uniform_acceleration(rng, T):
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    v0 = d * rng.uniform(0.01, 0.05)
    a = d * rng.uniform(0.01, 0.03)
    t = np.arange(T)
    return p0[None, :] + v0[None, :] * t[:, None] + 0.5 * a[None, :] * (t[:, None] ** 2)


def _gen_uniform_deceleration(rng, T):
    p0 = rng.uniform(-2, 2, size=3)
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    v0 = d * rng.uniform(0.15, 0.25)
    a = -d * rng.uniform(0.003, 0.006)  # stays positive-speed over full window
    t = np.arange(T)
    return p0[None, :] + v0[None, :] * t[:, None] + 0.5 * a[None, :] * (t[:, None] ** 2)


def _gen_circular(rng, T):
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


def _gen_approach_retreat(rng, T):
    d1 = rng.normal(size=3); d1 /= np.linalg.norm(d1)
    closest = rng.uniform(0.1, 0.4)
    d2 = rng.normal(size=3)
    d2 -= d2.dot(d1) * d1
    d2 /= np.linalg.norm(d2)
    far = rng.uniform(1.0, 2.0)
    t = np.linspace(-1, 1, T)
    base = d1 * closest
    return base[None, :] + (t[:, None] * far) * d2[None, :]


def _gen_piecewise(rng, T):
    n_seg = int(rng.integers(3, 5))
    bounds = np.linspace(0, T, n_seg + 1).astype(int)
    P = np.zeros((T, 3))
    p = rng.uniform(-2, 2, size=3)
    for i in range(n_seg):
        d = rng.normal(size=3); d /= np.linalg.norm(d)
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


class TrajectoryDataset(Dataset):
    """Balanced synthetic motion-primitive classification set.

    Split isolation follows spec Sec. 5.5: distinct `seed` per split so no
    trajectory is shared between train/val/test.
    """

    def __init__(self, n_per_class: int, T: int = 32, noise_std: float = 0.01, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.T = T
        positions, labels = [], []
        for label, gen in enumerate(_GENERATORS):
            for _ in range(n_per_class):
                p = gen(rng, T) + rng.normal(0, noise_std, size=(T, 3))
                positions.append(p.astype(np.float32))
                labels.append(label)
        order = rng.permutation(len(labels))
        self.P = np.stack(positions)[order]
        self.y = np.array(labels)[order]
        self.t = np.tile((np.arange(T, dtype=np.float32) / T), (len(labels), 1))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.P[i]),
            torch.from_numpy(self.t[i]),
            int(self.y[i]),
        )
