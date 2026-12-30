"""Smoke & verification tests for PhysCoT-3D v2.

Run: python tests/test_physcot3d.py
Verifies dataset splits & SE(3) invariants, finite-diff tokenizer accuracy,
bottleneck LPS & probes, all 7 methods, backward pass through composite
losses, and prints the trainable-parameter table.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from physcot3d import CLASS_NAMES, METHODS
from physcot3d.data import (
    TrajectoryDataset,
    _random_rotation,
    apply_random_se3,
    compute_physics_targets,
)
from physcot3d.losses import (
    compute_phys_supervision_loss,
    compute_se3_consistency_loss,
    compute_slot_orthogonality_loss,
)
from physcot3d.lps import LatentPhysicalScratchpad, SlotPhysicsProbes
from physcot3d.model import PhysCoTModel
from physcot3d.tokenizer import KinematicTokenizer, _finite_diff


def test_data_and_se3_invariants():
    ds_phys = TrajectoryDataset(n_per_class=4, T=16, seed=1, return_physics=True)
    assert len(ds_phys) == 24
    p, t, y, phys = ds_phys[0]
    assert p.shape == (16, 3) and t.shape == (16,) and 0 <= y < 6 and phys.shape == (8,)

    ds_no_phys = TrajectoryDataset(n_per_class=4, T=16, seed=1, return_physics=False)
    assert len(ds_no_phys[0]) == 3

    # Verify stress splits share identical underlying clean targets for same seed
    ds_rot = TrajectoryDataset(n_per_class=4, T=16, se3_transform=True, seed=1)
    ds_noise = TrajectoryDataset(n_per_class=4, T=16, noise_std=0.08, seed=1)
    ds_drop = TrajectoryDataset(n_per_class=4, T=16, dropout_rate=0.15, seed=1)
    assert torch.allclose(ds_phys[0][3], ds_rot[0][3])
    assert torch.allclose(ds_phys[0][3], ds_noise[0][3])
    assert torch.allclose(ds_phys[0][3], ds_drop[0][3])

    # Verify compute_physics_targets is SE(3)-invariant
    rng = np.random.default_rng(99)
    p_np = ds_phys.P[0].astype(np.float64)
    rot = _random_rotation(rng)
    trans = rng.uniform(-5.0, 5.0, size=3)
    p_rot_np = p_np @ rot.T + trans[None, :]
    t_orig = compute_physics_targets(p_np)
    t_rot = compute_physics_targets(p_rot_np)
    assert np.allclose(t_orig, t_rot, atol=1e-4), (t_orig, t_rot)

    # Verify apply_random_se3 preserves pairwise distances
    p_batch = torch.randn(4, 12, 3)
    p_batch_rot = apply_random_se3(p_batch)
    assert p_batch_rot.shape == p_batch.shape
    d_orig = torch.cdist(p_batch, p_batch)
    d_rot = torch.cdist(p_batch_rot, p_batch_rot)
    assert torch.allclose(d_orig, d_rot, atol=1e-4)


def test_tokenizer_finite_diff_and_relations():
    # Exact quadratic trajectory: P(t) = 0.5 * a0 * t^2 + v0 * t + p0
    T = 16
    t = torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(2, -1)
    a0 = torch.tensor([1.2, -0.8, 0.5]).view(1, 1, 3)
    v0 = torch.tensor([-0.3, 0.7, 1.1]).view(1, 1, 3)
    p0 = torch.tensor([2.0, -1.0, 0.4]).view(1, 1, 3)
    p = 0.5 * a0 * t.unsqueeze(-1) ** 2 + v0 * t.unsqueeze(-1) + p0

    v = _finite_diff(p, t)
    v_exact = a0 * t.unsqueeze(-1) + v0
    # Interior central difference is exact for quadratics; boundaries have O(dt) accuracy
    assert torch.allclose(v[:, 1:-1], v_exact[:, 1:-1], atol=1e-5)
    a = _finite_diff(v, t)
    assert torch.allclose(a[:, 2:-2], a0.expand_as(a[:, 2:-2]), atol=1e-4)

    expected_in_dims = {(False, False): 4, (False, True): 7, (True, False): 10, (True, True): 13}
    for (use_kin, use_rel), exp_dim in expected_in_dims.items():
        tok = KinematicTokenizer(hidden_dim=32, use_kinematics=use_kin, use_relations=use_rel, mlp_width=64)
        assert tok.in_dim == exp_dim
        out = tok(p, t)
        assert out.shape == (2, T, 32)


def test_lps_and_probes():
    lps = LatentPhysicalScratchpad(hidden_dim=768, d_lps=128, num_slots=5, num_refine_steps=2, num_heads=4)
    tokens = torch.randn(3, 12, 768)
    slots = lps(tokens)
    assert slots.shape == (3, 5, 768)
    probes = SlotPhysicsProbes(hidden_dim=768)
    phys_pred = probes(slots)
    assert phys_pred.shape == (3, 8)


def test_all_methods_losses_and_param_table():
    p = torch.randn(4, 16, 3)
    t = torch.linspace(0.0, 1.0, 16).unsqueeze(0).expand(4, -1)
    y = torch.randint(0, len(CLASS_NAMES), (4,))
    phys_targets = torch.rand(4, 8) + 0.1

    param_rows = []
    for method in METHODS:
        model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=method, backbone_name="gpt2")
        if method == "NonLLM":
            assert model.backbone is None
        else:
            assert model.backbone is not None

        logits = model(p, t)
        assert logits.shape == (4, len(CLASS_NAMES)), (method, logits.shape)

        logits2, aux = model(p, t, return_aux=True)
        assert logits2.shape == (4, len(CLASS_NAMES))

        if method in ("NonLLM", "D", "PhysCoT"):
            assert aux["post_lps"] is not None and aux["post_lps"].shape == (4, 5, 768)
        else:
            assert aux["post_lps"] is None

        if method == "PhysCoT":
            assert aux["phys_pred"] is not None and aux["phys_pred"].shape == (4, 8)
            # Verify causal postfix: changing trajectory tokens alters post_lps
            p_mod = p.clone()
            p_mod[:, 0, :] += 5.0
            _, aux_mod = model(p_mod, t, return_aux=True)
            assert not torch.allclose(aux["post_lps"], aux_mod["post_lps"])

            # Verify full backward pass through composite physics losses
            p_rot = apply_random_se3(p)
            logits_rot, aux_rot = model(p_rot, t, return_aux=True)
            l_task = F.cross_entropy(logits2, y)
            l_phys = compute_phys_supervision_loss(aux["phys_pred"], phys_targets)
            l_orth = compute_slot_orthogonality_loss(aux["post_lps"])
            l_inv = compute_se3_consistency_loss(logits2, logits_rot, aux["post_lps"], aux_rot["post_lps"])
            loss = l_task + 0.2 * l_phys + 0.1 * l_orth + 0.5 * l_inv
            loss.backward()
        else:
            loss = F.cross_entropy(logits, y)
            loss.backward()

        trainable = list(model.trainable_parameters())
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in trainable)
        if model.backbone is not None:
            assert all(not bp.requires_grad and bp.grad is None for bp in model.backbone.parameters())

        n_trainable = sum(param.numel() for param in trainable)
        n_total = sum(param.numel() for param in model.parameters())
        param_rows.append((method, n_trainable, n_total, "None" if model.backbone is None else "gpt2 (frozen)"))

    print("\n=== PhysCoT-3D v2 Trainable Parameter Table ===")
    print(f"{'Method':<12} {'Trainable':>12} {'Total':>14} {'Backbone':<16}")
    print("-" * 58)
    by_method = {}
    for m, n_tr, n_tot, bb in param_rows:
        by_method[m] = n_tr
        print(f"{m:<12} {n_tr:>12,} {n_tot:>14,} {bb:<16}")
    print("-" * 58)

    assert by_method["PhysCoT"] < 600_000, f"PhysCoT too large: {by_method['PhysCoT']}"
    rel_diff = abs(by_method["A_matched"] - by_method["PhysCoT"]) / by_method["PhysCoT"]
    assert rel_diff <= 0.10, f"A_matched mismatch: {by_method['A_matched']} vs {by_method['PhysCoT']}"
    print(f"A_matched vs PhysCoT param diff: {rel_diff * 100:.2f}%")


if __name__ == "__main__":
    test_data_and_se3_invariants()
    test_tokenizer_finite_diff_and_relations()
    test_lps_and_probes()
    test_all_methods_losses_and_param_table()
    print("all v2 smoke tests passed")
