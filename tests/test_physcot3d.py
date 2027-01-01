"""Smoke & verification tests for PhysCoT-3D v3.1.

Run: .venv\\Scripts\\python.exe tests\\test_physcot3d.py
Verifies:
  - Synthetic-3D & SE(3) invariants, finite-diff & smoothed arcsinh tokenizer
  - BodyFrameCanonicalizer exact SE(3) invariance (< 1e-4 max abs error) & dropout masking
  - Synthetic-3D methods (NonLLM/Robust, A/A_matched, B, C/Robust, D, PhysCoT/Robust/LoRA)
  - All 5 UTD-MHAD *_Canon methods (NonLLM_Canon, C_Canon, D_Canon, PhysCoT_Canon, PhysCoT_Canon_LoRA)
  - LoRA save/reload and backward pass with frozen base weights
  - DeterministicPhysicsVerifier, CounterfactualTrajectoryDataset, bone_stretch
  - UTDMHADDataset recursive subfolder loading via temporary dummy .mat files
  - Updated Synthetic-3D and UTD-MHAD trainable-parameter tables
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import scipy.io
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
from physcot3d.tokenizer import BodyFrameCanonicalizer, KinematicTokenizer, _finite_diff
from physcot3d.train import _augment_canon_batch, _augment_robust_batch
from physcot3d.utd_data import UTD_CLASS_NAMES, UTDMHADDataset
from physcot3d.verifier import (
    CounterfactualTrajectoryDataset,
    DeterministicPhysicsVerifier,
    _compute_auroc,
    bone_stretch,
)

SYNTH_METHODS = [m for m in METHODS if "_Canon" not in m]
UTD_V3_1_METHODS = [
    "A_matched",
    "NonLLM_Canon",
    "C_Canon",
    "D_Canon",
    "PhysCoT_Canon",
    "PhysCoT_Canon_LoRA",
]


def test_data_and_se3_invariants():
    ds_phys = TrajectoryDataset(n_per_class=4, T=16, seed=1, return_physics=True)
    assert len(ds_phys) == 24
    p, t, y, phys = ds_phys[0]
    assert p.shape == (16, 3) and t.shape == (16,) and 0 <= y < 6 and phys.shape == (8,)

    ds_no_phys = TrajectoryDataset(n_per_class=4, T=16, seed=1, return_physics=False)
    assert len(ds_no_phys[0]) == 3

    ds_rot = TrajectoryDataset(n_per_class=4, T=16, se3_transform=True, seed=1)
    ds_noise = TrajectoryDataset(n_per_class=4, T=16, noise_std=0.08, seed=1)
    ds_drop = TrajectoryDataset(n_per_class=4, T=16, dropout_rate=0.15, seed=1)
    assert torch.allclose(ds_phys[0][3], ds_rot[0][3])
    assert torch.allclose(ds_phys[0][3], ds_noise[0][3])
    assert torch.allclose(ds_phys[0][3], ds_drop[0][3])

    rng = np.random.default_rng(99)
    p_np = ds_phys.P[0].astype(np.float64)
    rot = _random_rotation(rng)
    trans = rng.uniform(-5.0, 5.0, size=3)
    p_rot_np = p_np @ rot.T + trans[None, :]
    assert np.allclose(compute_physics_targets(p_np), compute_physics_targets(p_rot_np), atol=1e-4)

    p_batch = torch.randn(4, 12, 3)
    p_batch_rot = apply_random_se3(p_batch)
    assert p_batch_rot.shape == p_batch.shape
    assert torch.allclose(torch.cdist(p_batch, p_batch), torch.cdist(p_batch_rot, p_batch_rot), atol=1e-4)

    skel_batch = torch.randn(3, 10, 20, 3)
    skel_rot = apply_random_se3(skel_batch)
    assert skel_rot.shape == skel_batch.shape
    assert torch.allclose(torch.cdist(skel_batch[:, 0], skel_batch[:, 0]), torch.cdist(skel_rot[:, 0], skel_rot[:, 0]), atol=1e-4)


def test_body_frame_canonicalizer_se3():
    torch.manual_seed(123)
    canon = BodyFrameCanonicalizer()

    # Realistic 20-joint skeleton base + smooth temporal motion
    base_pose = torch.zeros(4, 32, 20, 3)
    base_pose[:, :, 3] = torch.tensor([0.0, 0.0, 2.2])
    base_pose[:, :, 2] = torch.tensor([0.0, 0.25, 2.2])
    base_pose[:, :, 1] = torch.tensor([0.0, 0.50, 2.2])
    base_pose[:, :, 0] = torch.tensor([0.0, 0.72, 2.2])
    base_pose[:, :, 4] = torch.tensor([-0.22, 0.45, 2.2])
    base_pose[:, :, 8] = torch.tensor([0.22, 0.45, 2.2])
    base_pose[:, :, 12] = torch.tensor([-0.14, -0.05, 2.2])
    base_pose[:, :, 16] = torch.tensor([0.14, -0.05, 2.2])
    x = base_pose + 0.05 * torch.randn(4, 32, 20, 3)

    x_se3 = apply_random_se3(x)
    out_orig = canon(x)
    out_se3 = canon(x_se3)
    max_abs_err = (out_se3 - out_orig).abs().max().item()
    print(f"BodyFrameCanonicalizer SE(3) max abs error: {max_abs_err:.2e}")
    assert max_abs_err < 1e-4, f"SE(3) invariance failed: max_abs_err={max_abs_err}"

    # Verify 15% zero-dropout joints remain exact zeros after canonicalization
    drop_mask = torch.rand(4, 32, 20) < 0.15
    x_drop = x.masked_fill(drop_mask.unsqueeze(-1), 0.0)
    out_drop = canon(x_drop)
    assert torch.isfinite(out_drop).all()
    assert out_drop[drop_mask].abs().max().item() == 0.0


def test_tokenizer_and_smoothing():
    T = 16
    t = torch.linspace(0.0, 1.0, T).unsqueeze(0).expand(2, -1)
    a0 = torch.tensor([1.2, -0.8, 0.5]).view(1, 1, 3)
    v0 = torch.tensor([-0.3, 0.7, 1.1]).view(1, 1, 3)
    p0 = torch.tensor([2.0, -1.0, 0.4]).view(1, 1, 3)
    p = 0.5 * a0 * t.unsqueeze(-1) ** 2 + v0 * t.unsqueeze(-1) + p0

    v = _finite_diff(p, t)
    v_exact = a0 * t.unsqueeze(-1) + v0
    assert torch.allclose(v[:, 1:-1], v_exact[:, 1:-1], atol=1e-5)
    a = _finite_diff(v, t)
    assert torch.allclose(a[:, 2:-2], a0.expand_as(a[:, 2:-2]), atol=1e-4)

    for smooth in (False, True):
        tok = KinematicTokenizer(hidden_dim=32, use_kinematics=True, use_relations=True, smooth_kinematics=smooth)
        out = tok(p, t)
        assert out.shape == (2, T, 32) and torch.isfinite(out).all()


def test_lps_and_probes():
    lps = LatentPhysicalScratchpad(hidden_dim=768, d_lps=128, num_slots=5, num_refine_steps=2, num_heads=4)
    slots = lps(torch.randn(3, 12, 768))
    assert slots.shape == (3, 5, 768)
    assert SlotPhysicsProbes(hidden_dim=768)(slots).shape == (3, 8)


def test_verifier_and_counterfactuals():
    verifier = DeterministicPhysicsVerifier()
    clean_ds = TrajectoryDataset(n_per_class=10, T=32, noise_std=0.01, seed=11)
    consistent_count = 0
    for i in range(len(clean_ds)):
        p, _, y, _ = clean_ds[i]
        ok, _, _ = verifier.verify(p.numpy(), y)
        consistent_count += int(ok)
    assert consistent_count / len(clean_ds) >= 0.85, f"too many false rejections: {consistent_count}/{len(clean_ds)}"

    cf_ds = CounterfactualTrajectoryDataset(n_per_half=60, T=32, noise_std=0.01, seed=77)
    assert len(cf_ds) == 120
    scores, labels = [], []
    for i in range(len(cf_ds)):
        p, _, is_inv, src_cls = cf_ds[i]
        _, v_score, _ = verifier.verify(p.numpy(), src_cls)
        scores.append(v_score)
        labels.append(is_inv)
    auroc = _compute_auroc(np.array(labels), np.array(scores))
    assert auroc > 0.80, f"expected verifier AUROC > 0.80, got {auroc:.3f}"

    skel = np.random.default_rng(0).normal(size=(32, 20, 3)).astype(np.float32)
    stretched = bone_stretch(skel, rng=np.random.default_rng(1))
    assert stretched.shape == skel.shape and not np.allclose(stretched, skel)


def test_utd_recursive_loading():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(5)
        for act in (1, 2, 3):
            act_dir = root / f"a{act}"
            act_dir.mkdir(parents=True, exist_ok=True)
            for subj in (1, 2, 3, 4, 5, 6, 7, 8):
                for trial in (1, 2):
                    T_raw = 25 + (trial * 7)
                    d_skel = rng.normal(size=(20, 3, T_raw)).astype(np.float32)
                    if subj == 1 and trial == 1:
                        d_skel[0, :, 3] = np.nan
                    scipy.io.savemat(act_dir / f"a{act}_s{subj}_t{trial}_skeleton.mat", {"d_skel": d_skel})

        tr = UTDMHADDataset(root, split="train", T=32, seed=0)
        va = UTDMHADDataset(root, split="val", T=32, seed=0)
        te = UTDMHADDataset(root, split="test", T=32, se3_transform=True, dropout_rate=0.15, seed=7)
        assert len(tr) > 0 and len(va) > 0 and len(te) == 24
        p, t, y, phys = tr[0]
        assert p.shape == (32, 20, 3) and t.shape == (32,) and phys.shape == (8,)
        assert torch.isfinite(p).all() and torch.isfinite(phys).all()
        assert torch.allclose(p[0, 3], torch.zeros(3), atol=1e-6)


def test_canon_methods_utd_and_param_table():
    p_j = _augment_canon_batch(torch.randn(4, 32, 20, 3) + 1.0)
    t_j = torch.linspace(0.0, 1.0, 32).unsqueeze(0).expand(4, -1)
    y_j = torch.randint(0, len(UTD_CLASS_NAMES), (4,))
    phys_j = torch.rand(4, 8) + 0.1

    rows = []
    for method in UTD_V3_1_METHODS:
        model = PhysCoTModel(num_classes=len(UTD_CLASS_NAMES), method=method, num_joints=20, backbone_name="gpt2")
        if "_Canon" in method:
            assert model.tokenizer.in_dim == 199
            assert model.tokenizer.canonicalizer is not None

        logits, aux = model(p_j, t_j, return_aux=True)
        assert logits.shape == (4, len(UTD_CLASS_NAMES))

        if method.startswith("PhysCoT"):
            assert aux["phys_pred"] is not None and aux["phys_pred"].shape == (4, 8)
            p_rot = apply_random_se3(p_j)
            logits_rot, aux_rot = model(p_rot, t_j, return_aux=True)
            loss = (
                F.cross_entropy(logits, y_j, label_smoothing=0.05)
                + 0.2 * compute_phys_supervision_loss(aux["phys_pred"], phys_j)
                + 0.1 * compute_slot_orthogonality_loss(aux["post_lps"])
                + 0.15 * compute_se3_consistency_loss(logits, logits_rot, aux["post_lps"], aux_rot["post_lps"])
            )
            loss.backward()
        else:
            F.cross_entropy(logits, y_j, label_smoothing=0.05).backward()

        trainable = list(model.trainable_parameters())
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in trainable)
        if model.backbone is not None:
            for name, bp in model.backbone.named_parameters():
                if "lora_" in name:
                    assert bp.requires_grad and bp.grad is not None
                else:
                    assert not bp.requires_grad and bp.grad is None

        n_tr = sum(param.numel() for param in trainable)
        n_tot = sum(param.numel() for param in model.parameters())
        bb = "None" if model.backbone is None else ("gpt2 + LoRA(r=4)" if model.use_lora else "gpt2 (frozen)")
        rows.append((method, n_tr, n_tot, bb))

    print("\n=== PhysCoT-3D v3.1 Trainable Parameter Table (UTD-MHAD, 27-class, 20-joint) ===")
    print(f"{'Method':<20} {'Trainable':>12} {'Total':>14} {'Backbone':<18}")
    print("-" * 68)
    for m, n_tr, n_tot, bb in rows:
        print(f"{m:<20} {n_tr:>12,} {n_tot:>14,} {bb:<18}")
    print("-" * 68)


def test_synth_methods_losses_lora_and_param_table():
    p = torch.randn(4, 32, 3)
    t = torch.linspace(0.0, 1.0, 32).unsqueeze(0).expand(4, -1)
    y = torch.randint(0, len(CLASS_NAMES), (4,))
    phys_targets = torch.rand(4, 8) + 0.1

    param_rows = []
    for method in SYNTH_METHODS:
        model = PhysCoTModel(num_classes=len(CLASS_NAMES), method=method, backbone_name="gpt2")
        p_in = _augment_robust_batch(p, "synth") if (method.endswith("_Robust") or method.endswith("_LoRA")) else p

        logits = model(p_in, t)
        assert logits.shape == (4, len(CLASS_NAMES)), (method, logits.shape)
        logits2, aux = model(p_in, t, return_aux=True)

        if method.startswith("PhysCoT"):
            assert aux["phys_pred"] is not None and aux["phys_pred"].shape == (4, 8)
            p_rot = apply_random_se3(p_in)
            logits_rot, aux_rot = model(p_rot, t, return_aux=True)
            loss = (
                F.cross_entropy(logits2, y)
                + 0.2 * compute_phys_supervision_loss(aux["phys_pred"], phys_targets)
                + 0.1 * compute_slot_orthogonality_loss(aux["post_lps"])
                + 0.5 * compute_se3_consistency_loss(logits2, logits_rot, aux["post_lps"], aux_rot["post_lps"])
            )
            loss.backward()
        else:
            F.cross_entropy(logits, y).backward()

        trainable = list(model.trainable_parameters())
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in trainable)
        if model.backbone is not None:
            for name, bp in model.backbone.named_parameters():
                if "lora_" in name:
                    assert bp.requires_grad and bp.grad is not None
                else:
                    assert not bp.requires_grad and bp.grad is None

        if method == "PhysCoT_LoRA":
            lora_sd = model.lora_state_dict()
            assert lora_sd is not None and len(lora_sd) == 24
            model_reload = PhysCoTModel(num_classes=len(CLASS_NAMES), method="PhysCoT_LoRA", backbone_name="gpt2")
            model_reload.tokenizer.load_state_dict(model.tokenizer.state_dict())
            model_reload.lps.load_state_dict(model.lps.state_dict())
            model_reload.probes.load_state_dict(model.probes.state_dict())
            model_reload.classifier.load_state_dict(model.classifier.state_dict())
            model_reload.load_lora_state_dict(lora_sd)
            model.eval()
            model_reload.eval()
            with torch.no_grad():
                assert torch.allclose(model(p_in, t), model_reload(p_in, t), atol=1e-5)

        n_trainable = sum(param.numel() for param in trainable)
        n_total = sum(param.numel() for param in model.parameters())
        bb = "None" if model.backbone is None else ("gpt2 + LoRA(r=4)" if model.use_lora else "gpt2 (frozen)")
        param_rows.append((method, n_trainable, n_total, bb))

    print("\n=== PhysCoT-3D Synthetic-3D Trainable Parameter Table ===")
    print(f"{'Method':<16} {'Trainable':>12} {'Total':>14} {'Backbone':<18}")
    print("-" * 64)
    by_method = {}
    for m, n_tr, n_tot, bb in param_rows:
        by_method[m] = n_tr
        print(f"{m:<16} {n_tr:>12,} {n_tot:>14,} {bb:<18}")
    print("-" * 64)

    lora_delta = by_method["PhysCoT_LoRA"] - by_method["PhysCoT_Robust"]
    assert lora_delta == 147_456, f"expected 147,456 LoRA params, got {lora_delta}"
    assert by_method["PhysCoT_Robust"] < 600_000
    assert abs(by_method["A_matched"] - by_method["PhysCoT_Robust"]) / by_method["PhysCoT_Robust"] <= 0.10


if __name__ == "__main__":
    test_data_and_se3_invariants()
    test_body_frame_canonicalizer_se3()
    test_tokenizer_and_smoothing()
    test_lps_and_probes()
    test_verifier_and_counterfactuals()
    test_utd_recursive_loading()
    test_canon_methods_utd_and_param_table()
    test_synth_methods_losses_lora_and_param_table()
    print("all v3.1 smoke tests passed")
