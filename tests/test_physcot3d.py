"""Assert-based smoke test, no framework. Run: .venv/bin/python tests/test_physcot3d.py
Fails loudly if tokenizer/LPS shapes or the end-to-end forward pass break.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from physcot3d.tokenizer import KinematicTokenizer
from physcot3d.lps import LatentPhysicalScratchpad
from physcot3d.data import TrajectoryDataset
from physcot3d.model import PhysCoTModel


def test_tokenizer_shapes():
    for use_kin in (False, True):
        for use_rel in (False, True):
            tok = KinematicTokenizer(hidden_dim=16, use_kinematics=use_kin, use_relations=use_rel)
            p = torch.randn(2, 8, 3)
            t = torch.rand(2, 8)
            out = tok(p, t)
            assert out.shape == (2, 8, 16), out.shape


def test_lps_shapes():
    lps = LatentPhysicalScratchpad(hidden_dim=16, num_slots=5, num_refine_steps=2)
    tokens = torch.randn(3, 8, 16)
    z = lps(tokens)
    assert z.shape == (3, 5, 16), z.shape


def test_dataset_balanced():
    ds = TrajectoryDataset(n_per_class=4, T=10, seed=1)
    assert len(ds) == 24  # 6 classes * 4
    p, t, y = ds[0]
    assert p.shape == (10, 3) and t.shape == (10,) and 0 <= y < 6


def test_model_forward_method_a_and_d():
    for method in ("A", "D"):
        model = PhysCoTModel(num_classes=6, method=method, backbone_name="gpt2")
        p = torch.randn(2, 8, 3)
        t = torch.rand(2, 8)
        logits = model(p, t)
        assert logits.shape == (2, 6), (method, logits.shape)
        n_trainable = sum(x.numel() for x in model.trainable_parameters())
        n_backbone = sum(x.numel() for x in model.backbone.parameters())
        assert n_trainable < n_backbone, "trainable interface should stay far smaller than the frozen backbone"


if __name__ == "__main__":
    test_tokenizer_shapes()
    test_lps_shapes()
    test_dataset_balanced()
    test_model_forward_method_a_and_d()
    print("all smoke tests passed")
