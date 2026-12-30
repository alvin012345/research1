"""PhysCoT-3D pilot model: frozen GPT-2 backbone (encoder-free, spec Sec.
11.5 freeze strategy) + trainable Kinematic Tokenizer (+ LPS for Method D).

Method -> feature ablation (spec Sec. 4, Table "Core Ablation Matrix"):
  A: position + time only                      (direct projection baseline)
  B: + local relations                          (geometry-augmented)
  C: + kinematics                                (kinematics-aware)
  D: + kinematics + relations + Latent Physical Scratchpad
"""
import torch
import torch.nn as nn
from transformers import GPT2Model

from physcot3d.tokenizer import KinematicTokenizer
from physcot3d.lps import LatentPhysicalScratchpad

_METHOD_FEATURES = {
    "A": dict(use_kinematics=False, use_relations=False),
    "B": dict(use_kinematics=False, use_relations=True),
    "C": dict(use_kinematics=True, use_relations=False),
    "D": dict(use_kinematics=True, use_relations=True),
}


class PhysCoTModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        method: str = "A",
        backbone_name: str = "gpt2",
        num_lps_slots: int = 5,
        num_refine_steps: int = 2,
    ):
        super().__init__()
        if method not in _METHOD_FEATURES:
            raise ValueError(f"unknown method {method!r}, expected one of {list(_METHOD_FEATURES)}")
        self.method = method

        self.backbone = GPT2Model.from_pretrained(backbone_name)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        hidden_dim = self.backbone.config.n_embd

        self.tokenizer = KinematicTokenizer(hidden_dim, **_METHOD_FEATURES[method])
        self.lps = LatentPhysicalScratchpad(hidden_dim, num_lps_slots, num_refine_steps) if method == "D" else None
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def trainable_parameters(self):
        mods = [self.tokenizer, self.classifier] + ([self.lps] if self.lps is not None else [])
        for m in mods:
            yield from m.parameters()

    def forward(self, positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(positions, times)
        seq = torch.cat([self.lps(tokens), tokens], dim=1) if self.lps is not None else tokens
        # backbone is frozen but must stay in the autograd graph so gradients
        # reach the tokenizer/LPS; only its own params are excluded from the optimizer.
        hidden = self.backbone(inputs_embeds=seq).last_hidden_state
        pooled = hidden.mean(dim=1)
        return self.classifier(pooled)
