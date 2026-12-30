"""PhysCoT-3D v2 model supporting seven controlled methodological variants:
  - NonLLM:    Tokenizer(kin+rel) + bottleneck LPS + classifier (no LLM backbone)
  - A:         Direct projection (x, y, z, t) with width 128 + frozen LLM
  - A_matched: Direct projection with wider MLP matched to PhysCoT trainable params
  - B:         + frame-invariant local relations + frozen LLM
  - C:         + finite-diff kinematics (v, a) + frozen LLM
  - D:         + kinematics + relations + bottleneck LPS (postfixed after tokens)
  - PhysCoT:   D + SlotPhysicsProbes supervised with physics/orth/SE(3) losses
"""
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import GPT2Model

from physcot3d import METHODS
from physcot3d.lps import LatentPhysicalScratchpad, SlotPhysicsProbes
from physcot3d.tokenizer import KinematicTokenizer

_METHOD_CONFIG = {
    "NonLLM":    dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=False),
    "A":         dict(use_kinematics=False, use_relations=False, use_lps=False, use_probes=False, use_backbone=True),
    "A_matched": dict(use_kinematics=False, use_relations=False, use_lps=False, use_probes=False, use_backbone=True),
    "B":         dict(use_kinematics=False, use_relations=True,  use_lps=False, use_probes=False, use_backbone=True),
    "C":         dict(use_kinematics=True,  use_relations=False, use_lps=False, use_probes=False, use_backbone=True),
    "D":         dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=True),
    "PhysCoT":   dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True),
}
assert set(_METHOD_CONFIG) == set(METHODS)


def _compute_a_matched_width(
    hidden_dim: int,
    num_classes: int,
    d_lps: int,
    num_lps_slots: int,
    num_refine_steps: int,
    num_heads: int,
) -> int:
    """Choose A_matched tokenizer MLP width so its total trainable parameter
    count matches PhysCoT within a few tenths of a percent.
    """
    ref_tok = KinematicTokenizer(hidden_dim, use_kinematics=True, use_relations=True, mlp_width=128)
    ref_lps = LatentPhysicalScratchpad(
        hidden_dim,
        d_lps=d_lps,
        num_slots=num_lps_slots,
        num_refine_steps=num_refine_steps,
        num_heads=num_heads,
    )
    ref_probes = SlotPhysicsProbes(hidden_dim)
    target_non_cls = sum(
        p.numel() for m in (ref_tok, ref_lps, ref_probes) for p in m.parameters()
    )
    # A_matched tokenizer has in_dim=4: (4 + 1) * w + w * hidden_dim + hidden_dim
    denom = 4 + 1 + hidden_dim
    width = round((target_non_cls - hidden_dim) / denom)
    return max(128, int(width))


class PhysCoTModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        method: str = "PhysCoT",
        backbone_name: str = "gpt2",
        d_lps: int = 128,
        num_lps_slots: int = 5,
        num_refine_steps: int = 2,
        num_heads: int = 4,
        nonllm_hidden_dim: int = 768,
    ):
        super().__init__()
        if method not in _METHOD_CONFIG:
            raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
        self.method = method
        cfg = _METHOD_CONFIG[method]

        if cfg["use_backbone"]:
            self.backbone: Optional[nn.Module] = GPT2Model.from_pretrained(backbone_name)
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()
            hidden_dim = int(self.backbone.config.n_embd)
        else:
            self.backbone = None
            hidden_dim = nonllm_hidden_dim

        self.hidden_dim = hidden_dim
        mlp_width = (
            _compute_a_matched_width(hidden_dim, num_classes, d_lps, num_lps_slots, num_refine_steps, num_heads)
            if method == "A_matched"
            else 128
        )

        self.tokenizer = KinematicTokenizer(
            hidden_dim,
            use_kinematics=cfg["use_kinematics"],
            use_relations=cfg["use_relations"],
            mlp_width=mlp_width,
        )
        self.lps = (
            LatentPhysicalScratchpad(
                hidden_dim,
                d_lps=d_lps,
                num_slots=num_lps_slots,
                num_refine_steps=num_refine_steps,
                num_heads=num_heads,
            )
            if cfg["use_lps"]
            else None
        )
        self.probes = SlotPhysicsProbes(hidden_dim) if cfg["use_probes"] else None
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def trainable_modules(self):
        mods = [self.tokenizer, self.classifier]
        if self.lps is not None:
            mods.append(self.lps)
        if self.probes is not None:
            mods.append(self.probes)
        return mods

    def trainable_parameters(self):
        for m in self.trainable_modules():
            yield from m.parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone is not None:
            # Keep frozen backbone in eval mode (no dropout noise) while staying in autograd graph.
            self.backbone.eval()
        return self

    def forward(
        self,
        positions: torch.Tensor,
        times: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]]:
        tokens = self.tokenizer(positions, times)
        post_lps: Optional[torch.Tensor] = None

        if self.backbone is None:
            post_lps = self.lps(tokens)
            logits = self.classifier(post_lps.mean(dim=1))
        elif self.lps is not None:
            lps_slots = self.lps(tokens)
            # CRITICAL CAUSAL FIX: postfix LPS slots after trajectory tokens so
            # causal attention reads from trajectory tokens into the LPS slots.
            seq = torch.cat([tokens, lps_slots], dim=1)
            hidden = self.backbone(inputs_embeds=seq).last_hidden_state
            post_lps = hidden[:, -self.lps.num_slots :, :]
            logits = self.classifier(post_lps.mean(dim=1))
        else:
            hidden = self.backbone(inputs_embeds=tokens).last_hidden_state
            logits = self.classifier(hidden.mean(dim=1))

        if not return_aux:
            return logits

        phys_pred = self.probes(post_lps) if (self.probes is not None and post_lps is not None) else None
        return logits, {"post_lps": post_lps, "phys_pred": phys_pred}
