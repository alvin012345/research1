"""PhysCoT-3D v3 model supporting v2 baselines and robust / LoRA / multi-joint
variants:
  - NonLLM / NonLLM_Robust: Tokenizer + bottleneck LPS (no GPT-2 backbone)
  - A / A_matched:          Direct (x,y,z,t) projection (matched width control)
  - B / C / C_Robust:       Relation / kinematic tokenizer ablations
  - D:                      Tokenizer + postfixed bottleneck LPS (task loss only)
  - PhysCoT / PhysCoT_Robust: D + SlotPhysicsProbes + physics/orth/SE(3) losses
  - PhysCoT_LoRA:           PhysCoT_Robust + pure-PyTorch LoRA (r=4, alpha=8) on c_attn
"""
import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import GPT2Model

from physcot3d import METHODS
from physcot3d.lps import LatentPhysicalScratchpad, SlotPhysicsProbes
from physcot3d.tokenizer import KinematicTokenizer

_METHOD_CONFIG = {
    "NonLLM":              dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=False, smooth=False, use_lora=False, canon=False, preserve=False),
    "NonLLM_Robust":       dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=False, smooth=True,  use_lora=False, canon=False, preserve=False),
    "NonLLM_Canon":        dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=False, smooth=True,  use_lora=False, canon=True,  preserve=True),
    "A":                   dict(use_kinematics=False, use_relations=False, use_lps=False, use_probes=False, use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "A_matched":           dict(use_kinematics=False, use_relations=False, use_lps=False, use_probes=False, use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "B":                   dict(use_kinematics=False, use_relations=True,  use_lps=False, use_probes=False, use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "C":                   dict(use_kinematics=True,  use_relations=False, use_lps=False, use_probes=False, use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "C_Robust":            dict(use_kinematics=True,  use_relations=False, use_lps=False, use_probes=False, use_backbone=True,  smooth=True,  use_lora=False, canon=False, preserve=False),
    "C_Canon":             dict(use_kinematics=True,  use_relations=False, use_lps=False, use_probes=False, use_backbone=True,  smooth=True,  use_lora=False, canon=True,  preserve=True),
    "D":                   dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "D_Canon":             dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=False, use_backbone=True,  smooth=True,  use_lora=False, canon=True,  preserve=True),
    "PhysCoT":             dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True,  smooth=False, use_lora=False, canon=False, preserve=False),
    "PhysCoT_Robust":      dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True,  smooth=True,  use_lora=False, canon=False, preserve=False),
    "PhysCoT_LoRA":        dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True,  smooth=True,  use_lora=True,  canon=False, preserve=False),
    "PhysCoT_Canon":       dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True,  smooth=True,  use_lora=False, canon=True,  preserve=True),
    "PhysCoT_Canon_LoRA":  dict(use_kinematics=True,  use_relations=True,  use_lps=True,  use_probes=True,  use_backbone=True,  smooth=True,  use_lora=True,  canon=True,  preserve=True),
}
assert set(_METHOD_CONFIG) == set(METHODS)


class LoRAConv1D(nn.Module):
    """Minimal pure-PyTorch LoRA wrapper for GPT-2 Conv1D (or Linear) layers."""

    def __init__(self, base_layer: nn.Module, r: int = 4, alpha: int = 8):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        if isinstance(base_layer, nn.Linear):
            in_features, out_features = base_layer.in_features, base_layer.out_features
        else:
            in_features, out_features = base_layer.weight.shape
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A) @ self.lora_B
        return base_out + self.scaling * lora_out


def _inject_lora_c_attn(backbone: nn.Module, r: int = 4, alpha: int = 8) -> None:
    """Wrap every GPT-2 attention `c_attn` projection with LoRAConv1D."""
    for block in backbone.h:
        block.attn.c_attn = LoRAConv1D(block.attn.c_attn, r=r, alpha=alpha)


def _compute_a_matched_width(
    hidden_dim: int,
    d_lps: int,
    num_lps_slots: int,
    num_refine_steps: int,
    num_heads: int,
    num_joints: int,
) -> int:
    """Choose A_matched tokenizer MLP width so total trainable parameter count
    closely matches PhysCoT / PhysCoT_Robust.
    """
    ref_tok = KinematicTokenizer(
        hidden_dim,
        use_kinematics=True,
        use_relations=True,
        mlp_width=128,
        num_joints=num_joints,
    )
    ref_lps = LatentPhysicalScratchpad(
        hidden_dim,
        d_lps=d_lps,
        num_slots=num_lps_slots,
        num_refine_steps=num_refine_steps,
        num_heads=num_heads,
    )
    ref_probes = SlotPhysicsProbes(hidden_dim)
    target_non_cls = sum(p.numel() for m in (ref_tok, ref_lps, ref_probes) for p in m.parameters())

    # Account for joint_emb + joint_attn if multi-joint
    extra_joint = (num_joints * hidden_dim + hidden_dim + 1) if num_joints > 1 else 0
    # A_matched tokenizer has in_dim=4: (4 + 1) * w + w * hidden_dim + hidden_dim + extra_joint
    denom = 4 + 1 + hidden_dim
    width = round((target_non_cls - hidden_dim - extra_joint) / denom)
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
        num_joints: int = 1,
        lora_r: int = 4,
        lora_alpha: int = 8,
    ):
        super().__init__()
        if method not in _METHOD_CONFIG:
            raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
        self.method = method
        self.num_joints = num_joints
        cfg = _METHOD_CONFIG[method]
        self.use_lora = cfg["use_lora"]

        if cfg["use_backbone"]:
            self.backbone: Optional[nn.Module] = GPT2Model.from_pretrained(backbone_name)
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            if self.use_lora:
                _inject_lora_c_attn(self.backbone, r=lora_r, alpha=lora_alpha)
            self.backbone.eval()
            hidden_dim = int(self.backbone.config.n_embd)
        else:
            self.backbone = None
            hidden_dim = nonllm_hidden_dim

        self.hidden_dim = hidden_dim
        mlp_width = (
            _compute_a_matched_width(
                hidden_dim, d_lps, num_lps_slots, num_refine_steps, num_heads, num_joints
            )
            if method == "A_matched"
            else 128
        )

        self.tokenizer = KinematicTokenizer(
            hidden_dim,
            use_kinematics=cfg["use_kinematics"],
            use_relations=cfg["use_relations"],
            mlp_width=mlp_width,
            smooth_kinematics=cfg["smooth"],
            num_joints=num_joints,
            canonicalize_body=cfg["canon"],
            preserve_joint_order=cfg["preserve"],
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
        if self.use_lora and self.backbone is not None:
            for p in self.backbone.parameters():
                if p.requires_grad:
                    yield p

    def lora_state_dict(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self.use_lora or self.backbone is None:
            return None
        return {k: v.detach().cpu() for k, v in self.backbone.state_dict().items() if "lora_" in k}

    def load_lora_state_dict(self, state: Optional[Dict[str, torch.Tensor]]) -> None:
        if state is None or self.backbone is None:
            return
        self.backbone.load_state_dict(state, strict=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone is not None:
            # Keep frozen backbone in eval mode (no dropout noise) while preserving autograd.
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
            # Postfix LPS slots after trajectory tokens so causal attention reads trajectory -> LPS.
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
