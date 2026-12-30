"""Latent Physical Scratchpad (spec Sec. 3.4): lightweight bottleneck with
GEOM/KIN/TEMP/REL/STATE slots refined via cross-attention, plus lightweight
per-slot physics probes reading slots 0..3 to supervise 8 trajectory invariants.
"""
import torch
import torch.nn as nn

SLOT_NAMES = ["GEOM", "KIN", "TEMP", "REL", "STATE"]


class LatentPhysicalScratchpad(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        d_lps: int = 128,
        num_slots: int = 5,
        num_refine_steps: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.d_lps = d_lps
        self.num_slots = num_slots
        self.in_proj = nn.Linear(hidden_dim, d_lps)
        self.slots = nn.Parameter(torch.randn(num_slots, d_lps) * 0.02)
        self.attn = nn.ModuleList(
            [nn.MultiheadAttention(d_lps, num_heads, batch_first=True) for _ in range(num_refine_steps)]
        )
        self.ff = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_lps, d_lps * 2), nn.GELU(), nn.Linear(d_lps * 2, d_lps))
                for _ in range(num_refine_steps)
            ]
        )
        self.norm_attn = nn.ModuleList([nn.LayerNorm(d_lps) for _ in range(num_refine_steps)])
        self.norm_ff = nn.ModuleList([nn.LayerNorm(d_lps) for _ in range(num_refine_steps)])
        self.out_proj = nn.Linear(d_lps, hidden_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, H) -> refined latent slots (B, num_slots, H)."""
        kv = self.in_proj(tokens)
        b = tokens.shape[0]
        z = self.slots.unsqueeze(0).expand(b, -1, -1)
        for attn, ff, na, nf in zip(self.attn, self.ff, self.norm_attn, self.norm_ff):
            attn_out, _ = attn(query=z, key=kv, value=kv)
            z = na(z + attn_out)
            z = nf(z + ff(z))
        return self.out_proj(z)


class SlotPhysicsProbes(nn.Module):
    """Four linear heads reading GEOM(0), KIN(1), TEMP(2), REL(3) slots to
    predict the 8 ground-truth trajectory invariants.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.geom_head = nn.Linear(hidden_dim, 2)
        self.kin_head = nn.Linear(hidden_dim, 2)
        self.temp_head = nn.Linear(hidden_dim, 2)
        self.rel_head = nn.Linear(hidden_dim, 2)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """slots: (B, >=4, hidden_dim) -> (B, 8)."""
        return torch.cat(
            [
                self.geom_head(slots[:, 0]),
                self.kin_head(slots[:, 1]),
                self.temp_head(slots[:, 2]),
                self.rel_head(slots[:, 3]),
            ],
            dim=-1,
        )
