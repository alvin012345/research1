"""Latent Physical Scratchpad (spec Sec. 3.4): a small Perceiver-style latent
bottleneck with GEOM/KIN/TEMP/REL/STATE slots, refined by cross-attending to
the tokenized trajectory for a fixed number of steps (adaptive budget is
future work, spec Sec. 3.6 / Method F).
"""
import torch
import torch.nn as nn

SLOT_NAMES = ["GEOM", "KIN", "TEMP", "REL", "STATE"]


class LatentPhysicalScratchpad(nn.Module):
    def __init__(self, hidden_dim: int, num_slots: int = 5, num_refine_steps: int = 2, num_heads: int = 4):
        super().__init__()
        self.num_slots = num_slots
        self.slots = nn.Parameter(torch.randn(num_slots, hidden_dim) * 0.02)
        self.attn = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True) for _ in range(num_refine_steps)]
        )
        self.ff = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
                for _ in range(num_refine_steps)
            ]
        )
        self.norm_attn = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_refine_steps)])
        self.norm_ff = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_refine_steps)])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B,T,H) -> refined latent slots (B,num_slots,H)."""
        b = tokens.shape[0]
        z = self.slots.unsqueeze(0).expand(b, -1, -1)
        for attn, ff, na, nf in zip(self.attn, self.ff, self.norm_attn, self.norm_ff):
            attn_out, _ = attn(query=z, key=tokens, value=tokens)
            z = na(z + attn_out)
            z = nf(z + ff(z))
        return z
