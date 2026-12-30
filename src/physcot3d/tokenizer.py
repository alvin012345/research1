"""Kinematic Tokenizer (spec Sec. 3.3 / 4.1-4.3): maps position, derivatives
and simple relations into soft LLM tokens. Feature flags select which
methodological branch (A/B/C/D) is active without duplicating code.
"""
import torch
import torch.nn as nn


class KinematicTokenizer(nn.Module):
    def __init__(self, hidden_dim: int, use_kinematics: bool = False, use_relations: bool = False):
        super().__init__()
        self.use_kinematics = use_kinematics
        self.use_relations = use_relations
        in_dim = 3 + 1  # position + time
        if use_kinematics:
            in_dim += 3 + 3  # velocity + acceleration
        if use_relations:
            in_dim += 2  # distance to origin, distance to trajectory start
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, hidden_dim),
        )

    def forward(self, positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """positions: (B,T,3), times: (B,T) -> (B,T,hidden_dim)."""
        feats = [positions, times.unsqueeze(-1)]
        if self.use_kinematics:
            v = torch.diff(positions, dim=1, prepend=positions[:, :1])
            a = torch.diff(v, dim=1, prepend=v[:, :1])
            feats += [v, a]
        if self.use_relations:
            dist_origin = positions.norm(dim=-1, keepdim=True)
            dist_start = (positions - positions[:, :1]).norm(dim=-1, keepdim=True)
            feats += [dist_origin, dist_start]
        x = torch.cat(feats, dim=-1)
        return self.net(x)
