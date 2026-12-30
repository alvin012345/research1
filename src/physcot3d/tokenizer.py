"""Kinematic Tokenizer (spec Sec. 3.3 / 4.1-4.3): maps position, finite-diff
kinematic derivatives, and frame-invariant local relations into soft LLM tokens.
Feature flags select methodological branches without duplicating code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _finite_diff(x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Time derivative along dim=1 using forward diff at t=0, central diff
    for interior steps, and backward diff at t=T-1, divided by dt.
    """
    T = x.shape[1]
    if T < 2:
        return torch.zeros_like(x)

    dt_fwd = (times[:, 1] - times[:, 0]).clamp_min(1e-6).view(-1, 1)
    dx_0 = ((x[:, 1] - x[:, 0]) / dt_fwd).unsqueeze(1)

    dt_bwd = (times[:, -1] - times[:, -2]).clamp_min(1e-6).view(-1, 1)
    dx_last = ((x[:, -1] - x[:, -2]) / dt_bwd).unsqueeze(1)

    if T == 2:
        return torch.cat([dx_0, dx_last], dim=1)

    dt_mid = (times[:, 2:] - times[:, :-2]).clamp_min(1e-6).unsqueeze(-1)
    dx_mid = (x[:, 2:] - x[:, :-2]) / dt_mid
    return torch.cat([dx_0, dx_mid, dx_last], dim=1)


class KinematicTokenizer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        use_kinematics: bool = False,
        use_relations: bool = False,
        mlp_width: int = 128,
    ):
        super().__init__()
        self.use_kinematics = use_kinematics
        self.use_relations = use_relations
        in_dim = 3 + 1  # position + time
        if use_kinematics:
            in_dim += 3 + 3  # velocity + acceleration
        if use_relations:
            in_dim += 3  # dist_start, dist_centroid, cos(v_t, v_{t-1})
        self.in_dim = in_dim
        self.mlp_width = mlp_width
        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, hidden_dim),
        )

    def forward(self, positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """positions: (B, T, 3), times: (B, T) -> (B, T, hidden_dim)."""
        feats = [positions, times.unsqueeze(-1)]
        v = _finite_diff(positions, times) if (self.use_kinematics or self.use_relations) else None
        if self.use_kinematics:
            a = _finite_diff(v, times)
            feats += [v, a]
        if self.use_relations:
            dist_start = (positions - positions[:, :1]).norm(dim=-1, keepdim=True)
            centroid = positions.mean(dim=1, keepdim=True)
            dist_centroid = (positions - centroid).norm(dim=-1, keepdim=True)
            v_prev = torch.cat([v[:, :1], v[:, :-1]], dim=1)
            cos_turn = F.cosine_similarity(v, v_prev, dim=-1, eps=1e-6).unsqueeze(-1)
            feats += [dist_start, dist_centroid, cos_turn]
        x = torch.cat(feats, dim=-1)
        return self.net(x)
