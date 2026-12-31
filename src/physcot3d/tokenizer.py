"""Kinematic Tokenizer (spec Sec. 3.3 / 4.1-4.3): maps single-point (B,T,3)
or multi-joint skeleton (B,T,J,3) coordinates, finite-diff kinematics (with
optional Gaussian temporal smoothing + arcsinh soft scaling), frame-invariant
relations, and learned joint-ID embeddings into soft LLM tokens (B,T,H).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from physcot3d import KINECT_V1_EDGES


def _finite_diff(x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Time derivative along dim=1 for (B, T, D) or (B, T, J, D) tensors using
    forward diff at t=0, central diff for interior steps, backward diff at t=T-1.
    """
    T = x.shape[1]
    if T < 2:
        return torch.zeros_like(x)

    extra_dims = (1,) * (x.ndim - 2)  # (1,) for 3D, (1, 1) for 4D
    dt_fwd = (times[:, 1] - times[:, 0]).clamp_min(1e-6).view(-1, *extra_dims)
    dx_0 = ((x[:, 1] - x[:, 0]) / dt_fwd).unsqueeze(1)

    dt_bwd = (times[:, -1] - times[:, -2]).clamp_min(1e-6).view(-1, *extra_dims)
    dx_last = ((x[:, -1] - x[:, -2]) / dt_bwd).unsqueeze(1)

    if T == 2:
        return torch.cat([dx_0, dx_last], dim=1)

    dt_mid = (times[:, 2:] - times[:, :-2]).clamp_min(1e-6).view(-1, T - 2, *extra_dims)
    dx_mid = (x[:, 2:] - x[:, :-2]) / dt_mid
    return torch.cat([dx_0, dx_mid, dx_last], dim=1)


def _gaussian_kernel_1d(kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    kernel = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size).expand(3, 1, kernel_size).contiguous()


def _bone_lengths_per_joint(positions: torch.Tensor) -> torch.Tensor:
    """Compute incoming parent-child bone length ||P_{t,child} - P_{t,parent}||
    along the 19 Kinect v1 edges for (B, T, J, 3) -> (B, T, J, 1).
    """
    b, T, J, _ = positions.shape
    lengths = torch.zeros(b, T, J, 1, device=positions.device, dtype=positions.dtype)
    for parent, child in KINECT_V1_EDGES:
        if parent < J and child < J:
            lengths[:, :, child, 0] = (positions[:, :, child] - positions[:, :, parent]).norm(dim=-1)
    return lengths


class KinematicTokenizer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        use_kinematics: bool = False,
        use_relations: bool = False,
        mlp_width: int = 128,
        smooth_kinematics: bool = False,
        num_joints: int = 1,
    ):
        super().__init__()
        self.use_kinematics = use_kinematics
        self.use_relations = use_relations
        self.smooth_kinematics = smooth_kinematics
        self.num_joints = num_joints

        in_dim = 3 + 1  # position + time
        if use_kinematics:
            in_dim += 3 + 3  # velocity + acceleration
        if use_relations:
            in_dim += 3  # dist_start, dist_centroid, cos(v_t, v_{t-1})
            if num_joints > 1:
                in_dim += 1  # incoming Kinect v1 bone length
        self.in_dim = in_dim
        self.mlp_width = mlp_width

        if smooth_kinematics:
            self.register_buffer("gauss_kernel", _gaussian_kernel_1d(5, 1.0), persistent=False)
        else:
            self.gauss_kernel = None

        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, hidden_dim),
        )
        if num_joints > 1:
            self.joint_emb = nn.Embedding(num_joints, hidden_dim)
            self.joint_attn = nn.Linear(hidden_dim, 1)
        else:
            self.joint_emb = None
            self.joint_attn = None

    def _smooth_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Apply fixed depthwise 1D Gaussian smoothing (k=5, sigma=1.0, reflect)
        along time dim=1 for (B, T, 3) or (B, T, J, 3).
        """
        T = positions.shape[1]
        if T < 3 or self.gauss_kernel is None:
            return positions

        is_4d = positions.ndim == 4
        if is_4d:
            b, _, j, c = positions.shape
            x = positions.permute(0, 2, 3, 1).reshape(b * j, c, T)
        else:
            b, _, c = positions.shape
            x = positions.permute(0, 2, 1)

        pad = 2
        mode = "reflect" if T > pad else "replicate"
        x_pad = F.pad(x.float(), (pad, pad), mode=mode)
        kernel = self.gauss_kernel.to(device=x.device, dtype=torch.float32)
        smoothed = F.conv1d(x_pad, kernel, groups=3).to(positions.dtype)

        if is_4d:
            return smoothed.reshape(b, j, c, T).permute(0, 3, 1, 2)
        return smoothed.permute(0, 2, 1)

    def forward(self, positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """positions: (B, T, 3) or (B, T, J, 3), times: (B, T) -> (B, T, hidden_dim)."""
        is_4d = positions.ndim == 4
        time_feat = times.unsqueeze(-1)
        if is_4d:
            b, T, J, _ = positions.shape
            time_feat = time_feat.unsqueeze(2).expand(b, T, J, 1)

        feats = [positions, time_feat]
        pos_kin = self._smooth_positions(positions) if self.smooth_kinematics else positions
        v = _finite_diff(pos_kin, times) if (self.use_kinematics or self.use_relations) else None

        if self.use_kinematics:
            a = _finite_diff(v, times)
            if self.smooth_kinematics:
                v_feat = torch.arcsinh(v)
                a_feat = torch.arcsinh(a)
            else:
                v_feat, a_feat = v, a
            feats += [v_feat, a_feat]

        if self.use_relations:
            dist_start = (positions - positions[:, :1]).norm(dim=-1, keepdim=True)
            centroid = positions.mean(dim=2 if is_4d else 1, keepdim=True)
            dist_centroid = (positions - centroid).norm(dim=-1, keepdim=True)
            v_prev = torch.cat([v[:, :1], v[:, :-1]], dim=1)
            cos_turn = F.cosine_similarity(v, v_prev, dim=-1, eps=1e-6).unsqueeze(-1)
            feats += [dist_start, dist_centroid, cos_turn]
            if is_4d:
                feats.append(_bone_lengths_per_joint(positions))

        x = torch.cat(feats, dim=-1)
        h = self.net(x)

        if is_4d:
            if self.joint_emb is None or self.joint_attn is None:
                return h.mean(dim=2)
            joint_ids = torch.arange(h.shape[2], device=h.device)
            h = h + self.joint_emb(joint_ids).view(1, 1, -1, h.shape[-1])
            weights = torch.softmax(self.joint_attn(h), dim=2)
            return (weights * h).sum(dim=2)

        return h
