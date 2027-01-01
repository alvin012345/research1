"""Kinematic Tokenizer (spec Sec. 3.3 / 4.1-4.3): maps single-point (B,T,3)
or multi-joint skeleton (B,T,J,3) coordinates, finite-diff kinematics (with
optional Gaussian temporal smoothing + arcsinh soft scaling), frame-invariant
relations, optional BodyFrameCanonicalizer, and joint-identity-preserving
temporal convolution into soft LLM tokens (B,T,H).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from physcot3d import KINECT_V1_EDGES
from physcot3d.utd_data import (
    HIP_CENTER_IDX,
    LEFT_HIP_IDX,
    LEFT_SHOULDER_IDX,
    RIGHT_HIP_IDX,
    RIGHT_SHOULDER_IDX,
    SHOULDER_CENTER_IDX,
)


def _finite_diff(x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Time derivative along dim=1 for (B, T, D) or (B, T, J, D) tensors using
    forward diff at t=0, central diff for interior steps, backward diff at t=T-1.
    """
    T = x.shape[1]
    if T < 2:
        return torch.zeros_like(x)

    extra_dims = (1,) * (x.ndim - 2)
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


def _edge_bone_lengths(positions: torch.Tensor) -> torch.Tensor:
    """Compute lengths along the 19 standard Kinect v1 edges: (B,T,J,3) -> (B,T,19)."""
    b, T, J, _ = positions.shape
    edges = [(p, c) for p, c in KINECT_V1_EDGES if p < J and c < J]
    if not edges:
        return torch.zeros(b, T, 0, device=positions.device, dtype=positions.dtype)
    p_idx = torch.tensor([p for p, _ in edges], device=positions.device, dtype=torch.long)
    c_idx = torch.tensor([c for _, c in edges], device=positions.device, dtype=torch.long)
    return (positions[:, :, c_idx] - positions[:, :, p_idx]).norm(dim=-1)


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


class BodyFrameCanonicalizer(nn.Module):
    """Parameter-free SE(3)-invariant and spine-length-normalized canonicalizer
    for 20-joint Kinect v1 skeletons of shape (B, T, 20, 3).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2] < 17:
            raise ValueError(f"BodyFrameCanonicalizer expects (B, T, 20, 3), got {tuple(x.shape)}")

        orig_dtype = x.dtype
        xf = x.float()
        b = xf.shape[0]

        valid = xf.norm(dim=-1) > 1e-5  # (B, T, J)
        valid_f = valid.unsqueeze(-1).float()
        counts = valid_f.sum(dim=1).clamp_min(1.0)
        joint_means = (xf * valid_f).sum(dim=1) / counts  # (B, J, 3)

        m_hip = joint_means[:, HIP_CENTER_IDX]
        m_sh_c = joint_means[:, SHOULDER_CENTER_IDX]
        m_l_sh = joint_means[:, LEFT_SHOULDER_IDX]
        m_r_sh = joint_means[:, RIGHT_SHOULDER_IDX]
        m_l_hip = joint_means[:, LEFT_HIP_IDX]
        m_r_hip = joint_means[:, RIGHT_HIP_IDX]

        v_up = m_sh_c - m_hip
        v_lat = (m_r_sh - m_l_sh) + (m_r_hip - m_l_hip)

        up_norm = v_up.norm(dim=-1, keepdim=True)
        e_y = v_up / up_norm.clamp_min(1e-6)

        c_z = torch.linalg.cross(v_lat, e_y, dim=-1)
        cz_norm = c_z.norm(dim=-1, keepdim=True)
        e_z = c_z / cz_norm.clamp_min(1e-6)

        c_x = torch.linalg.cross(e_y, e_z, dim=-1)
        cx_norm = c_x.norm(dim=-1, keepdim=True)
        e_x = c_x / cx_norm.clamp_min(1e-6)

        r_body = torch.stack([e_x, e_y, e_z], dim=-1)  # (B, 3, 3) in SO(3)
        bad = (up_norm.squeeze(-1) < 1e-4) | (cz_norm.squeeze(-1) < 1e-4) | (cx_norm.squeeze(-1) < 1e-4)
        if bad.any():
            eye = torch.eye(3, device=xf.device, dtype=torch.float32).unsqueeze(0).expand(b, 3, 3)
            r_body = torch.where(bad.view(b, 1, 1), eye, r_body)

        spine_len = up_norm.clamp(min=1e-3).view(b, 1, 1, 1)
        centered = xf - m_hip.view(b, 1, 1, 3)
        rotated = torch.einsum("btjc,bcd->btjd", centered, r_body)
        canon = (rotated / spine_len) * valid_f
        return canon.to(orig_dtype)


class KinematicTokenizer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        use_kinematics: bool = False,
        use_relations: bool = False,
        mlp_width: int = 128,
        smooth_kinematics: bool = False,
        num_joints: int = 1,
        canonicalize_body: bool = False,
        preserve_joint_order: bool = False,
    ):
        super().__init__()
        self.use_kinematics = use_kinematics
        self.use_relations = use_relations
        self.smooth_kinematics = smooth_kinematics
        self.num_joints = num_joints
        self.canonicalize_body = canonicalize_body
        self.preserve_joint_order = preserve_joint_order

        if smooth_kinematics:
            self.register_buffer("gauss_kernel", _gaussian_kernel_1d(5, 1.0), persistent=False)
        else:
            self.gauss_kernel = None

        self.canonicalizer = BodyFrameCanonicalizer() if (canonicalize_body and num_joints > 1) else None

        if preserve_joint_order and num_joints > 1:
            n_edges = sum(1 for p, c in KINECT_V1_EDGES if p < num_joints and c < num_joints)
            preserve_dim = num_joints * 9 + n_edges  # 20*9 + 19 = 199
            self.in_dim = preserve_dim
            self.mlp_width = hidden_dim
            self.preserve_proj = nn.Sequential(
                nn.LayerNorm(preserve_dim),
                nn.Linear(preserve_dim, hidden_dim),
                nn.GELU(),
            )
            self.temporal_conv = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            )
            self.preserve_out = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(0.15),
            )
            self.net = None
            self.joint_emb = None
            self.joint_attn = None
        else:
            in_dim = 3 + 1  # position + time
            if use_kinematics:
                in_dim += 3 + 3  # velocity + acceleration
            if use_relations:
                in_dim += 3  # dist_start, dist_centroid, cos(v_t, v_{t-1})
                if num_joints > 1:
                    in_dim += 1  # incoming Kinect v1 bone length
            self.in_dim = in_dim
            self.mlp_width = mlp_width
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
            self.preserve_proj = None
            self.temporal_conv = None
            self.preserve_out = None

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
        pos = self.canonicalizer(positions) if (is_4d and self.canonicalizer is not None) else positions

        if is_4d and self.preserve_joint_order and self.preserve_proj is not None:
            b, T, J, _ = pos.shape
            pos_kin = self._smooth_positions(pos) if self.smooth_kinematics else pos
            v = _finite_diff(pos_kin, times)
            a = _finite_diff(v, times)
            if self.smooth_kinematics:
                v_feat, a_feat = torch.arcsinh(v), torch.arcsinh(a)
            else:
                v_feat, a_feat = v, a
            pva = torch.cat([pos, v_feat, a_feat], dim=-1).reshape(b, T, J * 9)
            bones = _edge_bone_lengths(pos)
            x = torch.cat([pva, bones], dim=-1)
            h = self.preserve_proj(x)
            h = h + self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)
            return self.preserve_out(h)

        time_feat = times.unsqueeze(-1)
        if is_4d:
            b, T, J, _ = pos.shape
            time_feat = time_feat.unsqueeze(2).expand(b, T, J, 1)

        feats = [pos, time_feat]
        pos_kin = self._smooth_positions(pos) if self.smooth_kinematics else pos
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
            dist_start = (pos - pos[:, :1]).norm(dim=-1, keepdim=True)
            centroid = pos.mean(dim=2 if is_4d else 1, keepdim=True)
            dist_centroid = (pos - centroid).norm(dim=-1, keepdim=True)
            v_prev = torch.cat([v[:, :1], v[:, :-1]], dim=1)
            cos_turn = F.cosine_similarity(v, v_prev, dim=-1, eps=1e-6).unsqueeze(-1)
            feats += [dist_start, dist_centroid, cos_turn]
            if is_4d:
                feats.append(_bone_lengths_per_joint(pos))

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
