"""Physics-grounded training losses for PhysCoT-3D:
- Slot orthogonality regularization (preventing slot collapse)
- Physical invariant supervision (SmoothL1 on log/scale-normalized invariants)
- SE(3) prediction and latent-slot consistency
All loss math casts to FP32 internally for stability under FP16 autocast.
"""
import torch
import torch.nn.functional as F


def scale_physics_targets(phys_targets: torch.Tensor) -> torch.Tensor:
    """Apply deterministic monotone scaling so unbounded path lengths/ratios
    and small tangential accelerations sit on balanced O(1) scales.

    Expected target order:
      0: path_len, 1: linearity, 2: mean_speed, 3: tang_acc,
      4: speed_ratio, 5: max_turn, 6: net_disp, 7: max_centroid_dist.
    """
    t = phys_targets.float()
    return torch.stack(
        [
            torch.log1p(t[:, 0].clamp_min(0.0)),
            t[:, 1],
            t[:, 2] * 10.0,
            t[:, 3] * 50.0,
            torch.log1p(t[:, 4].clamp_min(0.0)),
            t[:, 5],
            torch.log1p(t[:, 6].clamp_min(0.0)),
            torch.log1p(t[:, 7].clamp_min(0.0)),
        ],
        dim=-1,
    )


def compute_slot_orthogonality_loss(slots: torch.Tensor) -> torch.Tensor:
    """L2-normalize slot vectors per batch item and compute mean squared
    Frobenius norm ||Z Z^T - I||_F^2.
    """
    z = F.normalize(slots.float(), p=2, dim=-1, eps=1e-8)
    gram = torch.bmm(z, z.transpose(1, 2))
    eye = torch.eye(slots.size(1), device=slots.device, dtype=torch.float32).unsqueeze(0)
    return ((gram - eye) ** 2).sum(dim=(-2, -1)).mean()


def compute_phys_supervision_loss(phys_pred: torch.Tensor, phys_targets: torch.Tensor) -> torch.Tensor:
    """SmoothL1Loss (Huber) between probe predictions and scaled targets."""
    scaled_targets = scale_physics_targets(phys_targets)
    return F.smooth_l1_loss(phys_pred.float(), scaled_targets)


def compute_se3_consistency_loss(
    logits: torch.Tensor,
    logits_rot: torch.Tensor,
    slots: torch.Tensor,
    slots_rot: torch.Tensor,
) -> torch.Tensor:
    """Symmetric KL divergence on class distributions + MSE on LPS slots."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_q = F.log_softmax(logits_rot.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = F.kl_div(log_q, p, reduction="batchmean", log_target=False)
    kl_qp = F.kl_div(log_p, q, reduction="batchmean", log_target=False)
    sym_kl = 0.5 * (kl_pq + kl_qp)
    slot_mse = F.mse_loss(slots.float(), slots_rot.float())
    return sym_kl + slot_mse
