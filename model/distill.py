from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import DistillConfig


class TeacherWrapper(nn.Module):
    def __init__(self, teacher: nn.Module):
        super().__init__()
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.teacher(tokens)
        return logits


def distill_step(
    student: nn.Module,
    teacher: TeacherWrapper,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    cfg: DistillConfig,
) -> Tuple[torch.Tensor, dict]:
    student_logits = student(tokens)
    with torch.no_grad():
        teacher_logits = teacher(tokens)
    return distill_loss_from_logits(student_logits, teacher_logits, targets, cfg)


def distill_loss_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    cfg: DistillConfig,
    ignore_index: int = 0,
) -> Tuple[torch.Tensor, dict]:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student/teacher logits must have identical shape, got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if student_logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"targets must match logits without vocab dimension, got {tuple(targets.shape)} for logits {tuple(student_logits.shape)}"
        )

    t = cfg.temperature
    kl = F.kl_div(
        F.log_softmax(student_logits / t, dim=-1),
        F.softmax(teacher_logits / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)

    if cfg.alpha_ce:
        ce = F.cross_entropy(
            student_logits.reshape(-1, student_logits.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )
    else:
        ce = student_logits.new_zeros(())

    loss = cfg.alpha_kl * kl + cfg.alpha_ce * ce
    metrics = {"loss": loss.item(), "kl": kl.item(), "ce": ce.item()}
    return loss, metrics


