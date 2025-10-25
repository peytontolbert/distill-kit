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

    t = cfg.temperature
    kl = F.kl_div(
        F.log_softmax(student_logits / t, dim=-1),
        F.softmax(teacher_logits / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)

    ce = F.cross_entropy(
        student_logits.view(-1, student_logits.size(-1)),
        targets.view(-1),
        ignore_index=0,
    )

    loss = cfg.alpha_kl * kl + cfg.alpha_ce * ce
    metrics = {"loss": loss.item(), "kl": kl.item(), "ce": ce.item()}
    return loss, metrics


