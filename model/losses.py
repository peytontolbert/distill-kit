from typing import Optional

import math
import torch
import torch.nn.functional as F


class ActionPredictionLoss:
    """Losses for discrete/continuous action prediction and value estimation."""

    def __init__(self, discrete_actions: bool = True) -> None:
        self.discrete_actions = discrete_actions

    def discrete_action_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is not None:
            mask = mask.unsqueeze(-1).expand(-1, -1, -1, pred_actions.size(-1))
            pred_actions = pred_actions * mask
            loss = F.nll_loss(
                pred_actions.reshape(-1, pred_actions.size(-1)),
                target_actions.reshape(-1),
                reduction="sum",
            )
            num_valid = mask[:, :, :, 0].sum()
            loss = loss / (num_valid + 1e-8)
        else:
            loss = F.nll_loss(
                pred_actions.reshape(-1, pred_actions.size(-1)),
                target_actions.reshape(-1),
            )
        return loss

    def continuous_action_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        action_dim = target_actions.size(-1)
        pred_mean, pred_log_std = torch.split(pred_actions, action_dim, dim=-1)
        pred_std = torch.exp(pred_log_std)
        diff = (target_actions - pred_mean) / (pred_std + 1e-8)
        loss = 0.5 * (diff.pow(2) + 2 * pred_log_std + math.log(2 * math.pi))
        loss = loss.sum(dim=-1)
        if mask is not None:
            loss = loss * mask
            loss = loss.sum() / (mask.sum() + 1e-8)
        else:
            loss = loss.mean()
        return loss

    def value_loss(
        self,
        pred_values: torch.Tensor,
        target_values: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is not None:
            pred_flat = pred_values.reshape(-1)
            target_flat = target_values.reshape(-1)
            mask_flat = mask.reshape(-1)
            valid_pred = pred_flat[mask_flat]
            valid_target = target_flat[mask_flat]
            if valid_pred.size(0) > 0:
                loss = F.mse_loss(valid_pred, valid_target)
            else:
                loss = torch.tensor(0.0, device=pred_values.device)
        else:
            loss = F.mse_loss(pred_values, target_values)
        return loss


