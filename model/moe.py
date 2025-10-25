from typing import Optional, Tuple

import torch
import torch.nn as nn

from .configs import MoEConfig
from .layers import SmartDense


class Router(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        k: int,
        noise_eps: float,
        capacity_factor: float,
        temperature: float,
        dropout: float,
        aux_type: str = "entropy",
        aux_eps: float = 1e-9,
        aux_fp32: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.noise_eps = noise_eps
        self.capacity_factor = capacity_factor
        self.temperature = temperature
        self.dropout = dropout
        self.aux_type = aux_type
        self.aux_eps = aux_eps
        self.aux_fp32 = aux_fp32
        self.linear = nn.Linear(input_dim, num_experts, bias=False)

    def capacity(self, batch_tokens: int) -> int:
        # Expert capacity: tokens_per_expert = capacity_factor * (k * B / E)
        cap = int(self.capacity_factor * (self.k * batch_tokens / max(1, self.num_experts)))
        return max(1, cap)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        logits = self.linear(x)
        if self.training and self.noise_eps > 0:
            logits = logits + self.noise_eps * torch.randn_like(logits)
        logits = logits / max(1e-6, self.temperature)
        probs = torch.softmax(logits, dim=-1)
        if self.dropout > 0 and self.training:
            probs = torch.dropout(probs, p=self.dropout, train=True)
        # Top-k experts per token
        topk = torch.topk(probs, k=self.k, dim=-1)
        weights, indices = topk.values, topk.indices
        # Aux/balance loss
        aux_loss: Optional[torch.Tensor] = None
        if self.training:
            if self.aux_fp32:
                p = probs.float()
            else:
                p = probs
            mean_p = p.mean(dim=0)  # [E]
            if self.aux_type == "entropy":
                eps = self.aux_eps
                logE = float(torch.log(torch.tensor(self.num_experts, dtype=p.dtype, device=p.device)))
                entropy = -(mean_p * (mean_p.clamp_min(eps).log())).sum()
                # Minimizes deviation from maximum entropy (logE)
                aux_loss = (logE - entropy)
            elif self.aux_type == "l2":
                aux_loss = (mean_p * mean_p).sum() * self.num_experts
            else:
                aux_loss = None
        return weights, indices, aux_loss


class FFNExpert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, activation: str = "silu", dropout: float = 0.0, use_smart: bool = False):
        super().__init__()
        act = activation
        if use_smart:
            self.net = nn.Sequential(
                SmartDense(input_dim, hidden_dim, bias=True, activation=act),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                SmartDense(hidden_dim, input_dim, bias=True, activation=None),
            )
        else:
            act_mod = nn.SiLU() if activation == "silu" else nn.ReLU()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                act_mod,
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(hidden_dim, input_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoEFeedForward(nn.Module):
    def __init__(self, dim: int, ffn_multiplier: float, cfg: MoEConfig):
        super().__init__()
        self.enabled = cfg.enabled
        self.dim = dim
        hidden = int(ffn_multiplier * dim)
        if not self.enabled:
            self.dense = nn.Sequential(
                nn.Linear(dim, hidden, bias=False),
                nn.SiLU(),
                nn.Linear(hidden, dim, bias=False),
            )
            return
        self.router = Router(
            dim,
            cfg.num_experts,
            cfg.top_k,
            cfg.router_noise_epsilon,
            cfg.capacity_factor,
            cfg.router_temperature,
            cfg.router_dropout,
            getattr(cfg, "aux_type", "entropy"),
            getattr(cfg, "aux_eps", 1e-9),
            getattr(cfg, "aux_fp32", True),
        )
        self.combine_mode = cfg.combine_mode
        self.aux_coef = cfg.aux_loss_coef
        self.experts = nn.ModuleList([
            FFNExpert(dim, hidden, activation=cfg.expert_activation, dropout=cfg.expert_dropout, use_smart=getattr(cfg, "use_smart_dense_ffn", False))
            for _ in range(cfg.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not getattr(self, "enabled", False):
            return self.dense(x), None
        bsz, seqlen, _ = x.shape
        tokens = x.reshape(bsz * seqlen, -1)
        T = tokens.size(0)
        weights, indices, aux_loss = self.router(tokens)  # weights/indices: [T, K]
        capacity = self.router.capacity(T)

        E = len(self.experts)
        K = indices.size(1)

        # Build [E, T] map of gating weights (0 if not routed)
        assign_expert = indices.reshape(-1)  # [N]
        assign_weight = weights.reshape(-1)  # [N]
        assign_token = torch.arange(T, device=tokens.device).repeat_interleave(K)  # [N]

        weights_map = tokens.new_zeros((E, T))
        # Accumulate in case of duplicates (shouldn't happen with top-k, but safe)
        weights_map.index_put_((assign_expert, assign_token), assign_weight, accumulate=True)

        # Select up to capacity tokens per expert by highest gate
        cap = min(capacity, T)
        if cap > 0:
            top_vals, top_idx = torch.topk(weights_map, k=cap, dim=1)
            # Mask out zero-weight selections (experts with < cap assigned tokens)
            sel_mask = (top_vals > 0)
            selected = torch.zeros_like(weights_map)
            # Scatter 1.0 at selected positions
            selected.scatter_(dim=1, index=top_idx, src=torch.ones_like(top_idx, dtype=selected.dtype))
            # Remove zero-weight picks
            selected = selected * (weights_map > 0).to(selected.dtype)
        else:
            selected = weights_map  # all zeros

        out_tokens = torch.zeros_like(tokens)
        token_counts = torch.zeros(T, dtype=tokens.dtype, device=tokens.device)

        # Process each expert batch (loop over experts only; no per-token Python loops)
        for e, expert in enumerate(self.experts):
            token_mask = selected[e] > 0
            if not torch.any(token_mask):
                continue
            idx_e = torch.nonzero(token_mask, as_tuple=True)[0]
            batch = tokens.index_select(0, idx_e)
            scale = weights_map[e].index_select(0, idx_e).unsqueeze(-1)
            y = expert(batch) * scale
            out_tokens.index_add_(0, idx_e, y)
            token_counts.index_add_(0, idx_e, torch.ones_like(idx_e, dtype=token_counts.dtype))

        if self.combine_mode == "mean":
            denom = token_counts.clamp(min=1.0).unsqueeze(-1)
            out_tokens = out_tokens / denom
        out = out_tokens.view(bsz, seqlen, -1)
        # Store aux as attribute to be consumed by trainer if desired
        self.last_aux_loss = aux_loss * self.aux_coef if aux_loss is not None else None
        return out, self.last_aux_loss


