from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True),
                        "norm1": nn.LayerNorm(hidden_dim),
                        "ff": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 4),
                            nn.ReLU(),
                            nn.Linear(hidden_dim * 4, hidden_dim),
                            nn.Dropout(dropout),
                        ),
                        "norm2": nn.LayerNorm(hidden_dim),
                    }
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(state)
        for layer in self.layers:
            attn_out, _ = layer["attn"](x, x, x, need_weights=False)
            x = layer["norm1"](x + attn_out)
            x = layer["norm2"](x + layer["ff"](x))
        return x


class PolicyHead(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, discrete: bool = True):
        super().__init__()
        self.discrete = discrete
        if discrete:
            self.out = nn.Linear(input_dim, action_dim)
        else:
            self.mean = nn.Linear(input_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.discrete:
            logits = self.out(x)
            if deterministic:
                return torch.softmax(logits, dim=-1)
            return torch.distributions.Categorical(logits=logits)
        else:
            mean = self.mean(x)
            std = torch.clamp(torch.exp(self.log_std), min=1e-4, max=1.0)
            if deterministic:
                return mean
            dist = torch.distributions.Normal(mean, std)
            action = dist.rsample()
            return action, dist.log_prob(action).sum(-1)


class ValueHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, input_dim), nn.ReLU(), nn.Linear(input_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AgentHead(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        action_dim: int,
        discrete: bool = True,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_value: bool = True,
    ):
        super().__init__()
        self.encoder = StateEncoder(state_dim, hidden_dim, num_heads=num_heads, num_layers=num_layers, dropout=dropout)
        self.policy = PolicyHead(hidden_dim, action_dim, discrete=discrete)
        self.value = ValueHead(hidden_dim) if use_value else None

    def forward(self, state: torch.Tensor, deterministic: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        enc = self.encoder(state)
        pooled = enc.mean(dim=1)
        pi = self.policy(pooled, deterministic=deterministic)
        if self.value is None:
            return pi
        v = self.value(pooled)
        return pi, v


