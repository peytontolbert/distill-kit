import math
from typing import Optional

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Learnable positional encoding initialized with sine-cosine pattern."""

    def __init__(self, embed_dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        position = torch.arange(self.pos_embedding.size(1)).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.pos_embedding.size(2), 2) * (-math.log(10000.0) / self.pos_embedding.size(2)))
        self.pos_embedding.data[0, :, 0::2] = torch.sin(position * div_term)
        self.pos_embedding.data[0, :, 1::2] = torch.cos(position * div_term)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embedding[:, : x.size(1), :]


class StateActionEmbedding(nn.Module):
    """Embedding layer for states and actions with positional encoding."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        embed_dim: int,
        max_seq_len: int,
        discrete_actions: bool = True,
    ) -> None:
        super().__init__()
        self.state_embedding = nn.Linear(state_dim, embed_dim)
        if discrete_actions:
            self.action_embedding = nn.Embedding(action_dim, embed_dim)
        else:
            self.action_embedding = nn.Linear(action_dim, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len)

    def forward(self, states: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        state_embeddings = self.state_embedding(states)
        if actions is not None:
            action_embeddings = self.action_embedding(actions)
            embeddings = state_embeddings + action_embeddings
        else:
            embeddings = state_embeddings
        embeddings = self.layer_norm(embeddings)
        embeddings = self.pos_encoding(embeddings)
        return embeddings


