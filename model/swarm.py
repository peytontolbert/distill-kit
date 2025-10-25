from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_encoder import TransformerEncoder


class SwarmNetwork(nn.Module):
    def __init__(self, agent_block: nn.Module, communication_block: nn.Module, num_agents: int) -> None:
        super().__init__()
        self.agent_block = agent_block
        self.communication_block = communication_block
        self.num_agents = num_agents

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        device = x.device
        b = x.size(0)
        agent_states: List[torch.Tensor] = []
        for i in range(self.num_agents):
            agent_state = self.agent_block(x[:, i])
            agent_states.append(agent_state)
        agent_states_t = torch.stack(agent_states, dim=1)  # [B, N, D']

        query = agent_states_t.view(b * self.num_agents, 1, -1)
        key_value = agent_states_t.view(b, self.num_agents, -1)
        key_value = key_value.unsqueeze(1).expand(-1, self.num_agents, -1, -1)
        key_value = key_value.reshape(b * self.num_agents, self.num_agents, -1)

        comm_tensor, _ = self.communication_block(query=query, key=key_value, value=key_value)
        comm_tensor = comm_tensor.view(b, self.num_agents, -1)
        return agent_states_t + comm_tensor


class SwarmComposer:
    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout

    def build(self, num_agents: int, agent_dim: int) -> nn.Module:
        agent_block = nn.Sequential(
            nn.Linear(agent_dim, self.embed_dim),
            nn.ReLU(),
            nn.LayerNorm(self.embed_dim),
        )
        comm = nn.MultiheadAttention(self.embed_dim, self.num_heads, dropout=self.dropout, batch_first=True)
        return SwarmNetwork(agent_block, comm, num_agents)



class AgentEmbedding(nn.Module):
    def __init__(self, num_agents: int, embed_dim: int) -> None:
        super().__init__()
        self.agent_embedding = nn.Embedding(num_agents, embed_dim)

    def forward(self, agent_ids: torch.Tensor) -> torch.Tensor:
        return self.agent_embedding(agent_ids)


class MultiAgentSwarm(nn.Module):
    """Two-stage transformer: temporal per agent, then agent-level communication."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        max_seq_len: int,
        max_num_agents: int,
        discrete_actions: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.discrete_actions = discrete_actions
        self.action_dim = action_dim

        self.state_embedding = nn.Linear(state_dim, embed_dim)
        if discrete_actions:
            self.action_embedding = nn.Embedding(action_dim, embed_dim)
        else:
            self.action_embedding = nn.Linear(action_dim, embed_dim)

        self.agent_embedding = AgentEmbedding(max_num_agents, embed_dim)

        self.temporal_transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.agent_transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        if discrete_actions:
            self.action_head = nn.Linear(embed_dim, action_dim)
        else:
            self.action_mean = nn.Linear(embed_dim, action_dim)
            self.action_log_std = nn.Linear(embed_dim, action_dim)
        self.value_head = nn.Linear(embed_dim, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        states: torch.Tensor,  # (B, A, T, state_dim)
        agent_ids: torch.Tensor,  # (B, A)
        actions: Optional[torch.Tensor] = None,  # (B, A, T) or (B, A, T, action_dim)
        seq_lens: Optional[torch.Tensor] = None,  # (B, A)
        agent_mask: Optional[torch.Tensor] = None,  # (B, A) boolean active agents
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, a, t, _ = states.shape
        device = states.device

        if agent_mask is None:
            agent_mask = torch.ones(b, a, dtype=torch.bool, device=device)

        # Temporal mask per agent
        temporal_mask = None
        if seq_lens is not None:
            causal = torch.triu(torch.ones(t, t, device=device), diagonal=1).bool()
            causal = ~causal.unsqueeze(0).unsqueeze(0)
            seq_mask = torch.arange(t, device=device)[None, None, :] < seq_lens[:, :, None]
            seq_mask = seq_mask.unsqueeze(2) & seq_mask.unsqueeze(3)
            temporal_mask = causal & seq_mask
            temporal_mask = temporal_mask.unsqueeze(2).expand(-1, -1, self.num_heads, -1, -1)

        # Agent attention mask (B, H, A, A) per timestep
        agent_attn_mask = agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2)
        agent_attn_mask = agent_attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

        # Embeddings
        state_embeds = self.state_embedding(states)
        if actions is not None:
            action_embeds = self.action_embedding(actions)
            hidden = state_embeds + action_embeds
        else:
            hidden = state_embeds
        hidden = hidden + self.agent_embedding(agent_ids).unsqueeze(2)
        hidden = hidden * agent_mask.unsqueeze(-1).unsqueeze(-1)

        # Temporal encoder per agent
        temp_hidden = hidden.view(b * a, t, self.embed_dim)
        if temporal_mask is not None:
            temporal_mask = temporal_mask.view(b * a, self.num_heads, t, t)
        temp_hidden = self.temporal_transformer(temp_hidden, temporal_mask)
        temp_hidden = temp_hidden.view(b, a, t, self.embed_dim)

        # Agent encoder per timestep
        agent_hidden = temp_hidden.transpose(1, 2).reshape(b * t, a, self.embed_dim)
        agent_mask_bt = agent_attn_mask.repeat(t, 1, 1, 1)
        agent_hidden = self.agent_transformer(agent_hidden, agent_mask_bt)
        agent_hidden = agent_hidden.view(b, t, a, self.embed_dim).transpose(1, 2)

        # Heads
        if self.discrete_actions:
            logits = self.action_head(agent_hidden)
            mask_expanded = agent_mask.unsqueeze(-1).expand(-1, -1, t).unsqueeze(-1).expand(-1, -1, -1, self.action_dim)
            logits = torch.where(mask_expanded, logits, torch.tensor(-1e4, device=logits.device, dtype=logits.dtype))
            action_preds = F.log_softmax(logits, dim=-1)
            action_preds = action_preds.masked_fill(~mask_expanded, 0.0)
        else:
            mean = self.action_mean(agent_hidden)
            action_preds = mean

        values = self.value_head(agent_hidden).squeeze(-1)
        values = values * agent_mask.unsqueeze(-1)
        agent_hidden = agent_hidden * agent_mask.unsqueeze(-1).unsqueeze(-1)

        return action_preds, values, agent_hidden

