from typing import Optional, Tuple, List
from .tensor_utils import tensor_ops

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Lightweight multi-head attention for memory modules.

    Accepts arbitrary query/key/value dims (not restricted to self-attention).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        kdim: Optional[int] = None,
        vdim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(self.kdim, embed_dim, bias=True)
        self.v_proj = nn.Linear(self.vdim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.dropout = dropout
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.q_proj.bias is not None:
            nn.init.zeros_(self.q_proj.bias)
        if self.k_proj.bias is not None:
            nn.init.zeros_(self.k_proj.bias)
        if self.v_proj.bias is not None:
            nn.init.zeros_(self.v_proj.bias)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,  # [B, Lq, E]
        key: torch.Tensor,    # [B, Lk, K]
        value: torch.Tensor,  # [B, Lv, V]
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Lq, _ = query.shape
        Lk = key.shape[1]
        E = self.embed_dim
        H = self.num_heads
        D = self.head_dim

        q = self.q_proj(query).view(B, Lq, H, D).transpose(1, 2)  # [B,H,Lq,D]
        k = self.k_proj(key).view(B, Lk, H, D).transpose(1, 2)    # [B,H,Lk,D]
        v = self.v_proj(value).view(B, Lk, H, D).transpose(1, 2)  # [B,H,Lk,D]

        scores = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)  # [B,H,Lq,Lk]
        if attn_mask is not None:
            # Accept boolean masks or additive masks
            if attn_mask.dtype == torch.bool:
                mask = attn_mask
                if mask.dim() == 2:  # [Lq,Lk] -> [B,H,Lq,Lk]
                    mask = mask.unsqueeze(0).unsqueeze(0).expand(B, H, Lq, Lk)
                elif mask.dim() == 4:
                    pass
                else:
                    raise ValueError("attn_mask must be 2D or 4D when boolean")
                scores = tensor_ops.masked_fill(scores, mask, float("-inf"))
            else:
                scores = scores + attn_mask
        attn = torch.softmax(scores.float(), dim=-1).type_as(scores)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, p=self.dropout, training=True)
        out = torch.matmul(attn, v)  # [B,H,Lq,D]
        out = out.transpose(1, 2).contiguous().view(B, Lq, E)
        return self.out_proj(out), attn


class ProductKeyMemory(nn.Module):
    """Product-Key Memory layer with per-head key blocks and top-k retrieval."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        num_heads: int = 4,
        num_keys_per_head: int = 256,
        top_k: int = 32,
        scaling_factor: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_keys_per_head = num_keys_per_head
        self.top_k = top_k
        self.query_net = nn.Linear(query_dim, num_heads * key_dim)
        self.keys = nn.Parameter(
            torch.randn(num_heads, num_keys_per_head, key_dim) * scaling_factor
        )
        self.values = nn.Parameter(
            torch.randn(num_heads, num_keys_per_head, value_dim) * scaling_factor
        )
        self.output_net = nn.Linear(num_heads * value_dim, query_dim)
        self.gate1 = nn.Linear(query_dim, query_dim)
        self.gate2 = nn.Linear(query_dim, query_dim)
        self.gate_mix = 1.0
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.query_net.weight)
        nn.init.xavier_uniform_(self.output_net.weight)
        nn.init.xavier_uniform_(self.gate1.weight)
        nn.init.xavier_uniform_(self.gate2.weight)
        for lin in (self.query_net, self.output_net, self.gate1, self.gate2):
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def forward(
        self,
        queries: torch.Tensor,  # [B, S, Q]
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = queries.shape
        H = self.num_heads
        K = self.num_keys_per_head
        Dk = self.key_dim
        Dv = self.value_dim

        proj_q = self.query_net(queries).view(B, S, H, Dk)
        # scores: [B,H,S,K]
        scores = torch.einsum("bshd,hkd->bhsk", proj_q, self.keys) / (Dk ** 0.5)
        if mask is not None:
            # mask shape expected [B, S], True for keep; convert to add -inf where masked
            m = (~mask).unsqueeze(1).unsqueeze(-1)  # [B,1,S,1]
            scores = scores.masked_fill(m, float("-inf"))
        topk_scores, topk_idx = torch.topk(scores, self.top_k, dim=-1)  # [B,H,S,top_k]

        # Gather values per head/key
        # Expand values for batch/seq gather: [1,H,1,K,Dv] -> [B,H,S,K,Dv]
        values = self.values.unsqueeze(0).unsqueeze(2).expand(B, H, S, K, Dv)
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, -1, -1, Dv)  # [B,H,S,top_k,Dv]
        topk_values = tensor_ops.gather_along_dim(values, gather_idx, dim=3)  # [B,H,S,top_k,Dv]

        attn = torch.softmax(topk_scores, dim=-1).unsqueeze(-1)  # [B,H,S,top_k,1]
        weighted = (attn * topk_values).sum(dim=3)  # [B,H,S,Dv]
        output = weighted.permute(0, 2, 1, 3).contiguous().view(B, S, H * Dv)
        output = self.output_net(output)

        gate = torch.sigmoid(self.gate1(queries))
        fused = self.gate_mix * (gate * output) + (1.0 - self.gate_mix) * self.gate2(queries)
        return fused, topk_scores


class EpisodicMemory(nn.Module):
    """Episodic memory with learnable slots and attention-based retrieval."""

    def __init__(
        self,
        memory_size: int,
        memory_dim: int,
        query_dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.memory = nn.Parameter(torch.randn(1, memory_size, memory_dim) / (memory_dim ** 0.5))
        self.query_proj = nn.Linear(query_dim, memory_dim)
        self.attn = MultiHeadAttention(memory_dim, num_heads, dropout=dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.query_proj.weight)
        if self.query_proj.bias is not None:
            nn.init.zeros_(self.query_proj.bias)

    def forward(self, query: torch.Tensor, update: bool = False, decay: float = 0.9) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = query.size(0)
        q = self.query_proj(query).unsqueeze(1)  # [B,1,M]
        mem = self.memory.expand(B, -1, -1)      # [B,S,M]
        retrieved, attn = self.attn(q, mem, mem)
        retrieved = retrieved.squeeze(1)          # [B,M]
        importance = torch.norm(self.memory.squeeze(0), dim=1)  # [S]
        if self.training and update:
            with torch.no_grad():
                avg_attn = attn.mean(dim=1).mean(dim=0)  # [S]
                avg_ret = retrieved.mean(dim=0)          # [M]
                mem_update = avg_attn.view(-1, 1) @ avg_ret.view(1, -1)  # [S,M]
                self.memory.data = self.memory.data * decay + mem_update.unsqueeze(0) * (1.0 - decay)
        return retrieved, attn.squeeze(1), importance.expand(B, -1)


class WorkingMemoryBuffer(nn.Module):
    """Short-term working memory buffer with priorities and attention read."""

    def __init__(self, buffer_size: int, memory_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.buffer_size = buffer_size
        self.memory_dim = memory_dim
        self.buffer = nn.Parameter(torch.zeros(buffer_size, memory_dim), requires_grad=False)
        self.priorities = nn.Parameter(torch.zeros(buffer_size), requires_grad=False)
        self.priority_net = nn.Sequential(
            nn.Linear(memory_dim * 2, memory_dim), nn.ReLU(), nn.Linear(memory_dim, 1), nn.Sigmoid()
        )
        self.attn = MultiHeadAttention(memory_dim, num_heads)
        # Initialize priority net
        lin1: nn.Linear = self.priority_net[0]  # type: ignore[index]
        lin2: nn.Linear = self.priority_net[2]  # type: ignore[index]
        nn.init.xavier_uniform_(lin1.weight)
        nn.init.xavier_uniform_(lin2.weight)
        nn.init.zeros_(lin1.bias)
        nn.init.zeros_(lin2.bias)

    def write(self, input_data: torch.Tensor, priority: Optional[torch.Tensor] = None) -> None:
        B = input_data.size(0)
        if priority is None:
            priority = self.priority_net(torch.cat([input_data, input_data], dim=-1)).squeeze(-1)
        # Write to lowest priority slots
        with torch.no_grad():
            k = min(B, self.buffer_size)
            _, idx = torch.topk(self.priorities, k=k, largest=False)
            self.buffer[idx] = input_data[:k]
            self.priorities[idx] = priority[:k]

    def read(self, query: torch.Tensor, top_k: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B = query.size(0)
        q = query.unsqueeze(1)  # [B,1,D]
        if top_k is not None and top_k < self.buffer_size:
            with torch.no_grad():
                _, idx = torch.topk(self.priorities, k=int(top_k))
                subset = self.buffer[idx].unsqueeze(0).expand(B, -1, -1)  # [B,K,D]
        else:
            subset = self.buffer.unsqueeze(0).expand(B, -1, -1)  # [B,N,D]
        out, attn = self.attn(q, subset, subset)
        return out.squeeze(1), attn.squeeze(1)


