from typing import Optional, Tuple

import torch
import torch.nn as nn

from .configs import MemoryConfig, GriffinAdapterConfig
from .memory import ProductKeyMemory, EpisodicMemory, WorkingMemoryBuffer


class MemoryAdapter(nn.Module):
    def __init__(self, cfg: MemoryConfig, model_dim: int):
        super().__init__()
        self.enabled = cfg.enabled
        self.backend = cfg.backend
        if not self.enabled:
            self.stub = nn.Identity()
            return
        if self.backend == "slots":
            self.memory = nn.Parameter(torch.randn(1, cfg.memory_size, cfg.memory_dim) / (cfg.memory_dim ** 0.5))
            self.query_proj = nn.Linear(model_dim, cfg.memory_dim)
            self.value_proj = nn.Linear(cfg.memory_dim, model_dim)
            self.num_heads = cfg.num_heads
            self.head_dim = cfg.memory_dim // cfg.num_heads
            assert self.head_dim * cfg.num_heads == cfg.memory_dim
        elif self.backend == "pkm":
            self.pkm = ProductKeyMemory(
                query_dim=model_dim,
                key_dim=cfg.key_dim,
                value_dim=cfg.memory_dim,
                num_heads=cfg.num_heads,
                num_keys_per_head=cfg.num_keys_per_head,
                top_k=cfg.top_k,
            )
            self.out_proj = nn.Linear(model_dim, model_dim)
        elif self.backend == "episodic":
            self.ep = EpisodicMemory(cfg.memory_size, cfg.memory_dim, model_dim)
            self.out_proj = nn.Linear(cfg.memory_dim, model_dim)
        elif self.backend == "working":
            self.wm = WorkingMemoryBuffer(cfg.buffer_size, cfg.memory_dim)
            self.query_proj = nn.Linear(model_dim, cfg.memory_dim)
            self.out_proj = nn.Linear(cfg.memory_dim, model_dim)
        else:
            raise ValueError(f"Unknown memory backend: {self.backend}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "enabled", False):
            return x
        if self.backend == "slots":
            bsz, seqlen, _ = x.shape
            q = self.query_proj(x)
            memory = self.memory.expand(bsz, -1, -1)
            q = q.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
            k = memory.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v = k
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
            return x + self.value_proj(out)
        if self.backend == "pkm":
            # Expose PKM gate mix knob via config on construction
            out, _ = self.pkm(x)
            return x + self.out_proj(out)
        if self.backend == "episodic":
            bsz, seqlen, _ = x.shape
            q = x.mean(dim=1) if getattr(self, "episodic_query", "mean") == "mean" else x[:, -1]
            retrieved, _, _ = self.ep(q, update=self.training, decay=getattr(self, "slots_decay", 0.9))
            retrieved = retrieved.unsqueeze(1).expand(-1, seqlen, -1)
            return x + self.out_proj(retrieved)
        if self.backend == "working":
            bsz, seqlen, _ = x.shape
            q_src = x[:, -1] if getattr(self, "working_query", "last") == "last" else x.mean(dim=1)
            q = self.query_proj(q_src)
            if self.training or getattr(self, "write_during_eval", False):
                # Aggregate to fixed-size writes (B, D)
                self.wm.write(self.query_proj(x).mean(dim=1).detach())
            topk = getattr(self, "working_top_k", 0) or None
            retrieved, _ = self.wm.read(q, top_k=topk)
            retrieved = retrieved.unsqueeze(1).expand(bsz, seqlen, -1)
            return x + self.out_proj(retrieved)
        return x


class GriffinAdapter(nn.Module):
    def __init__(self, cfg: GriffinAdapterConfig, model_dim: int):
        super().__init__()
        self.enabled = cfg.enabled
        if not self.enabled:
            self.stub = nn.Identity()
            return
        rnn_width = cfg.rnn_width
        self.in_proj = nn.Linear(model_dim, rnn_width)
        # Keep sequence length unchanged
        self.temporal = nn.Conv1d(rnn_width, rnn_width, kernel_size=3, padding=1, groups=rnn_width)
        self.out_proj = nn.Linear(rnn_width, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "enabled", False):
            return x
        h = self.in_proj(x)
        h = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        return x + self.out_proj(h)


