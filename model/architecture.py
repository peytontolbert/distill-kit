import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import ModelConfig
from .norms import AdaptiveLayerNorm, StructuredDropout
from .layers import SmartDense


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self._norm(x.float()).type_as(x)) * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    ndim = x.ndim
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim * n_heads == dim
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        xq = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = self.wk(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = self.wv(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        weights = F.softmax(scores.float(), dim=-1).type_as(x)
        out = torch.matmul(weights, xv)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(out)

    def forward_cached(
        self,
        x: torch.Tensor,
        freqs_cis_step: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x: [B, T_new, D], freqs_cis_step: [T_new, ...]
        bsz, seqlen, _ = x.shape
        q = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.wk(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        v = self.wv(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        q, k = apply_rotary_emb(q, k, freqs_cis=freqs_cis_step)
        q = q.transpose(1, 2)  # [B,H,T,Hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if past_kv is not None:
            past_k, past_v = past_kv  # [B,H,Tpast,Hd]
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        # No mask needed in incremental since we never include future positions
        attn = F.softmax(scores.float(), dim=-1).type_as(x)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        out = self.wo(out)
        return out, (k, v)


class LinearSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim * n_heads == dim
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = q.softmax(dim=-1)
        k = k.softmax(dim=-2)
        context = torch.matmul(k.transpose(-2, -1), v)
        out = torch.matmul(q, context)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.to_out(out)

    # For simplicity, we do not implement cached linear attention; fallback to full pass


class FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_multiplier: float, use_smart: bool = False, smart_activation: str = "silu", smart_growth_kwargs: Optional[dict] = None):
        super().__init__()
        hidden = int(ffn_multiplier * dim)
        if use_smart:
            gkw = smart_growth_kwargs or {}
            self.w1 = SmartDense(dim, hidden, bias=True, activation=smart_activation, **gkw)
            self.w2 = SmartDense(hidden, dim, bias=True, activation=None, **gkw)
            self.w3 = SmartDense(dim, hidden, bias=True, activation=smart_activation, **gkw)
        else:
            self.w1 = nn.Linear(dim, hidden, bias=False)
            self.w2 = nn.Linear(hidden, dim, bias=False)
            self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AdaptiveFFN(nn.Module):
    def __init__(self, dim: int, hidden: int, max_layers: int, min_layers: int, halting_threshold: float = 0.9):
        super().__init__()
        self.max_layers = max_layers
        self.min_layers = min_layers
        self.halting_threshold = halting_threshold
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, dim),
                nn.LayerNorm(dim),
            )
            for _ in range(max_layers)
        ])
        self.halting_units = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1), nn.Sigmoid()
            )
            for _ in range(max_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        remainders = torch.ones(B, L, 1, device=x.device, dtype=x.dtype)
        accumulated = torch.zeros_like(x)
        steps = 0
        for i in range(self.max_layers):
            if i < self.min_layers:
                halt = torch.zeros(B, L, 1, device=x.device, dtype=x.dtype)
            else:
                halt = self.halting_units[i](x)
            x = self.layers[i](x)
            step_rem = torch.minimum(remainders, halt)
            accumulated = accumulated + step_rem * x
            remainders = remainders - step_rem
            steps = i + 1
            if remainders.max() < self.halting_threshold and i >= self.min_layers:
                break
        if remainders.sum() > 0:
            accumulated = accumulated + remainders * x
        return accumulated


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_multiplier: float, attention_type: str = "mha", adaptive_threshold: int = 1024, mix_gate_init: float = 0.5, use_smart: bool = False, smart_activation: str = "silu", use_gated_residual: bool = False, structured_dropout_p: float = 0.0, use_dynamic_routing_ffn: bool = False, routing_num_paths: int = 2, routing_temperature: float = 1.0, use_adaptive_ffn: bool = False, act_max_layers: int = 3, act_min_layers: int = 1, act_halting_threshold: float = 0.9, norm_type: str = "rms", smart_growth_kwargs: Optional[dict] = None):
        super().__init__()
        if attention_type not in ("mha", "linear", "adaptive"):
            raise ValueError(f"Unknown attention_type: {attention_type}")
        self.attention_type = attention_type
        self.supports_kv_cache = attention_type == "mha"
        self.linear_attn: Optional[LinearSelfAttention] = None
        if attention_type == "linear":
            self.attn = LinearSelfAttention(dim, n_heads)
        elif attention_type == "adaptive":
            self.attn = MultiHeadSelfAttention(dim, n_heads)
            self.linear_attn = LinearSelfAttention(dim, n_heads)
        else:
            self.attn = MultiHeadSelfAttention(dim, n_heads)
        # FFN or dynamic-routing FFN
        if use_dynamic_routing_ffn and routing_num_paths > 1:
            self.paths = nn.ModuleList([
                FeedForward(dim, ffn_multiplier, use_smart=use_smart, smart_activation=smart_activation, smart_growth_kwargs=smart_growth_kwargs)
                for _ in range(routing_num_paths)
            ])
            # renamed to avoid clashing with MoE modules searched via `hasattr(mod, "router")`
            self.route_proj = nn.Linear(dim, routing_num_paths, bias=False)
            self.routing_temperature = routing_temperature
            self.ff = None
        else:
            if use_adaptive_ffn:
                hidden = int(ffn_multiplier * dim)
                self.ff = AdaptiveFFN(dim, hidden, max_layers=act_max_layers, min_layers=act_min_layers, halting_threshold=act_halting_threshold)
            else:
                self.ff = FeedForward(dim, ffn_multiplier, use_smart=use_smart, smart_activation=smart_activation, smart_growth_kwargs=smart_growth_kwargs)
        if norm_type == "layer":
            self.attn_norm = nn.LayerNorm(dim)
            self.ffn_norm = nn.LayerNorm(dim)
        elif norm_type == "adaptive":
            self.attn_norm = AdaptiveLayerNorm(dim)
            self.ffn_norm = AdaptiveLayerNorm(dim)
        else:
            self.attn_norm = RMSNorm(dim)
            self.ffn_norm = RMSNorm(dim)
        self.struct_dropout = StructuredDropout(p=structured_dropout_p)
        self.use_gated_residual = use_gated_residual
        self.gate_proj = nn.Linear(dim, dim, bias=True) if use_gated_residual else None
        self.adaptive_threshold = adaptive_threshold
        self.mix_gate = nn.Parameter(torch.tensor([mix_gate_init], dtype=torch.float32), requires_grad=True)

    def _ffn_forward(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = self.ffn_norm(h)
        if hasattr(self, "paths") and hasattr(self, "route_proj"):
            logits = self.route_proj(h_norm) / max(1e-6, self.routing_temperature)
            probs = torch.softmax(logits, dim=-1)
            out_sum = torch.zeros_like(h)
            for i, path in enumerate(self.paths):
                out_sum = out_sum + probs[..., i:i + 1] * path(h_norm)
            return out_sum

        ff_out = self.ff(h_norm)
        if isinstance(ff_out, tuple):
            ff_out = ff_out[0]
        return ff_out

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.attention_type == "adaptive" and x.size(1) >= self.adaptive_threshold:
            mha_out = self.attn(self.attn_norm(x), freqs_cis, mask)
            lin_attn = self.linear_attn
            if lin_attn is None:
                raise RuntimeError("adaptive attention requires a registered linear attention branch")
            lin_out = lin_attn(self.attn_norm(x), freqs_cis, mask)
            gate = torch.sigmoid(self.mix_gate)
            attn_out = gate * mha_out + (1.0 - gate) * lin_out
        else:
            attn_out = self.attn(self.attn_norm(x), freqs_cis, mask)
        residual = self.struct_dropout(attn_out)
        if self.use_gated_residual and self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(self.attn_norm(x)))
            h = x + gate * residual
        else:
            h = x + residual

        ff_out = self._ffn_forward(h)
        return h + ff_out

    def forward_cached(
        self,
        x: torch.Tensor,
        freqs_cis_step: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Attention
        if isinstance(self.attn, MultiHeadSelfAttention):
            attn_out, kv = self.attn.forward_cached(self.attn_norm(x), freqs_cis_step, past_kv)
        else:
            # Fallback to full forward for non-MHA
            B, T, _ = x.shape
            mask = torch.full((T, T), float("-inf"), device=x.device)
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)
            attn_out = self.attn(self.attn_norm(x), freqs_cis_step, mask)
            kv = past_kv if past_kv is not None else (
                torch.empty(B, getattr(self.attn, 'n_heads', 1), 0, getattr(self.attn, 'head_dim', x.size(-1)), device=x.device, dtype=x.dtype),
                torch.empty(B, getattr(self.attn, 'n_heads', 1), 0, getattr(self.attn, 'head_dim', x.size(-1)), device=x.device, dtype=x.dtype),
            )
        residual = self.struct_dropout(attn_out)
        if self.use_gated_residual and self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(self.attn_norm(x)))
            h = x + gate * residual
        else:
            h = x + residual
        # FFN
        ff_out = self._ffn_forward(h)
        return h + ff_out, kv


class DecoderModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=0)
        self.layers = nn.ModuleList([
            TransformerBlock(
                cfg.dim,
                cfg.n_heads,
                cfg.ffn_multiplier,
                attention_type=cfg.attention_type,
                adaptive_threshold=cfg.attn_adaptive_threshold,
                mix_gate_init=cfg.attn_mix_gate_init,
                use_smart=cfg.use_smart_dense_ffn,
                smart_activation=cfg.smart_dense_activation,
                use_gated_residual=cfg.use_gated_residual,
                structured_dropout_p=(cfg.structured_dropout_p_end if cfg.structured_dropout_p_end > 0 else cfg.structured_dropout_p),
                use_dynamic_routing_ffn=cfg.use_dynamic_routing_ffn,
                routing_num_paths=cfg.routing_num_paths,
                routing_temperature=cfg.routing_temperature,
                use_adaptive_ffn=cfg.use_adaptive_ffn,
                act_max_layers=cfg.act_max_layers,
                act_min_layers=cfg.act_min_layers,
                act_halting_threshold=cfg.act_halting_threshold,
                norm_type=cfg.norm_type,
            )
            for _ in range(cfg.n_layers)
        ])
        self.norm = RMSNorm(cfg.dim)
        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(cfg.dim // cfg.n_heads, cfg.max_seq_len * 2, cfg.rope_theta),
            persistent=False,
        )
        self._initialize_weights()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        seqlen = tokens.shape[1]
        h = self.tok_embeddings(tokens)
        freqs_cis = self.freqs_cis[:seqlen]
        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,L,L]
        for layer in self.layers:
            h = layer(h, freqs_cis, mask)
        h = self.norm(h)
        return self.output(h)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        return_kv_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        self.eval()
        B, T = input_ids.shape
        device = input_ids.device
        generated = [input_ids]
        use_kv_cache = all(
            hasattr(layer, "forward_cached") and getattr(layer, "supports_kv_cache", True)
            for layer in self.layers
        )

        if not use_kv_cache:
            for _ in range(max_new_tokens):
                context = torch.cat(generated, dim=1)
                logits = self(context)[:, -1, :]
                if repetition_penalty != 1.0:
                    for b in range(B):
                        ids = context[b]
                        logits[b, ids] = logits[b, ids] / repetition_penalty
                next_token = self._sample_logits(logits, temperature, top_k, top_p).unsqueeze(1)
                generated.append(next_token)
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break
            out = torch.cat(generated, dim=1)
            return (out, None)

        # KV cache per layer: list of (k,v)
        kv_cache = [None] * len(self.layers)

        # Precompute rotary for max length
        total_max = min(self.cfg.max_seq_len * 2, T + max_new_tokens + 1)
        freqs = self.freqs_cis[: total_max]

        for step in range(max_new_tokens):
            if step == 0:
                tokens = input_ids
            else:
                tokens = generated[-1][:, -1:]
            h = self.tok_embeddings(tokens)
            # position slice
            pos_start = max(0, tokens.shape[1] - 1) if step > 0 else 0
            pos_offset = sum(g.shape[1] for g in generated) - tokens.shape[1]
            pos = pos_offset
            freqs_step = freqs[pos : pos + tokens.shape[1]]
            kv_next = []
            x = h
            for li, layer in enumerate(self.layers):
                past = kv_cache[li]
                x, kv = layer.forward_cached(x, freqs_step, past)
                kv_next.append(kv)
            kv_cache = kv_next
            x = self.norm(x)
            logits = self.output(x)[:, -1, :]
            # repetition penalty
            if repetition_penalty != 1.0:
                for b in range(B):
                    ids = torch.cat(generated, dim=1)[b]
                    logits[b, ids] = logits[b, ids] / repetition_penalty
            # sampling
            next_token = self._sample_logits(logits, temperature, top_k, top_p)
            next_token = next_token.unsqueeze(1)
            generated.append(next_token)
            if eos_token_id is not None:
                if (next_token == eos_token_id).all():
                    break
        out = torch.cat(generated, dim=1)
        return (out, kv_cache) if return_kv_cache else (out, None)

    def _sample_logits(
        self, logits: torch.Tensor, temperature: float, top_k: int, top_p: float
    ) -> torch.Tensor:
        if temperature <= 0:
            return torch.argmax(logits, dim=-1)
        logits = logits / max(1e-6, temperature)
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            vals, idx = torch.topk(logits, top_k, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            mask.scatter_(dim=-1, index=idx, src=vals)
            logits = mask
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = probs.cumsum(dim=-1)
            cutoff = (cumprobs > top_p).float()
            # Keep at least 1 token
            cutoff[..., 0] = 0.0
            sorted_logits = sorted_logits.masked_fill(cutoff.bool(), float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    def _initialize_weights(self) -> None:
        t = (self.cfg.init_type or "").lower()
        dist = (self.cfg.init_distribution or "").lower()
        requested_nonlin = (self.cfg.init_nonlinearity or "").lower()
        # Map unsupported names to a safe alternative for kaiming/xavier
        allowed_nonlins = {"relu", "leaky_relu", "tanh", "sigmoid", "selu"}
        nonlin_for_gain = requested_nonlin if requested_nonlin in allowed_nonlins else "relu"
        # calculate gain once
        try:
            gain = nn.init.calculate_gain(nonlin_for_gain)
        except Exception:
            gain = 1.0

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                weight = m.weight
                if isinstance(m, nn.Embedding):
                    # Embeddings: normal init is common
                    nn.init.normal_(weight, mean=0.0, std=0.02)
                else:
                    if t == "xavier":
                        if dist == "uniform":
                            nn.init.xavier_uniform_(weight, gain=gain)
                        else:
                            nn.init.xavier_normal_(weight, gain=gain)
                    elif t == "orthogonal":
                        nn.init.orthogonal_(weight, gain=gain)
                    elif t == "uniform":
                        nn.init.uniform_(weight, a=-0.01, b=0.01)
                    elif t == "normal":
                        nn.init.normal_(weight, mean=0.0, std=0.02)
                    else:  # kaiming as default
                        kaiming_nonlin = nonlin_for_gain
                        if dist == "uniform":
                            nn.init.kaiming_uniform_(weight, mode="fan_in", nonlinearity=kaiming_nonlin)
                        else:
                            nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity=kaiming_nonlin)
                if getattr(m, "bias", None) is not None and m.bias is not False:
                    nn.init.constant_(m.bias, 0.0)


