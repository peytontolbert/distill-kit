from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    path: str,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    state: Dict[str, Any] = {
        "model": model.state_dict(),
        "extra": extra or {},
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt.get("model", {}), strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])  # type: ignore[arg-type]
        except Exception:
            pass
    if scheduler is not None and "scheduler" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])  # type: ignore[arg-type]
        except Exception:
            pass
    return {
        "extra": ckpt.get("extra", {}),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }


def resize_token_embeddings(model: nn.Module, new_vocab_size: int, embedding_attr: str = "tok_embeddings", output_attr: str = "output") -> None:
    emb: nn.Embedding = getattr(model, embedding_attr)
    out: nn.Linear = getattr(model, output_attr)
    old_vocab, dim = emb.num_embeddings, emb.embedding_dim
    if new_vocab_size == old_vocab:
        return
    new_emb = nn.Embedding(new_vocab_size, dim, padding_idx=0)
    overlap = min(old_vocab, new_vocab_size)
    if overlap > 0:
        new_emb.weight.data[:overlap] = emb.weight.data[:overlap]
    if new_vocab_size > old_vocab:
        nn.init.normal_(new_emb.weight.data[old_vocab:], mean=0.0, std=0.02)
    setattr(model, embedding_attr, new_emb)
    new_out = nn.Linear(dim, new_vocab_size, bias=False)
    if overlap > 0:
        new_out.weight.data[:overlap] = out.weight.data[:overlap]
    if new_vocab_size > old_vocab:
        nn.init.normal_(new_out.weight.data[old_vocab:], mean=0.0, std=0.02)
    setattr(model, output_attr, new_out)


