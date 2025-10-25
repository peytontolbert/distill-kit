import pytest

from model import ModelConfig, MemoryConfig, MoEConfig, build_model


def test_invalid_heads_dimension_raises():
    # dim not divisible by n_heads triggers assertion in attention
    cfg = ModelConfig(vocab_size=16, dim=30, n_layers=1, n_heads=4)
    with pytest.raises(AssertionError):
        _ = build_model(cfg)


def test_unknown_memory_backend_raises():
    cfg = ModelConfig(vocab_size=16, dim=32, n_layers=1, n_heads=4, memory=MemoryConfig(enabled=True, backend="does_not_exist"))
    with pytest.raises(ValueError):
        _ = build_model(cfg)


def test_moe_k_greater_than_experts_raises():
    cfg = ModelConfig(vocab_size=16, dim=32, n_layers=1, n_heads=4, moe=MoEConfig(enabled=True, num_experts=2, top_k=3))
    m = build_model(cfg)
    import torch
    with pytest.raises(RuntimeError):
        _ = m(torch.randint(0, cfg.vocab_size, (1, 4)))


