import torch

from model import ModelConfig, MoEConfig, MemoryConfig, build_model


def test_build_and_forward_slots():
    cfg = ModelConfig(
        vocab_size=128,
        dim=128,
        n_layers=2,
        n_heads=4,
        moe=MoEConfig(enabled=True, num_experts=4, top_k=1),
        memory=MemoryConfig(enabled=True, backend="slots", memory_dim=128, num_heads=4),
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = m(x)
    assert y.shape == (2, 16, cfg.vocab_size)


def test_build_and_forward_pkm():
    cfg = ModelConfig(
        vocab_size=128,
        dim=128,
        n_layers=2,
        n_heads=4,
        moe=MoEConfig(enabled=False),
        memory=MemoryConfig(enabled=True, backend="pkm", memory_dim=64, key_dim=16, num_heads=4, num_keys_per_head=64, top_k=8),
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = m(x)
    assert y.shape == (2, 16, cfg.vocab_size)


