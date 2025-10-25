import torch

from model import ModelConfig, build_model


def test_initialization_variants():
    for init in ["kaiming", "xavier", "orthogonal", "normal", "uniform"]:
        cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, init_type=init)
        m = build_model(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        y = m(x)
        assert y.shape == (2, 8, cfg.vocab_size)


