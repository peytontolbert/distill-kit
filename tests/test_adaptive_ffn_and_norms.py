import torch

from model import ModelConfig, build_model


def test_adaptive_ffn_forward():
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=2,
        n_heads=4,
        use_adaptive_ffn=True,
        act_max_layers=2,
        act_min_layers=1,
        act_halting_threshold=0.9,
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = m(x)
    assert y.shape == (2, 16, cfg.vocab_size)


