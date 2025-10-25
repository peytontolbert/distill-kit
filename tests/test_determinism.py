import torch

from model import ModelConfig, build_model


def test_fixed_seed_deterministic_logits():
    torch.manual_seed(1234)
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    m1 = build_model(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    y1 = m1(tokens)

    torch.manual_seed(1234)
    m2 = build_model(cfg).eval()
    y2 = m2(tokens)

    assert torch.allclose(y1, y2)


