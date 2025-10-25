import torch
import pytest

from model import ModelConfig, MemoryConfig, GriffinAdapterConfig, build_model


def test_adapters_disabled_identity_and_enabled_shape_preservation():
    cfg_off = ModelConfig(vocab_size=32, dim=32, n_layers=1, n_heads=4, memory=MemoryConfig(enabled=False), griffin=GriffinAdapterConfig(enabled=False))
    m_off = build_model(cfg_off).eval()
    x = torch.randint(0, cfg_off.vocab_size, (2, 5))
    y_off = m_off(x)
    assert y_off.shape == (2, 5, cfg_off.vocab_size)

    cfg_on = ModelConfig(
        vocab_size=32,
        dim=32,
        n_layers=1,
        n_heads=4,
        memory=MemoryConfig(enabled=True, backend="slots", memory_dim=32, num_heads=4, memory_size=8),
        griffin=GriffinAdapterConfig(enabled=True, rnn_width=16),
    )
    m_on = build_model(cfg_on).eval()
    y_on = m_on(x)
    assert y_on.shape == (2, 5, cfg_on.vocab_size)


@pytest.mark.parametrize("init_type", ["kaiming", "xavier", "orthogonal", "normal", "uniform"]) 
def test_initializer_statistics_and_orthogonality(init_type):
    cfg = ModelConfig(vocab_size=32, dim=32, n_layers=1, n_heads=4, init_type=init_type)
    m = build_model(cfg)
    # Check dist stats for a representative weight
    w = None
    for mod in m.modules():
        if hasattr(mod, "weight"):
            w = getattr(mod, "weight")
            if w is not None and w.ndim >= 2:
                break
    assert w is not None
    mean = w.data.mean().abs().item()
    std = w.data.std().item()
    assert std > 0 and std < 5.0
    assert mean < 1.0
    if init_type == "orthogonal":
        flat = w.data
        rows = flat.shape[0]
        mat = flat.view(rows, -1)
        gram = mat @ mat.t()
        ident = torch.eye(rows, device=gram.device, dtype=gram.dtype)
        diff = (gram - ident).abs().mean().item()
        assert diff < 0.2


