import torch

from model import MemoryConfig, ModelConfig, build_model


def test_adaptive_attention_eval_is_deterministic():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=32,
        dim=16,
        n_layers=1,
        n_heads=4,
        attention_type="adaptive",
        attn_adaptive_threshold=1,
    )
    model = build_model(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 4))

    with torch.no_grad():
        y1 = model(tokens)
        y2 = model(tokens)

    assert torch.allclose(y1, y2)


def test_generate_falls_back_for_memory_adapters():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=32,
        dim=16,
        n_layers=1,
        n_heads=4,
        memory=MemoryConfig(enabled=True, backend="slots", memory_dim=16, num_heads=4),
    )
    model = build_model(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 3))

    out, cache = model.generate(tokens, max_new_tokens=2, temperature=0)

    assert out.shape == (1, 5)
    assert cache is None


def test_generate_uses_dynamic_routing_ffn_paths():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=32,
        dim=16,
        n_layers=1,
        n_heads=4,
        use_dynamic_routing_ffn=True,
        routing_num_paths=2,
    )
    model = build_model(cfg).eval()
    first_path = model.layers[0].paths[0]
    original_forward = first_path.forward
    calls = {"count": 0}

    def wrapped(x):
        calls["count"] += 1
        return original_forward(x)

    first_path.forward = wrapped
    tokens = torch.randint(0, cfg.vocab_size, (1, 3))

    out, cache = model.generate(tokens, max_new_tokens=1, temperature=0, return_kv_cache=True)

    assert out.shape == (1, 4)
    assert cache is not None
    assert calls["count"] > 0
