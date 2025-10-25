import torch
import pytest

from model import ModelConfig, MemoryConfig, build_model


@pytest.mark.parametrize("top_k", [1, 8])
def test_pkm_topk_selection_and_gate_mix_extremes(top_k):
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=1,
        n_heads=4,
        memory=MemoryConfig(
            enabled=True,
            backend="pkm",
            key_dim=16,
            memory_dim=16,
            num_heads=2,
            num_keys_per_head=32,
            top_k=top_k,
            pkm_gate_mix=1.0,
        ),
    )
    m = build_model(cfg).eval()
    # Locate PKM and test determinism/top-k shapes and gate mix extremes
    mem_adapters = [mod for mod in m.modules() if hasattr(mod, "pkm")]
    assert mem_adapters
    pkm = mem_adapters[0].pkm
    # Deterministic with fixed seed and identical queries
    torch.manual_seed(123)
    q1 = torch.randn(2, 5, cfg.dim)
    y1, topk1 = pkm(q1)
    torch.manual_seed(123)
    q2 = torch.randn(2, 5, cfg.dim)
    y2, topk2 = pkm(q2)
    assert torch.allclose(y1, y2)
    assert torch.allclose(topk1, topk2)
    # topk selection size equals configured top_k per head
    assert topk1.shape[-1] == top_k

    # Gate mix extremes 1 -> use gate1*output, 0 -> gate2(query)
    pkm.gate_mix = 1.0
    y_a, _ = pkm(torch.randn(2, 5, cfg.dim))
    pkm.gate_mix = 0.0
    y_b, _ = pkm(torch.randn(2, 5, cfg.dim))
    assert not torch.allclose(y_a, y_b)


def test_episodic_decay_and_query_modes():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=1,
        n_heads=4,
        memory=MemoryConfig(
            enabled=True,
            backend="episodic",
            memory_size=32,
            memory_dim=32,
            episodic_query="last",
            slots_update_decay=0.5,
        ),
    )
    m = build_model(cfg)
    m.train()
    # Snapshot memory before updates
    mem_mods = [mod for mod in m.modules() if getattr(mod, "backend", None) == "episodic"]
    assert mem_mods
    ep = mem_mods[0].ep
    mem_before = ep.memory.detach().clone()
    # Run multiple steps to change memory (training mode triggers updates)
    for _ in range(3):
        m(torch.randint(0, cfg.vocab_size, (2, 6)))
    mem_after = ep.memory.detach().clone()
    assert not torch.allclose(mem_before, mem_after)
    # Switch to eval and compare last vs mean query on identical tokens
    m.eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 6))
    mem_mods[0].episodic_query = "last"
    y_last = m(tokens)
    mem_mods[0].episodic_query = "mean"
    y_mean = m(tokens)
    assert not torch.allclose(y_last, y_mean)


def test_working_memory_honors_topk_and_write_toggle():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=1,
        n_heads=4,
        memory=MemoryConfig(
            enabled=True,
            backend="working",
            buffer_size=16,
            memory_dim=32,
            working_top_k=4,
            write_during_eval=False,
        ),
    )
    m = build_model(cfg)
    m.eval()
    # Ensure no writes during eval when toggle is False
    wm_mods = [mod for mod in m.modules() if getattr(mod, "backend", None) == "working"]
    assert wm_mods
    wm = wm_mods[0].wm
    before = wm.buffer.clone()
    _ = m(torch.randint(0, cfg.vocab_size, (2, 6)))
    assert torch.allclose(before, wm.buffer)

    # Enable writes during eval and ensure buffer updates but size not exceeded
    wm_mods[0].write_during_eval = True
    _ = m(torch.randint(0, cfg.vocab_size, (4, 6)))
    assert wm.buffer.shape[0] == cfg.memory.buffer_size
    assert not torch.allclose(before, wm.buffer)

import torch

from model import ModelConfig, MemoryConfig, GriffinAdapterConfig, build_model


def _run_forward(cfg: ModelConfig) -> torch.Size:
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = m(x)
    return y.shape


def test_memory_backend_episodic():
    cfg = ModelConfig(
        vocab_size=128,
        dim=128,
        n_layers=2,
        n_heads=4,
        memory=MemoryConfig(enabled=True, backend="episodic", memory_dim=128, num_heads=4, episodic_query="mean", slots_update_decay=0.95),
    )
    shape = _run_forward(cfg)
    assert shape == (2, 12, cfg.vocab_size)


def test_memory_backend_working():
    cfg = ModelConfig(
        vocab_size=128,
        dim=128,
        n_layers=2,
        n_heads=4,
        memory=MemoryConfig(enabled=True, backend="working", memory_dim=128, buffer_size=64, working_top_k=16, working_query="last"),
    )
    shape = _run_forward(cfg)
    assert shape == (2, 12, cfg.vocab_size)


def test_memory_with_griffin_adapter():
    cfg = ModelConfig(
        vocab_size=128,
        dim=128,
        n_layers=2,
        n_heads=4,
        memory=MemoryConfig(enabled=True, backend="slots", memory_dim=128, num_heads=4),
        griffin=GriffinAdapterConfig(enabled=True, rnn_width=128),
    )
    shape = _run_forward(cfg)
    assert shape == (2, 12, cfg.vocab_size)


