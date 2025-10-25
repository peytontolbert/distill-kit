import torch
import pytest

from model import ModelConfig, MoEConfig, build_model


def _count_expert_batch_sizes(moe_ff):
    sizes = []
    for e in moe_ff.experts:
        # Attach a counter by wrapping forward once
        sizes.append(0)
    return sizes


def test_moe_topk_not_exceed_num_experts_raises():
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=1,
        n_heads=4,
        moe=MoEConfig(enabled=True, num_experts=2, top_k=3, capacity_factor=1.0),
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 4))
    with pytest.raises(RuntimeError):  # torch.topk will raise when k > num_experts
        _ = m(x)


def test_moe_capacity_is_respected_and_aux_positive():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=1,
        n_heads=4,
        moe=MoEConfig(enabled=True, num_experts=4, top_k=2, capacity_factor=0.5, aux_loss_coef=1.0),
    )
    m = build_model(cfg)
    # Put MoE into train mode to produce aux loss
    m.train()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    # Monkeypatch experts to record batch sizes hitting each expert
    moe_mods = [mod for mod in m.modules() if hasattr(mod, "router")]
    assert moe_mods, "MoE module not found"
    moe_ff = moe_mods[0]
    seen_batch_sizes = [0 for _ in moe_ff.experts]
    orig_forwards = []
    for idx, expert in enumerate(moe_ff.experts):
        orig_forwards.append(expert.forward)
        def make_wrapped(i):
            def wrapped(inp):
                nonlocal seen_batch_sizes
                seen_batch_sizes[i] = max(seen_batch_sizes[i], inp.shape[0])
                return orig_forwards[i](inp)
            return wrapped
        expert.forward = make_wrapped(idx)  # type: ignore[method-assign]

    _ = m(x)

    # Restore forwards to avoid side effects across tests
    for i, expert in enumerate(moe_ff.experts):
        expert.forward = orig_forwards[i]

    # Verify capacity and aux
    moe_mods = [mod for mod in m.modules() if hasattr(mod, "router")]
    tokens = x.numel()
    cap = moe_ff.router.capacity(tokens)
    for bs in seen_batch_sizes:
        if bs > 0:
            assert bs <= cap
    # Aux loss is produced and positive
    assert getattr(moe_ff, "last_aux_loss", None) is not None
    assert moe_ff.last_aux_loss.detach().item() > 0.0
    # Capacity sanity: capacity must be at least 1 and <= k * tokens / num_experts * factor rounded
    assert cap >= 1


def test_moe_combine_mode_sum_equals_mean_when_k_is_one():
    torch.manual_seed(42)
    base = dict(vocab_size=64, dim=64, n_layers=1, n_heads=4)
    tokens = torch.randint(0, 64, (2, 12))

    cfg_sum = ModelConfig(**base, moe=MoEConfig(enabled=True, num_experts=4, top_k=1, combine_mode="sum"))
    cfg_mean = ModelConfig(**base, moe=MoEConfig(enabled=True, num_experts=4, top_k=1, combine_mode="mean"))

    m_sum = build_model(cfg_sum).eval()
    m_mean = build_model(cfg_mean).eval()
    # Use identical weights
    m_mean.load_state_dict(m_sum.state_dict())

    with torch.no_grad():
        y_sum = m_sum(tokens)
        y_mean = m_mean(tokens)
    # For K=1, mean and sum should match exactly
    assert torch.allclose(y_sum, y_mean, atol=0, rtol=0)


