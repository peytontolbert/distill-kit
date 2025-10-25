import torch

from model import ModelConfig, MoEConfig, build_model


def test_moe_aux_loss_attribute():
    cfg = ModelConfig(
        vocab_size=64,
        dim=64,
        n_layers=2,
        n_heads=4,
        moe=MoEConfig(enabled=True, num_experts=4, top_k=2, capacity_factor=1.0),
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    _ = m(x)
    # At least one block should have aux loss cached
    found = False
    for module in m.modules():
        if hasattr(module, "last_aux_loss"):
            found = True
            break
    assert found


