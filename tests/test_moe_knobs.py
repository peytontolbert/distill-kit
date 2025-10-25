import torch

from model import ModelConfig, MoEConfig, build_model


def test_moe_combine_mode_mean_and_dropout():
    cfg = ModelConfig(
        vocab_size=96,
        dim=96,
        n_layers=2,
        n_heads=4,
        moe=MoEConfig(
            enabled=True,
            num_experts=4,
            top_k=2,
            capacity_factor=1.0,
            router_temperature=0.7,
            router_dropout=0.1,
            aux_loss_coef=0.5,
            combine_mode="mean",
            expert_activation="relu",
            expert_dropout=0.1,
        ),
    )
    m = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    y = m(x)
    assert y.shape == (2, 10, cfg.vocab_size)
    # Ensure aux is cached somewhere
    found_aux = any(getattr(mod, "last_aux_loss", None) is not None for mod in m.modules())
    assert found_aux


