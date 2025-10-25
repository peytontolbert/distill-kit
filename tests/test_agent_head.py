import torch

from model import ModelConfig, build_agent_head


def test_agent_head_shapes_discrete():
    cfg = ModelConfig(agent_enabled=True, agent_state_dim=32, agent_hidden_dim=64, agent_action_dim=7, agent_discrete=True)
    agent = build_agent_head(cfg)
    assert agent is not None
    state = torch.randn(2, 5, cfg.agent_state_dim)
    pi = agent(state, deterministic=True)
    assert pi.shape == (2, cfg.agent_action_dim)


def test_agent_head_shapes_continuous():
    cfg = ModelConfig(agent_enabled=True, agent_state_dim=16, agent_hidden_dim=32, agent_action_dim=4, agent_discrete=False)
    agent = build_agent_head(cfg)
    assert agent is not None
    state = torch.randn(3, 4, cfg.agent_state_dim)
    mean = agent(state, deterministic=True)
    assert mean.shape == (3, cfg.agent_action_dim)


