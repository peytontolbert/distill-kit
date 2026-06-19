from typing import Optional, List, Tuple, Dict, Any

import torch.nn as nn

from .configs import ModelConfig
from .architecture import DecoderModel
from .adapters import MemoryAdapter, GriffinAdapter
from .moe import MoEFeedForward
from .agent import AgentHead
from .composition import LayerFactory, BlockComposer, ArchitectureGenerator, LayerConfig
from .swarm import SwarmComposer, MultiAgentSwarm
from .rnn import RNNModel


def build_model(cfg: ModelConfig) -> nn.Module:
    # Provide SmartDense growth kwargs to blocks when enabled
    smart_growth_kwargs = None
    if getattr(cfg, "use_smart_dense_ffn", False):
        smart_growth_kwargs = {
            "dynamic_growth": getattr(cfg, "smart_dense_dynamic_growth", False),
            "growth_min_steps": getattr(cfg, "smart_dense_growth_min_steps", 100),
            "growth_saturation_threshold": getattr(cfg, "smart_dense_saturation_threshold", 0.95),
            "growth_grad_norm_threshold": getattr(cfg, "smart_dense_grad_norm_threshold", 0.0),
        }
    # Rebuild DecoderModel to pass kwargs down via TransformerBlock
    model = DecoderModel(cfg)
    if smart_growth_kwargs is not None:
        for i, block in enumerate(model.layers):
            # Recreate FFN if it's a plain FeedForward with SmartDense support
            if hasattr(block, "ff") and isinstance(getattr(block, "ff"), object):
                try:
                    # Patch in growth kwargs if FeedForward supports it
                    if hasattr(block.ff, "w1") and isinstance(getattr(block.ff, "w1", None), object):
                        for dense_name in ("w1", "w2", "w3"):
                            dense = getattr(block.ff, dense_name, None)
                            if hasattr(dense, "dynamic_growth"):
                                for k, v in smart_growth_kwargs.items():
                                    setattr(dense, k, v)
                except Exception:
                    pass

    # Wrap FFN with MoE if enabled by replacing FeedForward modules
    if cfg.moe.enabled:
        for i, block in enumerate(model.layers):
            moe_ff = MoEFeedForward(cfg.dim, cfg.ffn_multiplier, cfg.moe)
            block.ff = moe_ff  # type: ignore

    # Insert adapters as residuals after each block if enabled
    if cfg.memory.enabled or cfg.griffin.enabled:
        from torch import nn as _nn

        new_layers = []
        for block in model.layers:
            if cfg.memory.enabled or cfg.griffin.enabled:
                mem_ad = None
                if cfg.memory.enabled:
                    mem_ad = MemoryAdapter(cfg.memory, cfg.dim)
                    if hasattr(mem_ad, "pkm"):
                        try:
                            mem_ad.pkm.gate_mix = cfg.memory.pkm_gate_mix
                        except Exception:
                            pass
                    if hasattr(mem_ad, "ep"):
                        setattr(mem_ad, "slots_decay", cfg.memory.slots_update_decay)
                        setattr(mem_ad, "episodic_query", cfg.memory.episodic_query)
                    if hasattr(mem_ad, "wm"):
                        setattr(mem_ad, "working_query", cfg.memory.working_query)
                        setattr(mem_ad, "working_top_k", cfg.memory.working_top_k)
                        setattr(mem_ad, "write_during_eval", cfg.memory.write_during_eval)

                griff = GriffinAdapter(cfg.griffin, cfg.dim) if cfg.griffin.enabled else None

                class BlockWithAdapters(_nn.Module):
                    def __init__(self, blk: _nn.Module, mem: Optional[_nn.Module], griff_ad: Optional[_nn.Module]):
                        super().__init__()
                        self.blk = blk
                        self.mem = mem
                        self.griff = griff_ad
                        self.supports_kv_cache = False

                    def forward(self, x, freqs_cis, mask):
                        y = self.blk(x, freqs_cis, mask)
                        if self.mem is not None:
                            y = self.mem(y)
                        if self.griff is not None:
                            y = self.griff(y)
                        return y

                new_layers.append(BlockWithAdapters(block, mem_ad, griff))
            else:
                new_layers.append(block)
        model.layers = _nn.ModuleList(new_layers)

    return model


def build_agent_head(cfg: ModelConfig) -> Optional[nn.Module]:
    if not getattr(cfg, "agent_enabled", False):
        return None
    return AgentHead(
        state_dim=cfg.agent_state_dim,
        hidden_dim=cfg.agent_hidden_dim,
        action_dim=cfg.agent_action_dim,
        discrete=cfg.agent_discrete,
        num_heads=cfg.agent_num_heads,
        num_layers=cfg.agent_num_layers,
        dropout=cfg.agent_dropout,
        # tests expect the head to return only policy logits/means
        use_value=False,
    )



def build_from_composition(
    configs: List[LayerConfig],
    connections: Optional[List[Tuple[int, int]]] = None,
) -> nn.Module:
    """Build a composed block/network from lightweight layer configs.

    - Uses model.layers.SmartDense for "dense"
    - Supports optional custom connections for non-sequential graphs
    """
    factory = LayerFactory()
    composer = BlockComposer(factory)
    return composer.compose_block(configs, connections)


def build_architecture_from_constraints(
    input_shape: Tuple[int, ...],
    target_shape: Tuple[int, ...],
    constraints: Dict[str, Any],
) -> nn.Module:
    factory = LayerFactory()
    gen = ArchitectureGenerator(factory)
    return gen.generate_architecture(input_shape, target_shape, constraints)


def build_swarm(num_agents: int, agent_dim: int, comm_dim: int, num_heads: int = 4, dropout: float = 0.0) -> nn.Module:
    """Construct a simple swarm network decoupled from the LM.

    agent_dim -> comm_dim -> attention(comm_dim) -> project back to agent_dim per agent (via SwarmComposer)
    """
    composer = SwarmComposer(embed_dim=comm_dim, num_heads=num_heads, dropout=dropout)
    return composer.build(num_agents=num_agents, agent_dim=agent_dim)


def build_multi_agent_swarm(
    state_dim: int,
    action_dim: int,
    embed_dim: int,
    num_layers: int,
    num_heads: int,
    hidden_dim: int,
    max_seq_len: int,
    max_num_agents: int,
    discrete_actions: bool = True,
    dropout: float = 0.1,
) -> nn.Module:
    return MultiAgentSwarm(
        state_dim=state_dim,
        action_dim=action_dim,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
        max_num_agents=max_num_agents,
        discrete_actions=discrete_actions,
        dropout=dropout,
    )


def build_rnn(
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    output_dim: Optional[int] = None,
    rnn_type: str = "lstm",
    bidirectional: bool = False,
    dropout: float = 0.0,
    batch_first: bool = True,
) -> nn.Module:
    return RNNModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_dim=output_dim,
        rnn_type=rnn_type,  # type: ignore[arg-type]
        bidirectional=bidirectional,
        dropout=dropout,
        batch_first=batch_first,
    )

