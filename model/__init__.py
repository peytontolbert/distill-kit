"""
CompleteModel - unified programming-focused decoder model with distillation utilities.

Public API exposes:
- configs: ModelConfig, MoEConfig, MemoryConfig, GriffinAdapterConfig, DistillConfig
- build_model: factory for constructing the model
- distill: distillation entrypoints
"""

from .configs import (
    ModelConfig,
    MoEConfig,
    MemoryConfig,
    GriffinAdapterConfig,
    DistillConfig,
)
from .factory import (
    build_model,
    build_agent_head,
    build_from_composition,
    build_architecture_from_constraints,
    build_swarm,
    build_multi_agent_swarm,
    build_rnn,
)
from .composition import LayerFactory, BlockComposer, ArchitectureGenerator, LayerConfig
from .swarm import SwarmComposer, SwarmNetwork, MultiAgentSwarm
from .embeddings import PositionalEncoding, StateActionEmbedding
from .transformer_encoder import TransformerEncoder, TransformerEncoderLayer, MultiHeadAttention
from .masking import create_padding_mask, create_causal_mask, combine_masks, get_sequence_lengths
from .losses import ActionPredictionLoss
from .weight_transfer import extract_llama_state_dict, init_decoder_from_llama, summarize_transfer_report
from .distill import TeacherWrapper, distill_step, distill_loss_from_logits
from .checkpoint import save_checkpoint, load_checkpoint, resize_token_embeddings
from .rnn import RNNModel

__all__ = [
    "ModelConfig",
    "MoEConfig",
    "MemoryConfig",
    "GriffinAdapterConfig",
    "DistillConfig",
    "build_model",
    "build_agent_head",
    "build_from_composition",
    "build_architecture_from_constraints",
    "build_swarm",
    "build_multi_agent_swarm",
    "build_rnn",
    "LayerConfig",
    "LayerFactory",
    "BlockComposer",
    "ArchitectureGenerator",
    "SwarmComposer",
    "SwarmNetwork",
    "MultiAgentSwarm",
    "PositionalEncoding",
    "StateActionEmbedding",
    "TransformerEncoder",
    "TransformerEncoderLayer",
    "MultiHeadAttention",
    "create_padding_mask",
    "create_causal_mask",
    "combine_masks",
    "get_sequence_lengths",
    "ActionPredictionLoss",
    "extract_llama_state_dict",
    "init_decoder_from_llama",
    "summarize_transfer_report",
    "TeacherWrapper",
    "distill_step",
    "distill_loss_from_logits",
    "save_checkpoint",
    "load_checkpoint",
    "resize_token_embeddings",
    "RNNModel",
]


