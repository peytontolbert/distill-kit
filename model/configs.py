from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MoEConfig:
    enabled: bool = False
    num_experts: int = 4
    top_k: int = 1
    capacity_factor: float = 1.0
    router_noise_epsilon: float = 1e-2
    router_temperature: float = 1.0
    router_dropout: float = 0.0
    aux_loss_coef: float = 1.0
    combine_mode: str = "sum"  # "sum" or "mean"
    expert_activation: str = "silu"  # "relu" or "silu"
    expert_dropout: float = 0.0
    # aux/balance improvements
    aux_type: str = "entropy"  # "entropy" | "l2" | "none"
    aux_eps: float = 1e-9       # numerical stability for entropy calc
    aux_fp32: bool = True       # compute aux in fp32 for stability


@dataclass
class MemoryConfig:
    enabled: bool = False
    # backend: "slots" (learned slots), "pkm" (product-key), "episodic", "working"
    backend: str = "slots"
    memory_size: int = 1024
    memory_dim: int = 512
    num_heads: int = 8
    attn_dropout: float = 0.0
    # PKM-specific
    key_dim: int = 64
    num_keys_per_head: int = 256
    top_k: int = 32
    pkm_gate_mix: float = 1.0
    # Working memory specific
    buffer_size: int = 1024
    working_top_k: int = 0  # 0 = use all
    write_during_eval: bool = False
    working_query: str = "last"  # "last" or "mean"
    # Episodic-specific
    episodic_query: str = "mean"  # "mean" or "last"
    slots_update_decay: float = 0.9


@dataclass
class GriffinAdapterConfig:
    enabled: bool = False
    rnn_width: int = 1536


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    dim: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    max_seq_len: int = 4096
    dropout: float = 0.0
    ffn_multiplier: float = 4.0
    rope_theta: float = 10000.0
    # initialization
    init_type: str = "kaiming"  # "xavier" | "kaiming" | "orthogonal" | "normal" | "uniform"
    init_nonlinearity: str = "silu"  # used for kaiming gain
    init_distribution: str = "normal"  # for kaiming/xavier variants when applicable
    # attention
    attention_type: str = "mha"  # "mha" | "linear" | "adaptive"
    attn_adaptive_threshold: int = 1024
    attn_mix_gate_init: float = 0.5
    # norm
    norm_type: str = "rms"  # "rms" | "layer" | "adaptive"
    structured_dropout_p: float = 0.0
    structured_dropout_p_start: float = 0.0
    structured_dropout_p_end: float = 0.0
    # adaptive FFN (ACT)
    use_adaptive_ffn: bool = False
    act_max_layers: int = 3
    act_min_layers: int = 1
    act_halting_threshold: float = 0.9
    # smart dense
    use_smart_dense_ffn: bool = False
    smart_dense_activation: str = "silu"
    smart_dense_dynamic_growth: bool = False
    smart_dense_growth_min_steps: int = 100
    smart_dense_saturation_threshold: float = 0.95
    smart_dense_grad_norm_threshold: float = 0.0
    # gated residual
    use_gated_residual: bool = False
    # dynamic routing FFN (alternative to MoE)
    use_dynamic_routing_ffn: bool = False
    routing_num_paths: int = 2
    routing_temperature: float = 1.0
    # agent head
    agent_enabled: bool = False
    agent_state_dim: int = 128
    agent_hidden_dim: int = 256
    agent_action_dim: int = 16
    agent_discrete: bool = True
    agent_num_heads: int = 4
    agent_num_layers: int = 2
    agent_dropout: float = 0.0
    agent_use_value: bool = True
    moe: MoEConfig = field(default_factory=MoEConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    griffin: GriffinAdapterConfig = field(default_factory=GriffinAdapterConfig)


@dataclass
class DistillConfig:
    temperature: float = 1.0
    alpha_kl: float = 1.0
    alpha_ce: float = 1.0
    teacher_dim: Optional[int] = None


