distill-kit

A programming‑focused PyTorch toolkit for building and distilling decoder models. Includes Mixture‑of‑Experts (MoE), pluggable memory backends, composition utilities, and checkpoint compatibility.

Import path: `model`

What is `model/`?
- `__init__.py`: Public exports (configs, builders, distill, checkpoint, utilities)
- `architecture.py`: Decoder‑only Transformer core with RoPE, RMSNorm, cached generation
- `configs.py`: Dataclasses for model/MoE/memory/adapters/distillation knobs
- `factory.py`: High‑level builders (`build_model`, `build_agent_head`, composition/swarm/RNN)
- `moe.py`: Router, expert FFN, and capacity‑aware top‑k routing with aux loss
- `memory.py`: Product‑Key Memory, Episodic slots, Working buffer, lightweight MHA
- `adapters.py`: Residual adapters (memory, Griffin) attach to the backbone
- `distill.py`: Teacher wrapper and KD step (`distill_step`: KL + CE)
- `checkpoint.py`: Save/load checkpoints and resize token embeddings
- `datasets.py`: Dataset helpers used by distillation/training scripts
- `hf_client.py`: Lightweight HF client helpers
- `layers.py`: SmartDense and building‑block layers
- `norms.py`: Adaptive norm and structured dropout utilities
- `losses.py`: Auxiliary losses (e.g., action prediction)
- `masking.py`: Padding/causal masks and sequence utilities
- `embeddings.py`: Positional and state‑action embeddings
- `composition.py`: Lightweight layer factory and graph composer
- `transformer_encoder.py`: Standalone encoder and attention utilities
- `rnn.py`: Simple RNN builder (`RNNModel`)
- `agent.py`: Optional agent head for action outputs
- `swarm.py`: Simple multi‑agent swarm network builder
- `tensor_utils.py`: Small tensor helpers used across modules
- `weight_transfer.py`: LLaMA weight extraction/initialization and transfer report
- `train_distill.py`: Example training script for distillation

Quickstart
```python
from model import (
    ModelConfig, MoEConfig, MemoryConfig, DistillConfig,
    build_model, TeacherWrapper, distill_step,
    save_checkpoint, load_checkpoint, resize_token_embeddings,
)

cfg = ModelConfig(
    vocab_size=32000,
    dim=2048,
    n_layers=24,
    n_heads=16,
    moe=MoEConfig(
        enabled=True,
        num_experts=8,
        top_k=2,
        capacity_factor=1.2,
        router_temperature=0.7,
        router_dropout=0.05,
        aux_loss_coef=0.5,
        combine_mode="mean",
        expert_activation="silu",
        expert_dropout=0.1,
    ),
    memory=MemoryConfig(
        enabled=True,
        backend="pkm",  # "slots" | "pkm" | "episodic" | "working"
        memory_dim=512,
        key_dim=64,
        num_heads=8,
        num_keys_per_head=512,
        top_k=32,
        pkm_gate_mix=0.8,
        episodic_query="mean",
        slots_update_decay=0.95,
        working_query="last",
        working_top_k=128,
        write_during_eval=False,
    ),
)

student = build_model(cfg)

# Distillation example (teacher must output logits over vocab)
from torch import randint
teacher = TeacherWrapper(teacher_model)
tokens = randint(0, cfg.vocab_size, (2, 128))
loss, metrics = distill_step(
    student, teacher, tokens, targets=tokens, cfg=DistillConfig(temperature=1.5)
)
loss.backward()

save_checkpoint(student, optimizer=None, scheduler=None, path="student.pt")
info = load_checkpoint(student, path="student.pt")
resize_token_embeddings(student, new_vocab_size=33000)
```

Features
- MoE with capacity‑aware routing, temperature/dropout, expert activation/dropout, configurable combine mode
- Memory backends: Product‑Key Memory, Episodic slots, Working buffer
- KD utilities for teacher‑student distillation
- Composition utilities, agent/swarm builders, encoder/RNN modules
- Checkpoint save/load and vocab resize helpers

Intended use
Optimized for programming/code workloads; a solid base for finetuning or distillation.