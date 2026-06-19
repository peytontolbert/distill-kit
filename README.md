distill-kit

A programming-focused PyTorch toolkit for building and distilling decoder models. Includes Mixture-of-Experts (MoE), pluggable memory backends, composition utilities, and checkpoint compatibility.

Import path: `model`

## Install

```bash
pip install -e ".[dev]"
```

For Hugging Face teacher models:

```bash
pip install -e ".[dev,hf]"
```

## What is `model/`?

- `__init__.py`: public exports for configs, builders, distillation, checkpointing, and utilities
- `architecture.py`: decoder-only Transformer core with RoPE, RMSNorm, and generation
- `configs.py`: dataclasses for model, MoE, memory, adapters, and distillation knobs
- `factory.py`: high-level builders for decoder, agent head, composition, swarm, and RNN modules
- `moe.py`: router, expert FFN, and capacity-aware top-k routing with aux loss
- `memory.py`: Product-Key Memory, episodic slots, working buffer, and lightweight MHA
- `adapters.py`: residual memory and Griffin adapters for the decoder backbone
- `distill.py`: teacher wrapper and KD helpers
- `checkpoint.py`: save/load checkpoints and resize token embeddings
- `datasets.py`: dataset helpers used by distillation/training scripts
- `hf_client.py`: lightweight Hugging Face client helpers
- `layers.py`: SmartDense and building-block layers
- `norms.py`: adaptive norm and structured dropout utilities
- `losses.py`: auxiliary losses
- `masking.py`: padding/causal masks and sequence utilities
- `embeddings.py`: positional and state-action embeddings
- `composition.py`: lightweight layer factory and graph composer
- `transformer_encoder.py`: standalone encoder and attention utilities
- `rnn.py`: simple RNN builder
- `agent.py`: optional agent head for action outputs
- `swarm.py`: simple multi-agent swarm network builder
- `tensor_utils.py`: small tensor helpers used across modules
- `weight_transfer.py`: LLaMA weight extraction/initialization and transfer report
- `train_distill.py`: example training script for distillation

## Quickstart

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

# Distillation example. The teacher must output logits over the same vocab.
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

## Features

- MoE with capacity-aware routing, temperature/dropout, expert activation/dropout, configurable combine mode
- Memory backends: Product-Key Memory, episodic slots, working buffer
- KD utilities for teacher-student distillation
- Composition utilities, agent/swarm builders, encoder/RNN modules
- Checkpoint save/load and vocab resize helpers

## Intended Use

Optimized for programming/code workloads; a solid base for finetuning or distillation.
