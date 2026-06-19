import argparse
import os
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim

from . import (
    ModelConfig,
    MoEConfig,
    MemoryConfig,
    DistillConfig,
    build_model,
    TeacherWrapper,
    distill_loss_from_logits,
)
from .hf_client import HFClient
from .weight_transfer import prepare_student_from_hf_llama, summarize_transfer_report
from .datasets import build_jsonl_io_loader


def set_perf_knobs(tf32: bool, sdpa_flash: Optional[bool]) -> None:
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
            torch.backends.cudnn.allow_tf32 = bool(tf32)
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high" if tf32 else "medium")
            # SDPA kernel knobs affect only scaled_dot_product_attention users
            if sdpa_flash is not None and hasattr(torch.backends.cuda, "sdp_kernel"):
                torch.backends.cuda.sdp_kernel(enable_flash=sdpa_flash, enable_math=not sdpa_flash, enable_mem_efficient=sdpa_flash)
    except Exception:
        pass


def make_synthetic_batch(batch_size: int, seq_len: int, vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    # Simple LM target: next-token prediction with pad id 0 at last position
    targets = torch.roll(tokens, shifts=-1, dims=1)
    targets[:, -1] = 0
    return tokens, targets


def sum_moe_aux_loss(model: nn.Module) -> Optional[torch.Tensor]:
    aux: Optional[torch.Tensor] = None
    for m in model.modules():
        if hasattr(m, "last_aux_loss") and getattr(m, "last_aux_loss") is not None:
            val = getattr(m, "last_aux_loss")
            aux = val if aux is None else aux + val
    return aux


def forward_with_checkpoint(model: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    # Reimplement DecoderModel forward with per-layer checkpointing
    # Assumes model has attributes: tok_embeddings, layers, norm, output, freqs_cis, cfg
    seqlen = tokens.shape[1]
    h = model.tok_embeddings(tokens)
    freqs_cis = model.freqs_cis[:seqlen]
    mask = None
    if seqlen > 1:
        mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
        mask = torch.triu(mask, diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)

    def _apply(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return layer(x, freqs_cis, mask)

    for layer in model.layers:
        # Gracefully handle environments without torch.utils.checkpoint
        try:
            import torch.utils.checkpoint as _ckpt  # type: ignore
            try:
                h = _ckpt.checkpoint(lambda inp: _apply(layer, inp), h, use_reentrant=False)  # type: ignore[arg-type]
            except TypeError:
                # Older PyTorch may not support use_reentrant arg
                h = _ckpt.checkpoint(lambda inp: _apply(layer, inp), h)  # type: ignore[misc]
        except Exception:
            h = _apply(layer, h)
    h = model.norm(h)
    return model.output(h)


class HFTeacher(nn.Module):
    def __init__(self, client: HFClient) -> None:
        super().__init__()
        self.client = client
        self.model = client.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        device = self.model.device
        out = self.model(input_ids=tokens.to(device))
        logits = out.logits.to(tokens.device)
        return logits


def train(
    steps: int = 100,
    batch_size: int = 4,
    seq_len: int = 512,
    lr: float = 2e-4,
    weight_decay: float = 0.0,
    grad_accum: int = 1,
    amp: str = "bf16",
    tf32: bool = True,
    sdpa_flash: Optional[bool] = None,
    grad_checkpoint: bool = False,
    use_kd: bool = True,
    kd_temperature: float = 1.5,
    moe_aux_in_loss: bool = True,
    use_hf_teacher: bool = True,
    teacher_model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
    # dataset harness
    data_jsonl: Optional[str] = None,
    data_input_key: str = "input",
    data_target_key: str = "target",
    data_num_workers: int = 0,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_perf_knobs(tf32=tf32, sdpa_flash=sdpa_flash)

    # Optionally align student vocab to HF teacher tokenizer size
    teacher_client: Optional[HFClient] = None
    teacher_wrapper: Optional[TeacherWrapper] = None
    if use_kd and use_hf_teacher:
        teacher_client = HFClient.get_cached(teacher_model_id)
        teacher_vocab = int(getattr(teacher_client.tokenizer, "vocab_size", 32000))
    else:
        teacher_vocab = 32000

    cfg = ModelConfig(
        vocab_size=32000,
        dim=1024,
        n_layers=12,
        n_heads=8,
        max_seq_len=max(2048, seq_len),
        moe=MoEConfig(enabled=True, num_experts=8, top_k=2, capacity_factor=1.2),
        memory=MemoryConfig(enabled=False),
    )
    if use_kd and use_hf_teacher and teacher_client is not None:
        cfg.vocab_size = teacher_vocab
    student = build_model(cfg).to(device)

    if use_kd:
        if use_hf_teacher and teacher_client is not None:
            teacher_wrapper = TeacherWrapper(HFTeacher(teacher_client))
            # Attempt weight transfer before training if architecture compatible
            try:
                report = prepare_student_from_hf_llama(student, cfg, teacher_client)
                print("[transfer]", summarize_transfer_report(report))
            except AssertionError as ae:
                print(f"[transfer] skipped: {ae}")
            except Exception as e:
                print(f"[transfer] failed: {e}")
        else:
            # Fallback: clone student as teacher
            teacher = build_model(cfg).to(device).eval()
            teacher.load_state_dict(student.state_dict())
            teacher_wrapper = TeacherWrapper(teacher)

    optim_groups: List[dict] = [
        {"params": [p for n, p in student.named_parameters() if p.requires_grad], "weight_decay": weight_decay}
    ]
    optimizer = optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95))

    # AMP setup
    use_amp = amp in ("fp16", "bf16") and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=(amp == "fp16"))
    amp_dtype = torch.float16 if amp == "fp16" else (torch.bfloat16 if amp == "bf16" else None)

    kd_cfg = DistillConfig(temperature=kd_temperature, alpha_kl=1.0, alpha_ce=0.0)

    # Optional dataset loader
    loader = None
    if data_jsonl is not None and str(data_jsonl).strip():
        try:
            tok = teacher_client.tokenizer if (use_kd and use_hf_teacher and teacher_client is not None) else HFClient.get_cached(teacher_model_id).tokenizer
        except Exception:
            tok = HFClient.get_cached(teacher_model_id).tokenizer
        loader = build_jsonl_io_loader(
            path=str(data_jsonl),
            tokenizer=tok,
            seq_len=seq_len,
            batch_size=batch_size,
            shuffle=True,
            num_workers=int(data_num_workers),
            input_key=data_input_key,
            target_key=data_target_key,
            add_eos=True,
        )
        it = iter(loader)

    student.train()
    running_loss = 0.0
    for step in range(1, steps + 1):
        if loader is not None:
            try:
                tokens, targets = next(it)
            except StopIteration:
                it = iter(loader)
                tokens, targets = next(it)
            tokens = tokens.to(device)
            targets = targets.to(device)
        else:
            tokens, targets = make_synthetic_batch(batch_size, seq_len, cfg.vocab_size, device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype) if (use_amp and amp_dtype is not None) else torch.enable_grad():
            if grad_checkpoint:
                logits = forward_with_checkpoint(student, tokens)
            else:
                logits = student(tokens)

            # Supervised CE next-token loss
            ce = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                targets[:, :-1].reshape(-1),
                ignore_index=0,
            )

            if use_kd and teacher_wrapper is not None:
                with torch.no_grad():
                    teacher_logits = teacher_wrapper(tokens)
                kd_loss, _ = distill_loss_from_logits(
                    logits[:, :-1, :],
                    teacher_logits[:, :-1, :].to(logits.device),
                    targets[:, :-1],
                    kd_cfg,
                )
                total = 0.5 * ce + 0.5 * kd_loss
            else:
                total = ce

            if moe_aux_in_loss:
                aux = sum_moe_aux_loss(student)
                if aux is not None:
                    total = total + aux

            total = total / max(1, grad_accum)

        if scaler.is_enabled():
            scaler.scale(total).backward()
        else:
            total.backward()

        if step % grad_accum == 0:
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        running_loss += total.item()
        if step % max(1, (steps // 10)) == 0:
            avg = running_loss / max(1, (steps // 10))
            print(f"step {step}/{steps}  loss={avg:.4f}  amp={amp}  gc={grad_checkpoint}")
            running_loss = 0.0


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal training/distillation for CompleteModel")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--amp", type=str, default="bf16", choices=["none", "fp16", "bf16"]) 
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--no-tf32", dest="tf32", action="store_false")
    p.set_defaults(tf32=True)
    p.add_argument("--sdpa-flash", type=str, default="auto", choices=["auto", "on", "off"]) 
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-kd", action="store_true")
    p.add_argument("--kd-temperature", type=float, default=1.5)
    p.add_argument("--no-moe-aux", action="store_true")
    p.add_argument("--teacher-model-id", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--no-hf-teacher", action="store_true")
    args = p.parse_args()

    sdpa_flag = None
    if args.sdpa_flash == "on":
        sdpa_flag = True
    elif args.sdpa_flash == "off":
        sdpa_flag = False

    train(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_accum=args.grad_accum,
        amp=("none" if args.amp == "none" else args.amp),
        tf32=bool(args.tf32),
        sdpa_flash=sdpa_flag,
        grad_checkpoint=bool(args.grad_checkpoint),
        use_kd=not args.no_kd,
        kd_temperature=args.kd_temperature,
        moe_aux_in_loss=not args.no_moe_aux,
        use_hf_teacher=not args.no_hf_teacher,
        teacher_model_id=args.teacher_model_id,
    )


if __name__ == "__main__":
    main()


