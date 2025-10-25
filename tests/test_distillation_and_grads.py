import torch

from model import ModelConfig, build_model, TeacherWrapper, DistillConfig, distill_step


def test_distillation_losses_magnitude_and_gradients():
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    student = build_model(cfg)
    teacher = build_model(cfg).eval()
    tw = TeacherWrapper(teacher)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))

    ce_only = DistillConfig(temperature=1.0, alpha_kl=0.0, alpha_ce=1.0)
    kd_only = DistillConfig(temperature=2.0, alpha_kl=1.0, alpha_ce=0.0)
    mixed = DistillConfig(temperature=1.5, alpha_kl=0.5, alpha_ce=0.5)

    l_ce, _ = distill_step(student, tw, tokens, tokens, ce_only)
    l_kd, _ = distill_step(student, tw, tokens, tokens, kd_only)
    l_mix, _ = distill_step(student, tw, tokens, tokens, mixed)

    assert l_ce.requires_grad and l_kd.requires_grad and l_mix.requires_grad

    # Backprop and ensure nonzero grads on student
    student.zero_grad(set_to_none=True)
    l_mix.backward()
    grad_norm = 0.0
    for p in student.parameters():
        if p.grad is not None:
            grad_norm += p.grad.data.norm().item()
    assert grad_norm > 0.0


