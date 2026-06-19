import torch

from model import ModelConfig, build_model, TeacherWrapper, DistillConfig, distill_loss_from_logits, distill_step


def test_distill_balances_losses():
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    student = build_model(cfg)
    teacher = build_model(cfg).eval()
    tw = TeacherWrapper(teacher)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    loss_ce_only_cfg = DistillConfig(temperature=1.0, alpha_kl=0.0, alpha_ce=1.0)
    loss_kd_only_cfg = DistillConfig(temperature=2.0, alpha_kl=1.0, alpha_ce=0.0)
    loss_mix_cfg = DistillConfig(temperature=1.5, alpha_kl=0.5, alpha_ce=0.5)

    l_ce, _ = distill_step(student, tw, tokens, tokens, loss_ce_only_cfg)
    l_kd, _ = distill_step(student, tw, tokens, tokens, loss_kd_only_cfg)
    l_mix, _ = distill_step(student, tw, tokens, tokens, loss_mix_cfg)

    assert l_ce.requires_grad and l_kd.requires_grad and l_mix.requires_grad
    # Magnitudes should differ across configurations typically
    assert (l_ce - l_kd).abs().item() > 0 or (l_ce - l_mix).abs().item() > 0


def test_distill_loss_from_logits_uses_precomputed_logits():
    torch.manual_seed(0)
    student_logits = torch.randn(2, 4, 16, requires_grad=True)
    teacher_logits = torch.randn(2, 4, 16)
    targets = torch.randint(0, 16, (2, 4))

    loss, metrics = distill_loss_from_logits(
        student_logits,
        teacher_logits,
        targets,
        DistillConfig(temperature=2.0, alpha_kl=1.0, alpha_ce=0.0),
    )
    loss.backward()

    assert student_logits.grad is not None
    assert set(metrics) == {"loss", "kl", "ce"}


