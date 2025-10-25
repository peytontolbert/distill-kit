import torch

from model import ModelConfig, build_model, save_checkpoint, load_checkpoint, TeacherWrapper, DistillConfig, distill_step


def test_checkpoint_roundtrip(tmp_path):
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    m = build_model(cfg)
    p = tmp_path / "m.pt"
    save_checkpoint(m, optimizer=None, scheduler=None, path=str(p))
    info = load_checkpoint(m, path=str(p))
    assert isinstance(info, dict)


def test_distill_step_shapes():
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    student = build_model(cfg)
    teacher = build_model(cfg).eval()
    tw = TeacherWrapper(teacher)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    loss, metrics = distill_step(student, tw, tokens, targets=tokens, cfg=DistillConfig(temperature=1.5))
    assert loss.requires_grad
    assert "loss" in metrics


