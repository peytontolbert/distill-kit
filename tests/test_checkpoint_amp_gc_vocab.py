import os
import tempfile
import torch

from model import ModelConfig, build_model, save_checkpoint, load_checkpoint, resize_token_embeddings
from model.train_distill import forward_with_checkpoint


def test_checkpoint_save_load_param_equality():
    cfg = ModelConfig(vocab_size=32, dim=32, n_layers=1, n_heads=4)
    m = build_model(cfg)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "model.pt")
        save_checkpoint(m, optimizer=None, scheduler=None, path=path)
        m2 = build_model(cfg)
        info = load_checkpoint(m2, path)
        assert len(info["missing_keys"]) == 0
        for (n1, p1), (n2, p2) in zip(m.state_dict().items(), m2.state_dict().items()):
            assert n1 == n2
            assert torch.allclose(p1, p2)


def test_vocab_resize_preserves_logits_overlap():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=48, dim=32, n_layers=1, n_heads=4)
    m = build_model(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 6))
    with torch.no_grad():
        logits_before = m(x)
    # Resize up and then down
    resize_token_embeddings(m, cfg.vocab_size + 8)
    resize_token_embeddings(m, cfg.vocab_size)
    with torch.no_grad():
        logits_after = m(x)
    # Overlapping indices logits should match exactly
    assert torch.allclose(logits_before, logits_after)


def test_grad_checkpoint_outputs_close():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    m = build_model(cfg).to(device).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        y_full = m(tokens)
        y_ckpt = forward_with_checkpoint(m, tokens)
    assert torch.allclose(y_full, y_ckpt, atol=1e-5, rtol=1e-5)


def test_amp_shapes_and_finite_losses():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_modes = ["none"]
    if device.type == "cuda":
        amp_modes += ["fp16", "bf16"]
    for amp in amp_modes:
        cfg = ModelConfig(vocab_size=64, dim=64, n_layers=1, n_heads=4)
        m = build_model(cfg).to(device)
        tokens = torch.randint(0, cfg.vocab_size, (2, 8), device=device)
        targets = torch.roll(tokens, shifts=-1, dims=1)
        targets[:, -1] = 0
        if amp == "none":
            logits = m(tokens)
        else:
            dtype = torch.float16 if amp == "fp16" else torch.bfloat16
            with torch.autocast(device_type="cuda", dtype=dtype):
                logits = m(tokens)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0)
        assert logits.shape == (2, 8, cfg.vocab_size)
        assert torch.isfinite(loss).item()


