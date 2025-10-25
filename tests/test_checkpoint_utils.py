import torch

from model import ModelConfig, build_model, resize_token_embeddings


def test_resize_token_embeddings():
    cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4)
    m = build_model(cfg)
    old = m.tok_embeddings.num_embeddings
    resize_token_embeddings(m, new_vocab_size=old + 5)
    assert m.tok_embeddings.num_embeddings == old + 5
    assert m.output.out_features == old + 5


