import torch

from model import LayerConfig, build_from_composition


def test_named_sequential_composition_builds_ordered_modules():
    block = build_from_composition([
        LayerConfig("dense", {"in_features": 3, "out_features": 5}, name="proj")
    ])

    out = block(torch.randn(2, 3))

    assert list(block._modules) == ["proj"]
    assert out.shape == (2, 5)
