from dataclasses import dataclass
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .layers import SmartDense
from .embeddings import PositionalEncoding, StateActionEmbedding
from .transformer_encoder import TransformerEncoder, TransformerEncoderLayer


@dataclass
class LayerConfig:
    layer_type: str
    params: Dict[str, Any]
    name: Optional[str] = None


class LayerFactory:
    """Create layers/blocks from simple configs.

    Notes
    - "dense" maps to model.layers.SmartDense (canonical for LM stack)
    - "conv2d" maps to torch.nn.Conv2d
    - "attention" maps to torch.nn.MultiheadAttention with batch_first=True
    """

    def __init__(self) -> None:
        self.layer_registry: Dict[str, type] = {
            "dense": SmartDense,
            "conv2d": nn.Conv2d,
            "attention": nn.MultiheadAttention,
            "positional_encoding": PositionalEncoding,
            "state_action_embedding": StateActionEmbedding,
            "transformer_encoder": TransformerEncoder,
            "transformer_encoder_layer": TransformerEncoderLayer,
        }

    def register_layer(self, name: str, layer_class: type) -> None:
        self.layer_registry[name] = layer_class

    def create_layer(self, config: LayerConfig) -> nn.Module:
        if config.layer_type not in self.layer_registry:
            raise ValueError(f"Unknown layer type: {config.layer_type}")
        layer_cls = self.layer_registry[config.layer_type]
        # Handle torch.nn.MultiheadAttention defaults to batch_first=True for composition
        if layer_cls is nn.MultiheadAttention and "batch_first" not in config.params:
            params = dict(config.params)
            params["batch_first"] = True
            return layer_cls(**params)
        return layer_cls(**config.params)

    def create_sequential(self, configs: List[LayerConfig]) -> nn.Sequential:
        has_named = any(cfg.name for cfg in configs)
        if has_named:
            layers_dict: "OrderedDict[str, nn.Module]" = OrderedDict()
            for cfg in configs:
                layer = self.create_layer(cfg)
                name = cfg.name if cfg.name else f"layer_{len(layers_dict)}"
                layers_dict[name] = layer
            return nn.Sequential(layers_dict)
        layers = [self.create_layer(cfg) for cfg in configs]
        return nn.Sequential(*layers)


class BlockComposer:
    """Compose heterogeneous blocks with optional custom tensor connections."""

    def __init__(self, factory: LayerFactory) -> None:
        self.factory = factory

    def compose_block(
        self,
        configs: List[LayerConfig],
        connections: Optional[List[Tuple[int, int]]] = None,
    ) -> nn.Module:
        if not connections:
            return self.factory.create_sequential(configs)

        class CustomBlock(nn.Module):
            def __init__(self, layers: List[nn.Module], connections: List[Tuple[int, int]]):
                super().__init__()
                self.layers = nn.ModuleList(layers)
                self.connections = connections

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                outputs: List[Optional[torch.Tensor]] = [None] * (len(self.layers) + 1)
                outputs[0] = x
                device = x.device
                for i, layer in enumerate(self.layers, 1):
                    inputs = [outputs[j] for j, k in self.connections if k == i]
                    if len(inputs) == 1 and inputs[0] is not None:
                        outputs[i] = layer(inputs[0])
                    else:
                        real_inputs = [inp.to(device) for inp in inputs if inp is not None]
                        if len(real_inputs) == 0:
                            raise RuntimeError(f"No inputs provided for layer index {i}")
                        outputs[i] = layer(torch.cat(real_inputs, dim=1))
                out = outputs[-1]
                if out is None:
                    raise RuntimeError("Invalid composition produced None output")
                return out

        layers = [self.factory.create_layer(cfg) for cfg in configs]
        return CustomBlock(layers, connections)


class ArchitectureGenerator:
    """Generate simple architectures from constraints for images or sequences."""

    def __init__(self, factory: LayerFactory) -> None:
        self.factory = factory

    def generate_architecture(
        self,
        input_shape: Tuple[int, ...],
        target_shape: Tuple[int, ...],
        constraints: Dict[str, Any],
    ) -> nn.Module:
        layers: List[nn.Module] = []

        # Image input [B, C, H, W]
        if len(input_shape) == 4:
            c = input_shape[1]
            convs = [
                dict(in_channels=c, out_channels=64, kernel_size=7, stride=2, padding=3),
                dict(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
                dict(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            ]
            for i, p in enumerate(convs):
                layers.append(self.factory.create_layer(LayerConfig("conv2d", p, name=f"conv{i+1}")))
            layers.append(nn.Flatten(1))
            h = max(1, input_shape[2] // 8)
            w = max(1, input_shape[3] // 8)
            flattened = 256 * h * w
            layers.append(self.factory.create_layer(LayerConfig("dense", {"in_features": flattened, "out_features": target_shape[1]})))

        # Sequence input [B, L, D]
        elif len(input_shape) == 3:
            layers.append(self.factory.create_layer(LayerConfig("dense", {"in_features": input_shape[2], "out_features": target_shape[1]})))

            class GlobalPool(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x.mean(dim=1)

            layers.append(GlobalPool())

        else:
            raise ValueError(f"Unsupported input shape: {input_shape}")

        return nn.Sequential(*layers)


