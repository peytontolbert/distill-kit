from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: Union[int, Tuple[int, ...]],
        eps: float = 1e-5,
        adaptive_elementwise_affine: bool = True,
    ):
        super().__init__()
        if isinstance(normalized_shape, (list, tuple)):
            self.normalized_shape = tuple(normalized_shape)
        else:
            self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.adaptive_elementwise_affine = adaptive_elementwise_affine
        if adaptive_elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
            self.gate = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
            self.register_parameter("gate", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=True)
        x_centered = x - mean
        x_norm = x_centered / torch.sqrt(var + self.eps)
        if self.adaptive_elementwise_affine:
            gate = torch.sigmoid(self.gate)
            scale = self.weight * gate + (1.0 - gate)
            return x_norm * scale + self.bias
        return x_norm


class StructuredDropout(nn.Module):
    def __init__(self, p: float = 0.0, structured_dim: int = 1, inplace: bool = False):
        super().__init__()
        self.p = p
        self.structured_dim = structured_dim
        self.inplace = inplace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if self.structured_dim < 0:
            dim = x.dim() + self.structured_dim
        else:
            dim = self.structured_dim
        shape = list(x.shape)
        shape[dim] = 1
        mask = torch.bernoulli(torch.full(shape, 1 - self.p, device=x.device))
        mask = mask.expand_as(x)
        if self.inplace:
            x.mul_(mask).div_(1 - self.p)
            return x
        return x * mask / (1 - self.p)


class SpectralNorm(nn.Module):
    def __init__(self, module: nn.Module, name: str = "weight", n_power_iterations: int = 1):
        super().__init__()
        self.module = nn.utils.spectral_norm(module, name=name, n_power_iterations=n_power_iterations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


