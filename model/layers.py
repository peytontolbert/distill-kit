from typing import Optional, Union, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmartDense(nn.Module):
    """Dense layer with optional dynamic capacity and custom activation.

    Parameters
    - in_features: input dimension
    - out_features: output dimension
    - bias: include bias
    - dynamic_growth: if True, enables future dynamic capacity logic (no-op placeholder)
    - growth_factor: capacity multiplier (reserved for future)
    - activation: 'relu' | 'silu' | 'gelu' | None
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dynamic_growth: bool = False,
        growth_factor: float = 1.5,
        growth_min_steps: int = 100,
        growth_saturation_threshold: float = 0.95,
        growth_grad_norm_threshold: float = 0.0,
        activation: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dynamic_growth = dynamic_growth
        self.growth_factor = growth_factor
        self.growth_min_steps = int(growth_min_steps)
        self.growth_saturation_threshold = float(growth_saturation_threshold)
        self.growth_grad_norm_threshold = float(growth_grad_norm_threshold)
        self._growth_steps = 0

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        self._reset_parameters()

        if activation is None:
            self.act = None
        else:
            name = str(activation).lower()
            if name == "relu":
                self.act = nn.ReLU()
            elif name == "silu":
                self.act = nn.SiLU()
            elif name == "gelu":
                self.act = nn.GELU()
            else:
                self.act = None

    def _reset_parameters(self) -> None:
        # Kaiming initialization by default
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        if self.bias is not None:
            fan_in = self.weight.size(1)
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.act is not None:
            y = self.act(y)
        # Safe growth policy (optional): widen when saturated or gradients vanish
        if self.dynamic_growth and self.training:
            self._growth_steps += 1
            should_consider = self._growth_steps >= self.growth_min_steps
            if should_consider:
                with torch.no_grad():
                    # Saturation proxy: share of activations near max magnitude after activation
                    if self.act is not None:
                        act_out = y
                    else:
                        act_out = y
                    max_mag = act_out.abs().max().clamp_min(1e-12)
                    saturated = (act_out.abs() > self.growth_saturation_threshold * max_mag).float().mean()
                # Grad norm proxy
                grad_norm_small = False
                if self.weight.grad is not None:
                    gn = self.weight.grad.norm().item()
                    grad_norm_small = (self.growth_grad_norm_threshold > 0.0 and gn < self.growth_grad_norm_threshold)
                # Trigger widen if saturated a lot or gradients too small
                if saturated > 0.5 or grad_norm_small:
                    self._safe_widen()
                    # Recompute with widened weights
                    y = F.linear(x, self.weight, self.bias)
                    if self.act is not None:
                        y = self.act(y)
        return y

    @torch.no_grad()
    def _safe_widen(self) -> None:
        new_out = max(self.out_features + int(max(1, self.out_features * (self.growth_factor - 1.0))), self.out_features + 1)
        in_f = self.in_features
        device = self.weight.device
        dtype = self.weight.dtype
        # Allocate new params
        new_w = torch.empty(new_out, in_f, device=device, dtype=dtype)
        nn.init.kaiming_normal_(new_w, mode="fan_out", nonlinearity="relu")
        new_w[: self.out_features] = self.weight.data
        if self.bias is not None:
            new_b = torch.empty(new_out, device=device, dtype=dtype)
            fan_in = new_w.size(1)
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(new_b, -bound, bound)
            new_b[: self.out_features] = self.bias.data
        else:
            new_b = None
        # Replace params
        self.out_features = new_out
        self.weight = nn.Parameter(new_w)
        if new_b is not None:
            self.bias = nn.Parameter(new_b)
        # Keep activation; reset growth timer so growth won't trigger immediately again
        self._growth_steps = 0

    @torch.no_grad()
    def _safe_widen_to(self, new_out_features: int) -> None:
        new_out = int(new_out_features)
        if new_out <= self.out_features:
            return
        in_f = self.in_features
        device = self.weight.device
        dtype = self.weight.dtype
        new_w = torch.empty(new_out, in_f, device=device, dtype=dtype)
        nn.init.kaiming_normal_(new_w, mode="fan_out", nonlinearity="relu")
        new_w[: self.out_features] = self.weight.data
        if self.bias is not None:
            new_b = torch.empty(new_out, device=device, dtype=dtype)
            fan_in = new_w.size(1)
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(new_b, -bound, bound)
            new_b[: self.out_features] = self.bias.data
        else:
            new_b = None
        self.out_features = new_out
        self.weight = nn.Parameter(new_w)
        if new_b is not None:
            self.bias = nn.Parameter(new_b)

    @torch.no_grad()
    def _safe_expand_in_to(self, new_in_features: int) -> None:
        new_in = int(new_in_features)
        if new_in <= self.in_features:
            return
        out_f = self.out_features
        device = self.weight.device
        dtype = self.weight.dtype
        new_w = torch.empty(out_f, new_in, device=device, dtype=dtype)
        # Initialize and copy existing columns
        nn.init.kaiming_normal_(new_w, mode="fan_out", nonlinearity="relu")
        new_w[:, : self.in_features] = self.weight.data
        self.in_features = new_in
        self.weight = nn.Parameter(new_w)


