from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn


RNNType = Literal["rnn", "lstm", "gru"]


class RNNModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_dim: Optional[int] = None,
        rnn_type: RNNType = "lstm",
        bidirectional: bool = False,
        dropout: float = 0.0,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self.rnn_type: RNNType = rnn_type

        rnn_cls: nn.Module
        if rnn_type == "lstm":
            rnn_cls = nn.LSTM
        elif rnn_type == "gru":
            rnn_cls = nn.GRU
        else:
            rnn_cls = nn.RNN

        self.rnn = rnn_cls(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=(dropout if num_layers > 1 else 0.0),
            bidirectional=bidirectional,
            batch_first=batch_first,
        )
        self.proj = None
        out_dim = hidden_dim * (2 if bidirectional else 1)
        if output_dim is not None:
            self.proj = nn.Linear(out_dim, int(output_dim))

    def forward(self, x: torch.Tensor, hx: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        # x: (B, T, D) if batch_first else (T, B, D)
        y, _ = self.rnn(x, hx)
        if self.proj is not None:
            y = self.proj(y)
        return y


