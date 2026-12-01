"""Hardware-friendly MLP baselines (hls4ml-ready) for comparison against Residual1DCNN.

Two variants on the exact same (B, T=10, C=64) input tensor:
  - 'last':    consumes only the latest tick (C=64) -> 64 -> 128 -> 64 -> 32 -> 3 (19,299 params)
  - 'flatten': consumes full flattened window (T*C=640) -> 640 -> 128 -> 64 -> 3 (90,627 params),
               matching the MLP architecture ablation in Section IV-B5 of S. Liu (2026).

All layers are strictly Linear + BatchNorm1d + ReLU (BN folds into Linear, ReLU costs 0 DSP,
no Softmax on-chip), directly compatible with hls4ml / QKeras and ONNX export.
"""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn


class CompactMLP(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        window_size: int = 10,
        input_mode: str = "flatten",  # "last" or "flatten"
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_mode not in ("last", "flatten"):
            raise ValueError(f"Unknown input_mode='{input_mode}'")
        self.in_channels = in_channels
        self.window_size = window_size
        self.input_mode = input_mode
        self.hidden_dims = tuple(hidden_dims)
        self.in_features = in_channels if input_mode == "last" else in_channels * window_size

        layers: list[nn.Module] = []
        prev = self.in_features
        for h in self.hidden_dims:
            layers.append(nn.Linear(prev, h, bias=True))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=False))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        if self.input_mode == "last":
            z = x[:, -1, :]
        else:
            z = x.reshape(x.size(0), -1)
        return self.net(z)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_macs(self) -> int:
        return sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))
