"""Lightweight hardware-friendly Residual 1D-CNN (S. Liu, IEEE Access 2026).

Architecture (Fig. 3 of LOB-FPGA):
  Input (B, T=10, C_in) -> transpose -> (B, C_in, 10)
  conv1:      Conv1d(C_in -> c1, K=3, p=1) + BN + ReLU
  res_conv_a: Conv1d(c1 -> c1, K=3, p=1) + BN + ReLU
  res_conv_b: Conv1d(c1 -> c1, K=3, p=1) + BN  (signed output, no ReLU before add)
  res_add:    ReLU(res_conv_b + conv1_out)     via FloatFunctional (QAT-ready)
  conv3:      Conv1d(c1 -> c2, K=3, p=1) + BN + ReLU
  gap:        AdaptiveAvgPool1d(1)             -> (B, c2)
  fc1:        Linear(c2 -> fc_hidden) + ReLU + Dropout(p)
  fc2:        Linear(fc_hidden -> 3)           (raw logits, no softmax)

For C_in=144, c1=64, c2=128, fc_hidden=64: exact parameter count = 86,211.
Parameterized channel widths (c1, c2, fc_hidden) also support structured pruning
directly in later stages.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.nn.quantized import FloatFunctional


class Residual1DCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 96,
        c1: int = 64,
        c2: int = 128,
        fc_hidden: int = 64,
        num_classes: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2
        self.fc_hidden = fc_hidden

        # Conv1 block: Conv-BN-ReLU (fusable for INT8 PTQ/QAT)
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=kernel_size, padding=padding, bias=True),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=False),
        )

        # Residual block: res_conv_a (Conv-BN-ReLU) + res_conv_b (Conv-BN, no ReLU)
        self.res_conv_a = nn.Sequential(
            nn.Conv1d(c1, c1, kernel_size=kernel_size, padding=padding, bias=True),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=False),
        )
        self.res_conv_b = nn.Sequential(
            nn.Conv1d(c1, c1, kernel_size=kernel_size, padding=padding, bias=True),
            nn.BatchNorm1d(c1),
        )
        self.res_add = FloatFunctional()

        # Conv3 block: Conv-BN-ReLU
        self.conv3 = nn.Sequential(
            nn.Conv1d(c1, c2, kernel_size=kernel_size, padding=padding, bias=True),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=False),
        )

        # Temporal compression (parameter-free GAP over T=10)
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Two-layer classifier (logits only)
        self.fc1 = nn.Sequential(
            nn.Linear(c2, fc_hidden, bias=True),
            nn.ReLU(inplace=False),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(fc_hidden, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C_in) -> (B, C_in, T)
        x = x.transpose(1, 2).contiguous()

        h1 = self.conv1(x)
        r = self.res_conv_a(h1)
        r = self.res_conv_b(r)
        h2 = self.res_add.add_relu(r, h1)

        h3 = self.conv3(h2)
        pooled = self.gap(h3).squeeze(-1)  # (B, c2)

        z = self.fc1(pooled)
        z = self.dropout(z)
        logits = self.fc2(z)
        return logits

    def fuse_for_quantization(self) -> None:
        """Fuse Conv-BN-ReLU / Conv-BN / Linear-ReLU modules in-place before PTQ/QAT."""
        torch.ao.quantization.fuse_modules(self.conv1, ["0", "1", "2"], inplace=True)
        torch.ao.quantization.fuse_modules(self.res_conv_a, ["0", "1", "2"], inplace=True)
        torch.ao.quantization.fuse_modules(self.res_conv_b, ["0", "1"], inplace=True)
        torch.ao.quantization.fuse_modules(self.conv3, ["0", "1", "2"], inplace=True)
        torch.ao.quantization.fuse_modules(self.fc1, ["0", "1"], inplace=True)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Eq. 8 of LOB-FPGA): L(p_t) = -(1 - p_t)^gamma * log(p_t)."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()
