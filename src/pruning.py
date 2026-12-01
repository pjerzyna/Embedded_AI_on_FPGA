"""Hardware-aware Coupled Structured Channel Pruning for Residual1DCNN.

Prunes entire convolutional & linear channels (keeping widths divisible by 8/16
for Vitis HLS dimension-aware folding) using exact BN-fused L1 filter norms:
  - Coupled residual group (`conv1` out, `res_conv_b` out, `res_conv_a` in, `conv3` in)
    shares one consistent index mask `idx_res` so residual addition remains exact.
  - `res_conv_a` output / `res_conv_b` input uses independent mask `idx_res_a`.
  - `conv3` output / `fc1` input uses mask `idx_c2`.
  - `fc1` output / `fc2` input uses mask `idx_fc`.
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn

from .models import Residual1DCNN


def count_cnn1d_macs(
    in_channels: int,
    c1: int,
    c2: int,
    fc_hidden: int,
    num_classes: int = 3,
    window_size: int = 10,
    kernel_size: int = 3,
) -> int:
    """Exact single-sample (batch=1) multiply-accumulate (MAC) count for Residual1DCNN."""
    tk = window_size * kernel_size
    mac_conv1 = tk * in_channels * c1
    mac_res_a = tk * c1 * c1
    mac_res_b = tk * c1 * c1
    mac_conv3 = tk * c1 * c2
    mac_fc1 = c2 * fc_hidden
    mac_fc2 = fc_hidden * num_classes
    return int(mac_conv1 + mac_res_a + mac_res_b + mac_conv3 + mac_fc1 + mac_fc2)


@torch.no_grad()
def _fused_conv_l1_importance(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> torch.Tensor:
    """Compute exact per-output-channel L1 norm of the BN-folded convolution weights."""
    scale = bn.weight.abs() / torch.sqrt(bn.running_var + bn.eps)
    w_l1 = conv.weight.abs().sum(dim=(1, 2))
    return scale * w_l1


def _topk_sorted_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Select top-k channel indices by score, sorted ascending for clean tensor slicing."""
    if k >= scores.numel():
        return torch.arange(scores.numel(), dtype=torch.long, device=scores.device)
    _, top_idx = torch.topk(scores, k=k, largest=True, sorted=False)
    return torch.sort(top_idx).values


@torch.no_grad()
def _copy_conv_bn(
    src_seq: nn.Sequential,
    dst_seq: nn.Sequential,
    in_idx: torch.Tensor | None,
    out_idx: torch.Tensor,
) -> None:
    src_conv: nn.Conv1d = src_seq[0]
    src_bn: nn.BatchNorm1d = src_seq[1]
    dst_conv: nn.Conv1d = dst_seq[0]
    dst_bn: nn.BatchNorm1d = dst_seq[1]

    w = src_conv.weight.index_select(0, out_idx)
    if in_idx is not None:
        w = w.index_select(1, in_idx)
    dst_conv.weight.copy_(w)
    if src_conv.bias is not None and dst_conv.bias is not None:
        dst_conv.bias.copy_(src_conv.bias.index_select(0, out_idx))

    dst_bn.weight.copy_(src_bn.weight.index_select(0, out_idx))
    dst_bn.bias.copy_(src_bn.bias.index_select(0, out_idx))
    dst_bn.running_mean.copy_(src_bn.running_mean.index_select(0, out_idx))
    dst_bn.running_var.copy_(src_bn.running_var.index_select(0, out_idx))
    dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


@torch.no_grad()
def prune_residual_1dcnn(
    model: Residual1DCNN,
    new_c1: int,
    new_c2: int,
    new_fc_hidden: int,
) -> Tuple[Residual1DCNN, Dict[str, object]]:
    """Physically prune Residual1DCNN channels to (new_c1, new_c2, new_fc_hidden).

    Returns:
      (pruned_model, info_dict)
    """
    if new_c1 > model.c1 or new_c2 > model.c2 or new_fc_hidden > model.fc_hidden:
        raise ValueError(
            f"Target widths ({new_c1}, {new_c2}, {new_fc_hidden}) exceed source "
            f"({model.c1}, {model.c2}, {model.fc_hidden})."
        )

    device = next(model.parameters()).device

    # 1. Coupled residual group importance: conv1 + res_conv_b outputs must share channel indices
    imp_conv1 = _fused_conv_l1_importance(model.conv1[0], model.conv1[1])
    imp_res_b = _fused_conv_l1_importance(model.res_conv_b[0], model.res_conv_b[1])
    imp_res_coupled = imp_conv1 + imp_res_b
    idx_res = _topk_sorted_indices(imp_res_coupled, new_c1)

    # 2. Internal residual conv_a output channels (independent of shortcut)
    imp_res_a = _fused_conv_l1_importance(model.res_conv_a[0], model.res_conv_a[1])
    idx_res_a = _topk_sorted_indices(imp_res_a, new_c1)

    # 3. Conv3 output channels (also input to GAP -> FC1)
    imp_conv3 = _fused_conv_l1_importance(model.conv3[0], model.conv3[1])
    idx_c2 = _topk_sorted_indices(imp_conv3, new_c2)

    # 4. FC1 hidden neurons (product of incoming FC1 and outgoing FC2 L1 norms)
    fc1_lin: nn.Linear = model.fc1[0]
    fc2_lin: nn.Linear = model.fc2
    imp_fc1 = fc1_lin.weight.abs().sum(dim=1) * fc2_lin.weight.abs().sum(dim=0)
    idx_fc = _topk_sorted_indices(imp_fc1, new_fc_hidden)

    # Build physically smaller model with identical hardware-friendly structure
    pruned = Residual1DCNN(
        in_channels=model.in_channels,
        c1=new_c1,
        c2=new_c2,
        fc_hidden=new_fc_hidden,
        num_classes=fc2_lin.out_features,
        kernel_size=model.conv1[0].kernel_size[0],
        dropout=model.dropout.p,
    ).to(device)

    _copy_conv_bn(model.conv1, pruned.conv1, in_idx=None, out_idx=idx_res)
    _copy_conv_bn(model.res_conv_a, pruned.res_conv_a, in_idx=idx_res, out_idx=idx_res_a)
    _copy_conv_bn(model.res_conv_b, pruned.res_conv_b, in_idx=idx_res_a, out_idx=idx_res)
    _copy_conv_bn(model.conv3, pruned.conv3, in_idx=idx_res, out_idx=idx_c2)

    # Copy FC1 & FC2 slices
    pruned.fc1[0].weight.copy_(fc1_lin.weight.index_select(0, idx_fc).index_select(1, idx_c2))
    pruned.fc1[0].bias.copy_(fc1_lin.bias.index_select(0, idx_fc))
    pruned.fc2.weight.copy_(fc2_lin.weight.index_select(1, idx_fc))
    pruned.fc2.bias.copy_(fc2_lin.bias)

    orig_params = model.count_parameters()
    new_params = pruned.count_parameters()
    orig_macs = count_cnn1d_macs(model.in_channels, model.c1, model.c2, model.fc_hidden)
    new_macs = count_cnn1d_macs(model.in_channels, new_c1, new_c2, new_fc_hidden)

    info = {
        "c1": new_c1,
        "c2": new_c2,
        "fc_hidden": new_fc_hidden,
        "params": new_params,
        "param_reduction_pct": round(100.0 * (1.0 - new_params / orig_params), 2),
        "int8_weights_kb": round(new_params / 1024.0, 2),
        "macs": new_macs,
        "mac_reduction_pct": round(100.0 * (1.0 - new_macs / orig_macs), 2),
    }
    return pruned, info
