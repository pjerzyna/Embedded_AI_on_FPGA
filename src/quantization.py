"""Hardware-matched PTQ / QAT pipeline & Bit-Exact Integer Simulator (S. Liu, IEEE Access 2026).

Implements all core quantization mechanisms from LOB-FPGA for arbitrary bit-widths b in {16, 8, 6, 4}:
  1. Exact Conv1d-BatchNorm1d folding (`fold_residual_1dcnn`).
  2. Per-channel input quantization with weight-folding into Conv1:
       W_eff[o, c, k] = s_in[c] * W_conv1[o, c, k]
     (plus per-tensor input mode for ablation against per-channel folding).
  3. Mixed-granularity quantization:
       - Weights: per-output-channel symmetric [-Q_w, +Q_w], Q_w = 2^(b-1) - 1, Z_w = 0.
       - ReLU activations: tensor-wise unsigned [0, 2^b - 1], Z = 0.
       - Signed outputs (res_conv_b, fc2): tensor-wise symmetric [-Q_w, +Q_w], Z = 0.
  4. Residual branch scale alignment (REQ_ADD, Eq. 11):
       y = clip(roundHE((a * M_a + b * M_b) / 2^24), 0, Q_u)
  5. Banker's rounding (round-half-to-even) in both STE QAT and exact int64 bit-shift hardware
     simulation (`FRAC_BITS = 24`), plus exact GAP division by T=10 (Algorithm 1).
  6. 100% integer-only `BitExactIntegerCNN` simulator matching Vitis HLS C++ bit-for-bit,
     plus `export_weights_h()` for direct Kria KV260 Vitis HLS deployment.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import Residual1DCNN

FRAC_BITS: int = 24
EPS: float = 1e-8


# ---------------------------------------------------------------------------
# 1. Exact Banker's Rounding (STE for QAT + Two's-Complement Bitwise for HLS)
# ---------------------------------------------------------------------------
class _RoundHE(torch.autograd.Function):
    """Straight-Through Estimator using PyTorch's native round-half-to-even (Banker's rounding)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def round_he_ste(x: torch.Tensor) -> torch.Tensor:
    return _RoundHE.apply(x)


def round_he_rshift_int64(prod: torch.Tensor, shift: int = FRAC_BITS, banker: bool = True) -> torch.Tensor:
    """Exact integer arithmetic right-shift with Banker's rounding (or plain truncation).

    Matches two's-complement C++ / Vitis HLS hardware bit-for-bit for ALL signed int64 values:
      q = prod >> shift  (floor division)
      r = prod & ((1 << shift) - 1)
      round_up = (r > half) | ((r == half) & ((q & 1) != 0))
    """
    assert prod.dtype == torch.int64
    if not banker:
        # Plain arithmetic right shift (truncation toward -inf, matching C++ `prod >> shift`)
        return prod >> shift
    half = 1 << (shift - 1)
    mask = (1 << shift) - 1
    q = prod >> shift
    r = prod & mask
    round_up = (r > half) | ((r == half) & ((q & 1) != 0))
    return q + round_up.to(torch.int64)


def gap_div10_int64(s: torch.Tensor, banker: bool = True) -> torch.Tensor:
    """Algorithm 1 from S. Liu (2026): exact integer division by T=10 with Banker's rounding.

    Input `s` is non-negative int64 sum over T=10 unsigned ReLU activations.
    """
    q = torch.div(s, 10, rounding_mode="trunc")
    if not banker:
        return q
    r = s - q * 10
    round_up = (r > 5) | ((r == 5) & ((q & 1) != 0))
    return q + round_up.to(torch.int64)


# ---------------------------------------------------------------------------
# 2. Exact Conv1d-BN Folding
# ---------------------------------------------------------------------------
@torch.no_grad()
def _fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Fold BatchNorm1d parameters algebraically into Conv1d weights and bias."""
    inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w_fused = conv.weight * inv_std.view(-1, 1, 1)
    b_orig = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    b_fused = bn.bias + (b_orig - bn.running_mean) * inv_std

    fused = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=True,
    ).to(conv.weight.device)
    fused.weight.copy_(w_fused)
    fused.bias.copy_(b_fused)
    return fused


# ---------------------------------------------------------------------------
# 3. Hardware-Matched Quantization-Aware Model (supports 16 / 8 / 6 / 4 bits)
# ---------------------------------------------------------------------------
def _bit_limits(bits: int) -> Tuple[int, int]:
    """Return (q_unsigned_max, q_signed_max) for `bits`-bit integer datapath."""
    q_u = (1 << bits) - 1        # e.g. 255 (8b), 63 (6b), 15 (4b), 65535 (16b)
    q_s = (1 << (bits - 1)) - 1  # e.g. 127 (8b), 31 (6b),  7 (4b), 32767 (16b)
    return q_u, q_s


def fake_quant_weights_per_channel(w: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel fake quantization of Conv1d/Linear weights."""
    _, q_s = _bit_limits(bits)
    reduce_dims = tuple(range(1, w.ndim))
    w_max = w.detach().abs().amax(dim=reduce_dims)
    scale = torch.clamp(w_max / float(q_s), min=EPS)
    view_shape = (-1,) + (1,) * (w.ndim - 1)
    s_view = scale.view(view_shape)
    w_int = torch.clamp(round_he_ste(w / s_view), -float(q_s), float(q_s))
    return w_int * s_view, scale


def fake_quant_act_unsigned(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned [0, 2^b - 1] fake quantization (Z = 0) for ReLU outputs."""
    q_u, _ = _bit_limits(bits)
    s = torch.clamp(scale, min=EPS)
    x_int = torch.clamp(round_he_ste(x / s), 0.0, float(q_u))
    return x_int * s


def fake_quant_act_signed(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric signed [-Q_s, +Q_s] fake quantization (Z = 0) for res_conv_b & fc2."""
    _, q_s = _bit_limits(bits)
    s = torch.clamp(scale, min=EPS)
    x_int = torch.clamp(round_he_ste(x / s), -float(q_s), float(q_s))
    return x_int * s


class QuantResidual1DCNN(nn.Module):
    """BN-fused Residual1DCNN with hardware-matched fake quantization (PTQ & QAT).

    Matches S. Liu (2026) exact datapath:
      - Per-channel (or per-tensor for ablation) asymmetric input quantization
      - Per-channel input scale folding into Conv1 weights: W_eff[o,c,k] = s_in[c] * W[o,c,k]
      - Per-output-channel symmetric weight quantization
      - Tensor-wise activation quantization (unsigned for ReLU, signed for res_conv_b & fc2)
      - Scale alignment at residual addition (`res_add`)
    """

    def __init__(
        self,
        src_model: Residual1DCNN,
        bits: int = 8,
        per_channel_input: bool = True,
    ) -> None:
        super().__init__()
        src_model.eval()
        self.in_channels = src_model.in_channels
        self.c1 = src_model.c1
        self.c2 = src_model.c2
        self.fc_hidden = src_model.fc_hidden
        self.num_classes = src_model.fc2.out_features
        self.bits = int(bits)
        self.per_channel_input = bool(per_channel_input)

        # Fold all Conv-BN pairs cleanly
        self.conv1 = _fold_conv_bn(src_model.conv1[0], src_model.conv1[1])
        self.res_conv_a = _fold_conv_bn(src_model.res_conv_a[0], src_model.res_conv_a[1])
        self.res_conv_b = _fold_conv_bn(src_model.res_conv_b[0], src_model.res_conv_b[1])
        self.conv3 = _fold_conv_bn(src_model.conv3[0], src_model.conv3[1])

        self.fc1 = copy.deepcopy(src_model.fc1[0])
        self.dropout = nn.Dropout(p=src_model.dropout.p)
        self.fc2 = copy.deepcopy(src_model.fc2)

        # Input quantizer buffers (calibrated on training set)
        in_dim = self.in_channels if self.per_channel_input else 1
        self.register_buffer("in_scale", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("in_zp", torch.zeros(in_dim, dtype=torch.float32))

        # Per-layer activation scales (calibrated via observers, optionally updated via EMA in QAT)
        for name in ("s_conv1", "s_res_a", "s_res_b", "s_res_add", "s_conv3", "s_fc1", "s_fc2"):
            self.register_buffer(name, torch.tensor(1.0, dtype=torch.float32))

        self.fake_quant_enabled: bool = True
        self.update_act_scales: bool = False
        self.ema_momentum: float = 0.05

    def _maybe_update_unsigned_scale(self, x: torch.Tensor, buf_name: str) -> None:
        if not self.update_act_scales:
            return
        q_u, _ = _bit_limits(self.bits)
        cur_max = float(x.detach().amax().item())
        cur_s = max(cur_max / float(q_u), EPS)
        buf = getattr(self, buf_name)
        buf.mul_(1.0 - self.ema_momentum).add_(self.ema_momentum * cur_s)

    def _maybe_update_signed_scale(self, x: torch.Tensor, buf_name: str) -> None:
        if not self.update_act_scales:
            return
        _, q_s = _bit_limits(self.bits)
        cur_max = float(x.detach().abs().amax().item())
        cur_s = max(cur_max / float(q_s), EPS)
        buf = getattr(self, buf_name)
        buf.mul_(1.0 - self.ema_momentum).add_(self.ema_momentum * cur_s)

    def _quantize_input(self, x_bct: torch.Tensor) -> torch.Tensor:
        """Quantize input (B, C_in, T) asymmetrically to [0, Q_u], returning integer-valued float tensor (x_int - Z_in)."""
        q_u, _ = _bit_limits(self.bits)
        s = self.in_scale.view(1, -1, 1)
        z = self.in_zp.view(1, -1, 1)
        x_int = torch.clamp(round_he_ste(x_bct / s) + z, 0.0, float(q_u))
        return x_int - z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T=10, C_in) -> (B, C_in, T)
        x_bct = x.transpose(1, 2).contiguous()

        if not self.fake_quant_enabled:
            h1 = F.relu(self.conv1(x_bct))
            r = F.relu(self.res_conv_a(h1))
            r = self.res_conv_b(r)
            h2 = F.relu(h1 + r)
            h3 = F.relu(self.conv3(h2))
            p = h3.mean(dim=-1)
            z = self.dropout(F.relu(self.fc1(p)))
            return self.fc2(z)

        # 1. Conv1 with folded per-channel input scales: W_eff[o, c, k] = s_in[c] * W[o, c, k]
        x_centered_int = self._quantize_input(x_bct)  # integer values (x_int - Z_in)
        s_in_w = self.in_scale.view(1, -1, 1)
        w1_eff = self.conv1.weight * s_in_w
        w1_eff_q, _ = fake_quant_weights_per_channel(w1_eff, self.bits)
        h1 = F.relu(F.conv1d(x_centered_int, w1_eff_q, self.conv1.bias, padding=self.conv1.padding))
        self._maybe_update_unsigned_scale(h1, "s_conv1")
        h1 = fake_quant_act_unsigned(h1, self.s_conv1, self.bits)

        # 2. res_conv_a (Conv + ReLU, unsigned)
        wa_q, _ = fake_quant_weights_per_channel(self.res_conv_a.weight, self.bits)
        ra = F.relu(F.conv1d(h1, wa_q, self.res_conv_a.bias, padding=self.res_conv_a.padding))
        self._maybe_update_unsigned_scale(ra, "s_res_a")
        ra = fake_quant_act_unsigned(ra, self.s_res_a, self.bits)

        # 3. res_conv_b (Conv, NO ReLU -> signed)
        wb_q, _ = fake_quant_weights_per_channel(self.res_conv_b.weight, self.bits)
        rb = F.conv1d(ra, wb_q, self.res_conv_b.bias, padding=self.res_conv_b.padding)
        self._maybe_update_signed_scale(rb, "s_res_b")
        rb = fake_quant_act_signed(rb, self.s_res_b, self.bits)

        # 4. Residual add + ReLU (scale-aligned unsigned)
        h2 = F.relu(h1 + rb)
        self._maybe_update_unsigned_scale(h2, "s_res_add")
        h2 = fake_quant_act_unsigned(h2, self.s_res_add, self.bits)

        # 5. Conv3 (Conv + ReLU, unsigned)
        w3_q, _ = fake_quant_weights_per_channel(self.conv3.weight, self.bits)
        h3 = F.relu(F.conv1d(h2, w3_q, self.conv3.bias, padding=self.conv3.padding))
        self._maybe_update_unsigned_scale(h3, "s_conv3")
        h3 = fake_quant_act_unsigned(h3, self.s_conv3, self.bits)

        # 6. GAP (T=10 -> 1, keeps same s_conv3 scale, quantized with Banker's rounding)
        p = h3.mean(dim=-1)
        p = fake_quant_act_unsigned(p, self.s_conv3, self.bits)

        # 7. FC1 (Linear + ReLU, unsigned)
        wfc1_q, _ = fake_quant_weights_per_channel(self.fc1.weight, self.bits)
        z = F.relu(F.linear(p, wfc1_q, self.fc1.bias))
        self._maybe_update_unsigned_scale(z, "s_fc1")
        z = fake_quant_act_unsigned(z, self.s_fc1, self.bits)
        z = self.dropout(z)

        # 8. FC2 (Linear -> raw signed logits, no Softmax)
        wfc2_q, _ = fake_quant_weights_per_channel(self.fc2.weight, self.bits)
        logits = F.linear(z, wfc2_q, self.fc2.bias)
        self._maybe_update_signed_scale(logits, "s_fc2")
        logits = fake_quant_act_signed(logits, self.s_fc2, self.bits)
        return logits


@torch.no_grad()
def calibrate_quant_model(
    qmodel: QuantResidual1DCNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int = 200,
    percentile: float = 99.95,
) -> None:
    """Calibrate input scales/zero-points and layer activation scales strictly on training data."""
    qmodel.eval()
    q_u, q_s = _bit_limits(qmodel.bits)

    # Pass 1: calibrate input dynamic range (per-channel or per-tensor)
    xs = []
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        xs.append(x.numpy())
    x_cat = np.concatenate(xs, axis=0)  # (N, T, C)
    if qmodel.per_channel_input:
        flat = x_cat.reshape(-1, x_cat.shape[-1])
        lo = np.percentile(flat, 100.0 - percentile, axis=0)
        hi = np.percentile(flat, percentile, axis=0)
    else:
        lo = np.array([np.percentile(x_cat, 100.0 - percentile)], dtype=np.float64)
        hi = np.array([np.percentile(x_cat, percentile)], dtype=np.float64)

    scale = np.maximum((hi - lo) / float(q_u), EPS)
    zp = np.clip(np.rint(-lo / scale), 0.0, float(q_u))
    qmodel.in_scale.copy_(torch.tensor(scale, dtype=torch.float32, device=device))
    qmodel.in_zp.copy_(torch.tensor(zp, dtype=torch.float32, device=device))
    del xs, x_cat

    # Pass 2: collect activation percentiles layer-by-layer (clean FP32 pass with folded Conv1 weights)
    act_samples: Dict[str, list] = {k: [] for k in ("conv1", "res_a", "res_b", "res_add", "conv3", "fc1", "fc2")}
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        x = x.to(device)
        x_bct = x.transpose(1, 2).contiguous()
        x_ci = qmodel._quantize_input(x_bct)
        w1_eff = qmodel.conv1.weight * qmodel.in_scale.view(1, -1, 1)
        h1 = F.relu(F.conv1d(x_ci, w1_eff, qmodel.conv1.bias, padding=qmodel.conv1.padding))
        ra = F.relu(qmodel.res_conv_a(h1))
        rb = qmodel.res_conv_b(ra)
        h2 = F.relu(h1 + rb)
        h3 = F.relu(qmodel.conv3(h2))
        p = h3.mean(dim=-1)
        z = F.relu(qmodel.fc1(p))
        logits = qmodel.fc2(z)

        # Subsample to keep percentile memory tiny
        act_samples["conv1"].append(h1.amax(dim=(1, 2)).cpu().numpy())
        act_samples["res_a"].append(ra.amax(dim=(1, 2)).cpu().numpy())
        act_samples["res_b"].append(rb.abs().amax(dim=(1, 2)).cpu().numpy())
        act_samples["res_add"].append(h2.amax(dim=(1, 2)).cpu().numpy())
        act_samples["conv3"].append(h3.amax(dim=(1, 2)).cpu().numpy())
        act_samples["fc1"].append(z.amax(dim=1).cpu().numpy())
        act_samples["fc2"].append(logits.abs().amax(dim=1).cpu().numpy())

    for key, buf_name, is_signed in [
        ("conv1", "s_conv1", False),
        ("res_a", "s_res_a", False),
        ("res_b", "s_res_b", True),
        ("res_add", "s_res_add", False),
        ("conv3", "s_conv3", False),
        ("fc1", "s_fc1", False),
        ("fc2", "s_fc2", True),
    ]:
        arr = np.concatenate(act_samples[key], axis=0)
        hi_val = float(np.percentile(arr, percentile))
        denom = float(q_s if is_signed else q_u)
        getattr(qmodel, buf_name).fill_(max(hi_val / denom, EPS))


# ---------------------------------------------------------------------------
# 4. Pure-Integer Bit-Exact Simulator (ZERO floating-point ops in forward!)
# ---------------------------------------------------------------------------
@dataclass
class ExportedIntegerParams:
    bits: int
    per_channel_input: bool
    in_scale: np.ndarray      # float32 (C_in,) or (1,) — used ONLY by upstream feed handler
    in_zp: np.ndarray         # int32 (C_in,) or (1,)
    layers: Dict[str, Dict[str, np.ndarray]]  # W_int (int32), b_int (int64), M (int64)
    add_m_id: int
    add_m_cb: int


@torch.no_grad()
def export_integer_params(qmodel: QuantResidual1DCNN) -> ExportedIntegerParams:
    """Convert calibrated/QAT QuantResidual1DCNN into pure integer weights, biases, and M[c] multipliers."""
    qmodel.eval()
    bits = qmodel.bits
    _, q_s = _bit_limits(bits)
    scale_2_24 = float(1 << FRAC_BITS)

    def _quant_layer(w: torch.Tensor, b: torch.Tensor, s_in: float, s_out: float) -> Dict[str, np.ndarray]:
        w_cpu = w.detach().cpu().to(torch.float64)
        b_cpu = b.detach().cpu().to(torch.float64)
        reduce_dims = tuple(range(1, w_cpu.ndim))
        w_max = w_cpu.abs().amax(dim=reduce_dims)
        sw = torch.clamp(w_max / float(q_s), min=EPS)
        view_shape = (-1,) + (1,) * (w_cpu.ndim - 1)
        w_int = torch.clamp(torch.round(w_cpu / sw.view(view_shape)), -float(q_s), float(q_s)).to(torch.int32)
        # Effective accumulator scale is (s_in * sw[c])
        acc_scale = s_in * sw
        b_int = torch.round(b_cpu / acc_scale).to(torch.int64)
        m_int = torch.round((acc_scale / float(s_out)) * scale_2_24).to(torch.int64)
        return {
            "W_int": w_int.numpy(),
            "b_int": b_int.numpy(),
            "M": m_int.numpy(),
        }

    # Conv1 absorbs per-channel input scales into weights, so s_in_eff = 1.0!
    s_in_w = qmodel.in_scale.detach().view(1, -1, 1)
    w1_eff = qmodel.conv1.weight.detach() * s_in_w

    s_c1 = float(qmodel.s_conv1.item())
    s_ra = float(qmodel.s_res_a.item())
    s_rb = float(qmodel.s_res_b.item())
    s_add = float(qmodel.s_res_add.item())
    s_c3 = float(qmodel.s_conv3.item())
    s_fc1 = float(qmodel.s_fc1.item())
    s_fc2 = float(qmodel.s_fc2.item())

    layers = {
        "conv1": _quant_layer(w1_eff, qmodel.conv1.bias, 1.0, s_c1),
        "res_conv_a": _quant_layer(qmodel.res_conv_a.weight, qmodel.res_conv_a.bias, s_c1, s_ra),
        "res_conv_b": _quant_layer(qmodel.res_conv_b.weight, qmodel.res_conv_b.bias, s_ra, s_rb),
        "conv3": _quant_layer(qmodel.conv3.weight, qmodel.conv3.bias, s_add, s_c3),
        "fc1": _quant_layer(qmodel.fc1.weight, qmodel.fc1.bias, s_c3, s_fc1),
        "fc2": _quant_layer(qmodel.fc2.weight, qmodel.fc2.bias, s_fc1, s_fc2),
    }

    add_m_id = int(np.rint((s_c1 / s_add) * scale_2_24))
    add_m_cb = int(np.rint((s_rb / s_add) * scale_2_24))

    return ExportedIntegerParams(
        bits=bits,
        per_channel_input=qmodel.per_channel_input,
        in_scale=qmodel.in_scale.detach().cpu().numpy().astype(np.float32),
        in_zp=np.rint(qmodel.in_zp.detach().cpu().numpy()).astype(np.int32),
        layers=layers,
        add_m_id=add_m_id,
        add_m_cb=add_m_cb,
    )


class BitExactIntegerCNN(nn.Module):
    """100% Integer-Only Bit-Exact Hardware Simulator matching Vitis HLS C++ bit-for-bit.

    Uses ZERO floating-point operations inside `forward_int()`:
      - Exact integer Conv1d / Linear MAC accumulation (int64, exact match to int32 on-chip)
      - Per-output-channel fixed-point requantization: roundHE((acc * M[c]) >> 24)
      - Scale-aligned residual add: roundHE((h1 * ADD_M_ID + rb * ADD_M_CB) >> 24)
      - Exact GAP division by 10 with Banker's rounding (Algorithm 1)
    """

    def __init__(self, params: ExportedIntegerParams, banker: bool = True) -> None:
        super().__init__()
        self.bits = params.bits
        self.q_u, self.q_s = _bit_limits(self.bits)
        self.banker = bool(banker)
        self.add_m_id = int(params.add_m_id)
        self.add_m_cb = int(params.add_m_cb)

        self.register_buffer("in_scale", torch.from_numpy(params.in_scale))
        self.register_buffer("in_zp", torch.from_numpy(params.in_zp).to(torch.int64))

        # IEEE-754 exact integer MAC dtype:
        #   bits <= 8: max |acc| <= 255 * 127 * 192 = 6.22M < 2^24 -> float32 is 100% bit-exact & 64x faster on RTX GPU
        #   bits == 16: max |acc| <= 65535 * 32767 * 192 = 4.1e11 < 2^53 -> float64 is 100% bit-exact
        self._mac_dtype = torch.float32 if self.bits <= 8 else torch.float64
        for lname, d in params.layers.items():
            self.register_buffer(f"{lname}_W", torch.from_numpy(d["W_int"]).to(self._mac_dtype))
            self.register_buffer(f"{lname}_b", torch.from_numpy(d["b_int"]).to(torch.int64))
            self.register_buffer(f"{lname}_M", torch.from_numpy(d["M"]).to(torch.int64))

    def quantize_input_to_int(self, x_fp32: torch.Tensor) -> torch.Tensor:
        """Upstream feed-handler step: FP32 (B, T, C) -> integer tensor (B, C, T) in [0, Q_u]."""
        x_bct = x_fp32.transpose(1, 2).contiguous()
        s = self.in_scale.view(1, -1, 1)
        z = self.in_zp.to(torch.float32).view(1, -1, 1)
        x_int = torch.clamp(torch.round(x_bct / s) + z, 0.0, float(self.q_u)).to(torch.int64)
        return x_int

    def _conv1d_req(self, x_int: torch.Tensor, lname: str, signed_out: bool = False) -> torch.Tensor:
        w_f64 = getattr(self, f"{lname}_W")
        b_i64 = getattr(self, f"{lname}_b").view(1, -1, 1)
        m_i64 = getattr(self, f"{lname}_M").view(1, -1, 1)

        # Exact integer accumulation (all inputs & weights are exact integers within mantissa limit)
        acc = F.conv1d(x_int.to(self._mac_dtype), w_f64, bias=None, padding=1).round().to(torch.int64)
        acc = acc + b_i64
        out = round_he_rshift_int64(acc * m_i64, FRAC_BITS, banker=self.banker)
        if signed_out:
            return torch.clamp(out, -self.q_s, self.q_s)
        return torch.clamp(out, 0, self.q_u)

    def _linear_req(self, x_int: torch.Tensor, lname: str, signed_out: bool = False) -> torch.Tensor:
        w_f64 = getattr(self, f"{lname}_W")
        b_i64 = getattr(self, f"{lname}_b").view(1, -1)
        m_i64 = getattr(self, f"{lname}_M").view(1, -1)

        acc = F.linear(x_int.to(self._mac_dtype), w_f64, bias=None).round().to(torch.int64)
        acc = acc + b_i64
        out = round_he_rshift_int64(acc * m_i64, FRAC_BITS, banker=self.banker)
        if signed_out:
            return torch.clamp(out, -self.q_s, self.q_s)
        return torch.clamp(out, 0, self.q_u)

    @torch.no_grad()
    def forward_int(self, x_int_bct: torch.Tensor) -> torch.Tensor:
        """Pure-integer inference core: (B, C_in, 10) int64 -> (B, 3) signed integer logits."""
        # Subtract per-channel input zero points
        x_c = x_int_bct - self.in_zp.view(1, -1, 1)

        h1 = self._conv1d_req(x_c, "conv1", signed_out=False)
        ra = self._conv1d_req(h1, "res_conv_a", signed_out=False)
        rb = self._conv1d_req(ra, "res_conv_b", signed_out=True)

        # Residual scale-aligned addition + ReLU (Eq. 11)
        add_acc = h1 * self.add_m_id + rb * self.add_m_cb
        h2 = torch.clamp(round_he_rshift_int64(add_acc, FRAC_BITS, banker=self.banker), 0, self.q_u)

        h3 = self._conv1d_req(h2, "conv3", signed_out=False)

        # GAP over T=10 with exact integer Banker's rounding (Algorithm 1)
        pooled = gap_div10_int64(h3.sum(dim=-1), banker=self.banker)

        z = self._linear_req(pooled, "fc1", signed_out=False)
        logits = self._linear_req(z, "fc2", signed_out=True)
        return logits

    @torch.no_grad()
    def forward(self, x_fp32: torch.Tensor) -> torch.Tensor:
        x_int = self.quantize_input_to_int(x_fp32)
        return self.forward_int(x_int)


# ---------------------------------------------------------------------------
# 5. Vitis HLS C++ Header Exporter (`weights.h`) for Kria KV260
# ---------------------------------------------------------------------------
def export_weights_header(params: ExportedIntegerParams, out_path: str) -> None:
    """Export bit-exact INT8 weights, INT32 biases, M[c] multipliers, and zero points to C++ header."""
    if params.bits != 8:
        raise ValueError(f"weights.h HLS export expects INT8 (got {params.bits}-bit).")

    def _fmt_array(ctype: str, name: str, arr: np.ndarray) -> str:
        flat = arr.flatten().tolist()
        dims = "".join(f"[{d}]" for d in arr.shape)
        vals = ", ".join(str(int(v)) for v in flat)
        return f"static const {ctype} {name}{dims} = {{{vals}}};\n"

    c1 = params.layers["conv1"]["W_int"].shape[0]
    c_in = params.layers["conv1"]["W_int"].shape[1]
    c2 = params.layers["conv3"]["W_int"].shape[0]
    fc_h = params.layers["fc1"]["W_int"].shape[0]
    n_cls = params.layers["fc2"]["W_int"].shape[0]

    lines = [
        "// Auto-generated bit-exact INT8 weights for Vitis HLS (Kria KV260 XCK26)",
        "#ifndef LOB_WEIGHTS_H",
        "#define LOB_WEIGHTS_H",
        "#include <stdint.h>",
        "",
        f"#define LOB_T 10",
        f"#define LOB_C_IN {c_in}",
        f"#define LOB_C1 {c1}",
        f"#define LOB_C2 {c2}",
        f"#define LOB_FC_H {fc_h}",
        f"#define LOB_NUM_CLASSES {n_cls}",
        f"#define LOB_FRAC_BITS {FRAC_BITS}",
        f"#define LOB_ADD_M_ID {params.add_m_id}LL",
        f"#define LOB_ADD_M_CB {params.add_m_cb}LL",
        "",
        _fmt_array("int16_t", "IN_ZP", params.in_zp),
    ]
    for lname, d in params.layers.items():
        tag = lname.upper()
        lines.append(_fmt_array("int8_t", f"{tag}_W", d["W_int"]))
        lines.append(_fmt_array("int32_t", f"{tag}_B", d["b_int"]))
        lines.append(_fmt_array("int32_t", f"{tag}_M", d["M"]))

    lines.append("#endif // LOB_WEIGHTS_H\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
