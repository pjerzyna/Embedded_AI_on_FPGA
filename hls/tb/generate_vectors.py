"""Generate real NASDAQ 2020-01-30 bit-exact golden test vectors for Vitis HLS C++/RTL verification.

Exports 1,000 real test windows (200 per stock across AAPL, AMZN, MSFT, NVDA, TSLA) for
each QAT INT8 model (P0, P50, P75):
  - hls/tb/vectors_<TAG>_in.bin  : uint8 [N, 10*64]  (quantized inputs fed to AXI-Lite)
  - hls/tb/vectors_<TAG>_ref.bin : int8  [N, 3]      (exact expected INT8 logits from BitExactIntegerCNN)
  - hls/tb/vectors_<TAG>_y.bin   : int8  [N]         (ground-truth class labels 0/1/2)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data import ALL_SYMBOLS, DataConfig, build_datasets
from src.models import Residual1DCNN
from src.quantization import BitExactIntegerCNN, QuantResidual1DCNN, export_integer_params

OUT_DIR = os.path.join(ROOT_DIR, "hls", "tb")
N_SAMPLES = 1000

MODEL_SPECS = [
    ("P0", "checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt", "checkpoints/quantized/cnn1d_P0_qat_int8.pt"),
    ("P50", "checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P50.pt", "checkpoints/quantized/cnn1d_P50_qat_int8.pt"),
    ("P75", "checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P75.pt", "checkpoints/quantized/cnn1d_P75_qat_int8.pt"),
]


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading 2020-01-30 test windows (all5, compact64, causal_rolling W=5000, H=20)...")
    cfg = DataConfig(
        data_dir=os.path.join(ROOT_DIR, "data"),
        cache_dir=os.path.join(ROOT_DIR, "cache"),
        symbols=ALL_SYMBOLS,
        feature_set="compact64",
        window_size=10,
        horizon=20,
        alpha_spread=0.15,
        label_mode="smooth",
        threshold_mode="causal_ema",
        val_ratio=0.15,
        train_stride=50,  # fast unused train build; test is full
        eval_stride=1,
        norm_mode="causal_rolling",
        norm_window=5000,
        clip_z=10.0,
        use_cache=True,
    )
    bundle = build_datasets(cfg)
    te_ds = bundle["test_ds"]

    # Evenly sample N_SAMPLES windows spanning all 5 stocks & the full 2020-01-30 trading day
    idx_sel = np.linspace(0, len(te_ds) - 1, N_SAMPLES, dtype=np.int64)
    x_list, y_list = [], []
    for i in idx_sel:
        xw, yw = te_ds[int(i)]
        x_list.append(xw.numpy())
        y_list.append(int(yw.item()))
    X_fp32 = torch.from_numpy(np.stack(x_list, axis=0))  # (1000, 10, 64)
    y_true = np.array(y_list, dtype=np.int8)

    for tag, fp32_path, qat_path in MODEL_SPECS:
        fp_obj = torch.load(os.path.join(ROOT_DIR, fp32_path), map_location="cpu", weights_only=False)
        qat_obj = torch.load(os.path.join(ROOT_DIR, qat_path), map_location="cpu", weights_only=False)

        base = Residual1DCNN(**fp_obj["model_kwargs"]).eval()
        qmodel = QuantResidual1DCNN(base, bits=8, per_channel_input=True).eval()
        qmodel.load_state_dict(qat_obj["state_dict"])

        int_params = export_integer_params(qmodel)
        sim = BitExactIntegerCNN(int_params, banker=True).eval()

        with torch.no_grad():
            x_int_bct = sim.quantize_input_to_int(X_fp32)      # (N, 64, 10) int64 in [0, 255]
            ref_logits = sim.forward_int(x_int_bct)            # (N, 3) int64 in [-127, 127]

        # Store input row-major (N, T=10, C=64) uint8 matching lob_inference(in_window[10*64])
        x_u8 = x_int_bct.transpose(1, 2).contiguous().numpy().astype(np.uint8)
        ref_i8 = ref_logits.numpy().astype(np.int8)

        in_bin = os.path.join(OUT_DIR, f"vectors_{tag}_in.bin")
        ref_bin = os.path.join(OUT_DIR, f"vectors_{tag}_ref.bin")
        y_bin = os.path.join(OUT_DIR, f"vectors_{tag}_y.bin")
        x_u8.tofile(in_bin)
        ref_i8.tofile(ref_bin)
        y_true.tofile(y_bin)

        acc = float(np.mean(ref_i8.argmax(axis=1) == y_true) * 100.0)
        print(
            f"  [{tag}] Exported {N_SAMPLES} golden vectors -> {os.path.basename(in_bin)} "
            f"({x_u8.nbytes/1024:.0f} KB) | sample Acc={acc:.2f}% | logit range=[{ref_i8.min()}, {ref_i8.max()}]"
        )


if __name__ == "__main__":
    main()
