"""Export ONNX models (P0/P50/P75) for Kria KV260 ARM PS & benchmark batch=1 latency/jitter (Table 11 style)."""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models import Residual1DCNN

MODELS = [
    ("P0", "checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt"),
    ("P50", "checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P50.pt"),
    ("P75", "checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P75.pt"),
]


def _stats(arr_us: np.ndarray) -> dict:
    return {
        "mean_us": round(float(arr_us.mean()), 2),
        "median_us": round(float(np.median(arr_us)), 2),
        "p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "std_us": round(float(arr_us.std()), 2),
        "p99_over_med": round(float(np.percentile(arr_us, 99) / np.median(arr_us)), 2),
    }


def main(n_iters: int = 3000) -> None:
    os.makedirs("checkpoints/onnx", exist_ok=True)
    os.makedirs("results/hls_bench", exist_ok=True)
    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_cpu = torch.randn(1, 10, 64, dtype=torch.float32)
    x_np = x_cpu.numpy()
    rows = []

    for tag, ckpt_path in MODELS:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = Residual1DCNN(**obj["model_kwargs"]).eval()
        model.load_state_dict(obj["state_dict"])
        model.fuse_for_quantization()

        # Export fused ONNX (ready for Kria KV260 ARM Cortex-A53 PS baseline)
        onnx_path = f"checkpoints/onnx/cnn1d_{tag}_fused.onnx"
        torch.onnx.export(
            model, x_cpu, onnx_path,
            input_names=["lob_window"], output_names=["logits"], opset_version=13,
        )

        # 1. PyTorch Eager CPU (batch=1)
        with torch.no_grad():
            for _ in range(100):
                model(x_cpu)
            lat = np.empty(n_iters, dtype=np.float64)
            for i in range(n_iters):
                t0 = time.perf_counter_ns()
                model(x_cpu)
                lat[i] = (time.perf_counter_ns() - t0) / 1e3
        st_pt_cpu = _stats(lat)

        # 2. ONNXRuntime CPU (batch=1)
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        for _ in range(100):
            sess.run(None, {in_name: x_np})
        lat = np.empty(n_iters, dtype=np.float64)
        for i in range(n_iters):
            t0 = time.perf_counter_ns()
            sess.run(None, {in_name: x_np})
            lat[i] = (time.perf_counter_ns() - t0) / 1e3
        st_ort_cpu = _stats(lat)

        # 3. PyTorch Eager GPU (RTX 3050, batch=1 including sync)
        st_pt_gpu = None
        if device_gpu.type == "cuda":
            m_gpu = model.to(device_gpu)
            x_gpu = x_cpu.to(device_gpu)
            with torch.no_grad():
                for _ in range(100):
                    m_gpu(x_gpu)
                torch.cuda.synchronize()
                lat = np.empty(n_iters, dtype=np.float64)
                for i in range(n_iters):
                    t0 = time.perf_counter_ns()
                    m_gpu(x_gpu)
                    torch.cuda.synchronize()
                    lat[i] = (time.perf_counter_ns() - t0) / 1e3
            st_pt_gpu = _stats(lat)

        rows.append(
            {
                "model": tag,
                "onnx": onnx_path,
                "pytorch_cpu": st_pt_cpu,
                "onnxruntime_cpu": st_ort_cpu,
                "pytorch_gpu_rtx3050": st_pt_gpu,
            }
        )
        print(f"=== {tag} ({onnx_path}) ===")
        print(f"  PyTorch CPU     : med={st_pt_cpu['median_us']:6.1f} us | p99={st_pt_cpu['p99_us']:6.1f} us | std={st_pt_cpu['std_us']:5.1f} us | p99/med={st_pt_cpu['p99_over_med']:.2f}x")
        print(f"  ONNXRuntime CPU : med={st_ort_cpu['median_us']:6.1f} us | p99={st_ort_cpu['p99_us']:6.1f} us | std={st_ort_cpu['std_us']:5.1f} us | p99/med={st_ort_cpu['p99_over_med']:.2f}x")
        if st_pt_gpu:
            print(f"  PyTorch GPU 3050: med={st_pt_gpu['median_us']:6.1f} us | p99={st_pt_gpu['p99_us']:6.1f} us | std={st_pt_gpu['std_us']:5.1f} us | p99/med={st_pt_gpu['p99_over_med']:.2f}x")

    out_json = "results/hls_bench/host_latency_batch1.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
