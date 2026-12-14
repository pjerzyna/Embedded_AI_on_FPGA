"""Kria KV260 (PYNQ) On-Board Benchmark: ARM Cortex-A53 (PS) vs FPGA INT8 IP (PL).

Run directly on the Kria KV260 board (with PYNQ / Kria-PYNQ image) once the Vivado
bitstream (`lob_kv260.bit` + `lob_kv260.hwh`) and golden test vectors (`vectors_P50_*.bin`)
are copied to the board.

Measures:
  1. 100% bit-exactness of physical FPGA IP against Python BitExactIntegerCNN across all 1,000 samples.
  2. Single-sample (batch=1) latency distribution (mean, median, p95, p99, std jitter) for:
       - FPGA PL Accelerator (AXI4-Lite CTRL),
       - ARM Cortex-A53 PS (ONNXRuntime / PyTorch CPU baseline).
"""

from __future__ import annotations

import argparse
import time
import numpy as np


def _summarize_latency(name: str, lat_us: np.ndarray) -> None:
    print(
        f"  {name:<26} | mean={lat_us.mean():7.2f} us | median={np.median(lat_us):7.2f} us "
        f"| p95={np.percentile(lat_us, 95):7.2f} us | p99={np.percentile(lat_us, 99):7.2f} us "
        f"| std={lat_us.std():6.2f} us"
    )


def benchmark_fpga_pl(bitstream: str, ip_name: str, x_u8: np.ndarray, ref_i8: np.ndarray) -> np.ndarray:
    from pynq import Overlay  # available on Kria KV260 PYNQ Linux

    ol = Overlay(bitstream)
    ip = getattr(ol, ip_name)

    # Vitis HLS s_axilite memory-mapped arrays: read base offsets from .hwh metadata (PYNQ 3.x)
    regs = ol.ip_dict[ip_name].get("registers", {})
    in_offset = regs.get("Memory_in_window", {}).get("address_offset", 0x400)
    out_offset = regs.get("Memory_out_logits", {}).get("address_offset", 0x010)
    in_word_idx = in_offset // 4
    out_word_idx = out_offset // 4
    mmio = ip.mmio.array  # direct uint32 mmap view (avoids Python ip.read/write wrapper overhead)

    n = len(x_u8)
    lat_total_us = np.empty(n, dtype=np.float64)
    lat_pl_us = np.empty(n, dtype=np.float64)
    exact_logits = 0
    exact_classes = 0

    # Pack 640 uint8 bytes -> 160 uint32 words for fast AXI4-Lite MMIO writes
    x_words = np.ascontiguousarray(x_u8).view(np.uint32)  # (N, 160)

    # Warmup (1 inference to ensure caches / MMIO page tables are warm)
    mmio[in_word_idx : in_word_idx + 160] = x_words[0]
    mmio[0] = 1
    while (mmio[0] & 2) == 0:
        pass
    _ = int(mmio[out_word_idx])

    for i in range(n):
        t0 = time.perf_counter_ns()
        # 1. Write 640-byte input window (160 x 32-bit words)
        mmio[in_word_idx : in_word_idx + 160] = x_words[i]
        # 2. Start IP (AP_START = bit 0) and poll AP_DONE (bit 1) directly via mmap
        t_start = time.perf_counter_ns()
        mmio[0] = 1
        while (mmio[0] & 2) == 0:
            pass
        t_done = time.perf_counter_ns()
        # 3. Read 3 signed int8 logits packed in 1 x 32-bit word (overflow-safe uint8->int8 view)
        raw_word = int(mmio[out_word_idx])
        dut = np.array(
            [raw_word & 0xFF, (raw_word >> 8) & 0xFF, (raw_word >> 16) & 0xFF],
            dtype=np.uint8,
        ).view(np.int8)
        t1 = time.perf_counter_ns()

        lat_total_us[i] = (t1 - t0) / 1e3
        lat_pl_us[i] = (t_done - t_start) / 1e3

        if np.array_equal(dut, ref_i8[i]):
            exact_logits += 1
        if int(dut.argmax()) == int(ref_i8[i].argmax()):
            exact_classes += 1

    print(f"\n[FPGA PL — Kria KV260] Bit-exact logits: {exact_logits}/{n} ({100.0*exact_logits/n:.2f}%)")
    print(f"[FPGA PL — Kria KV260] Exact classes   : {exact_classes}/{n} ({100.0*exact_classes/n:.2f}%)")
    _summarize_latency("Kria KV260 PL (compute)", lat_pl_us)
    _summarize_latency("Kria KV260 PS+PL (MMIO)", lat_total_us)
    return lat_total_us


def benchmark_arm_ps(onnx_path: str, n_iters: int = 1000) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x_dummy = np.random.randn(1, 10, 64).astype(np.float32)

    # Warmup
    for _ in range(50):
        sess.run(None, {in_name: x_dummy})

    lat_us = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter_ns()
        sess.run(None, {in_name: x_dummy})
        t1 = time.perf_counter_ns()
        lat_us[i] = (t1 - t0) / 1e3

    _summarize_latency("ARM Cortex-A53 (ONNX)", lat_us)
    return lat_us


def main() -> None:
    p = argparse.ArgumentParser(description="Kria KV260 PYNQ Benchmark: ARM PS vs FPGA PL")
    p.add_argument("--bitstream", type=str, default="lob_kv260_P50.bit")
    p.add_argument("--ip-name", type=str, default="lob_inference_0")
    p.add_argument("--vec-in", type=str, default="vectors_P50_in.bin")
    p.add_argument("--vec-ref", type=str, default="vectors_P50_ref.bin")
    p.add_argument("--onnx", type=str, default="", help="Optional ONNX model for ARM Cortex-A53 PS baseline")
    args = p.parse_args()

    x_u8 = np.fromfile(args.vec_in, dtype=np.uint8).reshape(-1, 640)
    ref_i8 = np.fromfile(args.vec_ref, dtype=np.int8).reshape(-1, 3)

    lat_pl = benchmark_fpga_pl(args.bitstream, args.ip_name, x_u8, ref_i8)
    if args.onnx:
        lat_ps = benchmark_arm_ps(args.onnx, n_iters=len(x_u8))
        speedup = np.median(lat_ps) / np.median(lat_pl)
        print(f"\nSpeedup (ARM PS median / FPGA PL median): {speedup:.2f}x")


if __name__ == "__main__":
    main()
