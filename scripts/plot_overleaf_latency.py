"""Generate publication-grade (IEEE-style) latency & speedup figure for Overleaf report.

Reads verified measurements from overleaf/kv260_P50_post_route_metrics.csv and outputs:
  - overleaf/latency_comparison_kv260.pdf  (vector, for LaTeX \\includegraphics)
  - overleaf/latency_comparison_kv260.png  (300 DPI, for slides & markdown preview)
"""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np


def load_metrics(csv_path: Path) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                out[(row["category"], row["metric"])] = float(row["value"])
            except ValueError:
                pass
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    metrics = load_metrics(root / "overleaf" / "kv260_P50_post_route_metrics.csv")

    # Verified batch=1 measurements for Residual1DCNN P50 (32/64/32), 1000 NASDAQ 2020-01-30 windows
    entries = [
        (
            "Kria KV260 FPGA PL\n(C++ /dev/mem, compute)",
            metrics[("on_board_kv260", "cpp_pl_compute_median_us")],
            metrics[("on_board_kv260", "cpp_pl_compute_p99_us")],
            "fpga",
        ),
        (
            "Host CPU x86\n(ONNXRuntime FP32)",
            metrics[("latency_comparison_batch1", "onnxruntime_cpu_host_median_us")],
            metrics[("latency_comparison_batch1", "onnxruntime_cpu_host_p99_us")],
            "cpu",
        ),
        (
            "Kria KV260 FPGA PS+PL\n(C++ /dev/mem, full MMIO)",
            metrics[("on_board_kv260", "cpp_ps_pl_mmio_median_us")],
            metrics[("on_board_kv260", "cpp_ps_pl_mmio_p99_us")],
            "fpga",
        ),
        (
            "Kria KV260 FPGA PS+PL\n(Python PYNQ, full MMIO)",
            metrics[("on_board_kv260", "pynq_ps_pl_mmio_median_us")],
            metrics[("on_board_kv260", "pynq_ps_pl_mmio_p99_us")],
            "fpga_py",
        ),
        (
            "Host CPU x86\n(PyTorch FP32)",
            metrics[("latency_comparison_batch1", "pytorch_cpu_host_median_us")],
            metrics[("latency_comparison_batch1", "pytorch_cpu_host_p99_us")],
            "cpu",
        ),
        (
            "NVIDIA RTX 3050 GPU\n(PyTorch FP32)",
            metrics[("latency_comparison_batch1", "pytorch_gpu_rtx3050_median_us")],
            metrics[("latency_comparison_batch1", "pytorch_gpu_rtx3050_p99_us")],
            "gpu",
        ),
        (
            "Kria KV260 ARM A53 PS\n(C++ -O3 INT8, baseline)",
            metrics[("on_board_kv260", "arm_ps_cpp_median_us")],
            metrics[("on_board_kv260", "arm_ps_cpp_p99_us")],
            "arm",
        ),
    ]

    hw_det_us = metrics[("hls_estimate", "latency_us")]  # 24.38 us
    arm_med = metrics[("on_board_kv260", "arm_ps_cpp_median_us")]  # 561.55 us

    # Publication-grade IEEE matplotlib style (clean, serif, no visual clutter)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Muted, colorblind-safe IEEE palette
    colors = {
        "fpga": "#1B6CA8",     # deep steel blue (our FPGA C++ accelerator)
        "fpga_py": "#5B9BD5",  # lighter steel blue (FPGA via Python PYNQ)
        "cpu": "#6C757D",      # neutral slate gray (host x86 CPU)
        "gpu": "#C0392B",      # muted crimson (discrete RTX 3050 GPU)
        "arm": "#4A4E69",      # dark slate (on-chip ARM Cortex-A53 baseline)
    }

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.8, 4.9),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    y = np.arange(len(entries))
    labels = [e[0] for e in entries]
    meds = np.array([e[1] for e in entries])
    p99s = np.array([e[2] for e in entries])
    bar_colors = [colors[e[3]] for e in entries]

    # -------------------------------------------------------------------------
    # Panel (a): Single-Sample Latency (Median + p99 tail) — horizontal bars
    # -------------------------------------------------------------------------
    bar_h = 0.56

    # Plot p99 tail extension behind/beside median
    ax1.barh(
        y,
        p99s,
        height=bar_h,
        color=bar_colors,
        alpha=0.26,
        edgecolor=bar_colors,
        linewidth=0.8,
        hatch="///",
        zorder=2,
    )
    # Plot solid median bar on top
    ax1.barh(
        y,
        meds,
        height=bar_h,
        color=bar_colors,
        alpha=0.95,
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )

    # Reference vertical dashed line for deterministic Post-Route hardware cycle count (24.38 us)
    ax1.axvline(
        hw_det_us,
        color="#1B6CA8",
        linestyle="--",
        linewidth=1.1,
        alpha=0.9,
        zorder=4,
    )

    for yi, m, p in zip(y, meds, p99s):
        x_text = max(m, p) + 12
        ratio = p / m
        if ratio < 1.02:
            txt = f"{m:.1f} µs  (p99: {p:.1f} µs, {ratio:.3f}×)"
        else:
            txt = f"{m:.1f} / {p:.1f} µs  ({ratio:.2f}×)"
        ax1.text(
            x_text,
            yi,
            txt,
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1A1A1A",
            fontweight="bold" if yi in (0, 2) else "normal",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 880)
    ax1.set_xlabel("Latency per inference, batch = 1 [µs]  (lower is better)")
    ax1.set_title("(a) Single-Sample Latency: Median and p99 Tail", fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":", color="#CCCCCC", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    med_patch = mpatches.Patch(facecolor="#555555", edgecolor="#222222", label="Median latency")
    p99_patch = mpatches.Patch(
        facecolor="#555555",
        alpha=0.26,
        edgecolor="#555555",
        hatch="///",
        label="p99 tail latency",
    )
    rtl_line = mlines.Line2D(
        [],
        [],
        color="#1B6CA8",
        linestyle="--",
        linewidth=1.1,
        label=f"RTL Post-Route: {hw_det_us:.2f} µs (2 438 cy)",
    )
    ax1.legend(
        handles=[med_patch, p99_patch, rtl_line],
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CCCCCC",
        fontsize=7.8,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Relative Speedup vs On-Chip ARM Cortex-A53 PS (561.55 us)
    # -------------------------------------------------------------------------
    speedups = arm_med / meds
    ratios = p99s / meds

    ax2.barh(
        y,
        speedups,
        height=bar_h,
        color=bar_colors,
        alpha=0.92,
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )
    ax2.axvline(1.0, color="#4A4E69", linestyle=":", linewidth=1.0, zorder=2)

    for yi, sp, rt in zip(y, speedups, ratios):
        ax2.text(
            sp + 0.45,
            yi,
            f"{sp:.2f}×",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if yi in (0, 2) else "normal",
            color="#1A1A1A",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([])  # shared row ordering with Panel (a)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 28.0)
    ax2.set_xlabel("Speedup vs. ARM A53 PS [×]  (higher is better)")
    ax2.set_title("(b) Median Speedup over ARM PS Baseline", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", color="#CCCCCC", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Compact category legend inside Panel (b)
    cat_handles = [
        mpatches.Patch(color=colors["fpga"], label="Kria KV260 FPGA (C++ /dev/mem)"),
        mpatches.Patch(color=colors["fpga_py"], label="Kria KV260 FPGA (Python PYNQ)"),
        mpatches.Patch(color=colors["arm"], label="Kria KV260 ARM A53 PS (C++ -O3)"),
        mpatches.Patch(color=colors["gpu"], label="Host GPU (RTX 3050, PyTorch)"),
        mpatches.Patch(color=colors["cpu"], label="Host CPU x86 (PyTorch / ORT)"),
    ]
    ax2.legend(
        handles=cat_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CCCCCC",
        fontsize=7.6,
    )

    fig.suptitle(
        "Residual1DCNN-P50 (QAT INT8, 20.6 KB, 186.5k MAC) — Batch-1 Inference Latency & Speedup on Kria KV260 vs. GPU/CPU",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(left=0.19, right=0.98, top=0.86, bottom=0.13)

    out_pdf = root / "overleaf" / "latency_comparison_kv260.pdf"
    out_png = root / "overleaf" / "latency_comparison_kv260.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
