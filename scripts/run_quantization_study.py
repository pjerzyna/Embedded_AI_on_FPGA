"""Etap 2.2: Complete Hardware-Matched Quantization Study (PTQ vs QAT, Bit-Width Sweep & Pruning x QAT INT8).

Reproduces & extends S. Liu (IEEE Access 2026) on our NASDAQ LOB dataset (all5, compact64, H=20,
causal_rolling W=5000, held-out 2020-01-30 test day):
  Part A (on P0 baseline, 70,851 params):
    - FP32 reference
    - PTQ INT8 (per-tensor input — baseline without per-channel weight-folding)
    - PTQ full-integer (weights + activations, per-channel input weight-folding): INT16, INT8, INT6, INT4
    - QAT full-integer (weights + activations, per-channel input weight-folding): INT16, INT8, INT6, INT4
    - Hardware ablation on QAT INT8: Banker's rounding vs plain truncation
  Part B (Core research contribution — Structured Pruning x Quantization):
    - P0 (64/128/64, 69.2 KB INT8), P50 (32/64/32, 20.6 KB INT8), P75 (16/32/16, 6.8 KB INT8)
    - Each evaluated at FP32, PTQ INT8 (per-tensor), PTQ INT8 (per-channel), and QAT INT8
    - Exports bit-exact Vitis HLS C++ headers (`hls/weights/weights_<tag>_int8.h`) for Kria KV260!

All quantized accuracy results are measured with the 100% pure-integer `BitExactIntegerCNN` simulator!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data import ALL_SYMBOLS, DataConfig, build_datasets, make_dataloaders
from src.metrics import compute_classification_metrics, format_metrics_summary
from src.models import FocalLoss, Residual1DCNN
from src.pruning import count_cnn1d_macs
from src.quantization import (
    BitExactIntegerCNN,
    QuantResidual1DCNN,
    calibrate_quant_model,
    export_integer_params,
    export_weights_header,
)
from src.train import seed_everything


@torch.no_grad()
def eval_predictions(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    model.eval()
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        targets_all.append(y.numpy())
    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    return y_true, y_pred, compute_classification_metrics(y_true, y_pred)


def run_ptq_point(
    fp32_model: Residual1DCNN,
    bits: int,
    per_channel_input: bool,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[QuantResidual1DCNN, BitExactIntegerCNN, Dict[str, object]]:
    qmodel = QuantResidual1DCNN(fp32_model, bits=bits, per_channel_input=per_channel_input).to(device)
    calibrate_quant_model(qmodel, train_loader, device, max_batches=200, percentile=99.95)

    int_params = export_integer_params(qmodel)
    sim = BitExactIntegerCNN(int_params, banker=True).to(device)

    _, val_pred_int, val_m = eval_predictions(sim, val_loader, device)
    _, test_pred_int, test_m = eval_predictions(sim, test_loader, device)
    _, val_pred_fq, _ = eval_predictions(qmodel, val_loader, device)
    fq_agree = float(np.mean(val_pred_fq == val_pred_int) * 100.0)

    info = {
        "bits": bits,
        "per_channel_input": per_channel_input,
        "val_macro_f1": val_m["macro_f1"],
        "val_acc": val_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "test_acc": test_m["accuracy"],
        "test_per_class": test_m["per_class"],
        "fq_vs_int_val_agree_pct": round(fq_agree, 3),
    }
    return qmodel, sim, info


def run_qat_point(
    fp32_model: Residual1DCNN,
    bits: int,
    per_channel_input: bool,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 3407,
) -> Tuple[QuantResidual1DCNN, BitExactIntegerCNN, object, Dict[str, object]]:
    seed_everything(seed)
    qmodel = QuantResidual1DCNN(fp32_model, bits=bits, per_channel_input=per_channel_input).to(device)
    calibrate_quant_model(qmodel, train_loader, device, max_batches=200, percentile=99.95)

    optimizer = torch.optim.Adam(qmodel.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)

    best_val_f1 = -1.0
    best_ep = 0
    best_state = None
    freeze_ep = max(1, epochs // 2)  # update activation EMA scales in first half, freeze in second half

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        qmodel.train()
        qmodel.update_act_scales = (ep <= freeze_ep)

        tr_loss_sum = 0.0
        tr_n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = qmodel(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), max_norm=2.0)
            optimizer.step()
            bs = y.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)

        # Model selection uses the BIT-EXACT INTEGER forward pass on validation (S. Liu Section IV-C2!)
        qmodel.update_act_scales = False
        int_params_ep = export_integer_params(qmodel)
        sim_ep = BitExactIntegerCNN(int_params_ep, banker=True).to(device)
        _, _, val_m = eval_predictions(sim_ep, val_loader, device)
        vf1 = val_m["macro_f1"]
        lr_now = optimizer.param_groups[0]["lr"]

        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in qmodel.state_dict().items()}
            mark = " *BEST*"
        else:
            mark = ""
        print(
            f"    QAT-{bits:02d}b Ep {ep:02d}/{epochs:02d} | tr_loss={tr_loss:.4f} "
            f"| int_val_F1={vf1:.4f} | int_val_acc={val_m['accuracy']*100:.2f}% "
            f"| lr={lr_now:.1e} | {time.time()-t_ep:.1f}s{mark}"
        )

    assert best_state is not None
    qmodel.load_state_dict(best_state)
    qmodel.eval()
    int_params = export_integer_params(qmodel)
    sim = BitExactIntegerCNN(int_params, banker=True).to(device)

    _, val_pred_int, val_m = eval_predictions(sim, val_loader, device)
    _, test_pred_int, test_m = eval_predictions(sim, test_loader, device)
    _, val_pred_fq, _ = eval_predictions(qmodel, val_loader, device)
    fq_agree = float(np.mean(val_pred_fq == val_pred_int) * 100.0)

    info = {
        "bits": bits,
        "per_channel_input": per_channel_input,
        "best_epoch": best_ep,
        "val_macro_f1": val_m["macro_f1"],
        "val_acc": val_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "test_acc": test_m["accuracy"],
        "test_per_class": test_m["per_class"],
        "fq_vs_int_val_agree_pct": round(fq_agree, 3),
    }
    return qmodel, sim, int_params, info


def _plot_bitwidth_study(fp32_p0: Dict, ptq_pt_int8: Dict, bit_rows: List[Dict], out_png: str) -> None:
    bits = [r["bits"] for r in bit_rows]  # [16, 8, 6, 4]
    x_pos = np.arange(len(bits))
    x_labels = [f"INT{b}" for b in bits]

    ptq_test = [r["ptq_test_f1"] * 100.0 for r in bit_rows]
    qat_test = [r["qat_test_f1"] * 100.0 for r in bit_rows]
    ptq_val = [r["ptq_val_f1"] * 100.0 for r in bit_rows]
    qat_val = [r["qat_val_f1"] * 100.0 for r in bit_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    # Panel A: Validation set (design selection — like Table 7 / Fig 5 of S. Liu)
    ax1.axhline(fp32_p0["val_macro_f1"] * 100.0, color="#6B7280", linestyle=":", linewidth=1.6, label=f"FP32 ref ({fp32_p0['val_macro_f1']*100:.2f}%)")
    ax1.plot(x_pos, ptq_val, "o--", color="#DC2626", linewidth=2.0, markersize=7, label="PTQ (per-channel input fold)")
    ax1.plot(x_pos, qat_val, "s-", color="#2563EB", linewidth=2.2, markersize=7, label="QAT (Bit-Exact Int Sim)")
    ax1.scatter([1], [ptq_pt_int8["val_macro_f1"] * 100.0], marker="x", s=95, linewidths=2.2, color="#991B1B", zorder=5,
                label=f"PTQ INT8 per-tensor ({ptq_pt_int8['val_macro_f1']*100:.2f}%)")
    for xi, yp, yq in zip(x_pos, ptq_val, qat_val):
        ax1.annotate(f"{yq:.2f}%", (xi, yq), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, fontweight="bold", color="#1D4ED8")
        ax1.annotate(f"{yp:.2f}%", (xi, yp), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#B91C1C")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, fontsize=10)
    ax1.set_ylabel("Val Macro-F1 (%) — 2019-03-27", fontsize=10)
    ax1.set_title("Analiza szerokości bitowej (Val — wybór architektury)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(max(15, min(min(ptq_val), ptq_pt_int8["val_macro_f1"] * 100.0) - 6), fp32_p0["val_macro_f1"] * 100.0 + 5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8, loc="lower left")

    # Panel B: Test set (2020-01-30, held-out)
    ax2.axhline(fp32_p0["test_macro_f1"] * 100.0, color="#6B7280", linestyle=":", linewidth=1.6, label=f"FP32 ref ({fp32_p0['test_macro_f1']*100:.2f}%)")
    ax2.plot(x_pos, ptq_test, "o--", color="#DC2626", linewidth=2.0, markersize=7, label="PTQ (per-channel input fold)")
    ax2.plot(x_pos, qat_test, "s-", color="#059669", linewidth=2.2, markersize=7, label="QAT (Bit-Exact Int Sim)")
    ax2.scatter([1], [ptq_pt_int8["test_macro_f1"] * 100.0], marker="x", s=95, linewidths=2.2, color="#991B1B", zorder=5,
                label=f"PTQ INT8 per-tensor ({ptq_pt_int8['test_macro_f1']*100:.2f}%)")
    for xi, yp, yq in zip(x_pos, ptq_test, qat_test):
        ax2.annotate(f"{yq:.2f}%", (xi, yq), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, fontweight="bold", color="#047857")
        ax2.annotate(f"{yp:.2f}%", (xi, yp), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#B91C1C")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, fontsize=10)
    ax2.set_ylabel("Test Macro-F1 (%) — 2020-01-30", fontsize=10)
    ax2.set_title("Analiza szerokości bitowej (Test 2020-01-30, Bit-Exact)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(max(15, min(min(ptq_test), ptq_pt_int8["test_macro_f1"] * 100.0) - 6), fp32_p0["test_macro_f1"] * 100.0 + 5)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _plot_pruning_x_qat(combo_rows: List[Dict], out_png: str) -> None:
    tags = [r["tag"] for r in combo_rows]
    x = np.arange(len(tags))
    w = 0.21

    fp32 = [r["fp32_test_f1"] * 100.0 for r in combo_rows]
    ptq_pt = [r["ptq_pertensor_test_f1"] * 100.0 for r in combo_rows]
    ptq_pc = [r["ptq_perchan_test_f1"] * 100.0 for r in combo_rows]
    qat_i8 = [r["qat_int8_test_f1"] * 100.0 for r in combo_rows]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)
    b1 = ax.bar(x - 1.5 * w, fp32, w, label="FP32 (32-bit)", color="#6B7280", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x - 0.5 * w, ptq_pt, w, label="PTQ INT8 (per-tensor)", color="#EF4444", edgecolor="black", linewidth=0.5)
    b3 = ax.bar(x + 0.5 * w, ptq_pc, w, label="PTQ INT8 (per-channel fold)", color="#F59E0B", edgecolor="black", linewidth=0.5)
    b4 = ax.bar(x + 1.5 * w, qat_i8, w, label="QAT INT8 (Bit-Exact HLS)", color="#059669", edgecolor="black", linewidth=0.5)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    x_labels = [
        f"{r['tag']} ({r['c1']}/{r['c2']}/{r['fc_hidden']})\n{r['int8_weights_kb']:.1f} KB INT8 | {r['macs']/1e3:.0f}k MAC"
        for r in combo_rows
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Test Macro-F1 (%) — 2020-01-30", fontsize=10)
    ax.set_title("Structured Pruning × Kwantyzacja INT8 na Kria KV260 (all5, compact64, H=20)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(fp32) + 8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, ncol=2, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _write_summary_md(
    fp32_p0: Dict,
    ptq_pt_int8: Dict,
    bit_rows: List[Dict],
    rounding_ablation: Dict,
    combo_rows: List[Dict],
    out_md: str,
) -> None:
    lines = [
        "# Etap 2.2 — Kwantyzacja PTQ vs QAT, Analiza Szerokości Bitowej i Pruning × QAT INT8",
        "",
        "**Potok sprzętowy (1:1 z artykułem S. Liu, IEEE Access 2026):**",
        "* Dokładna fuzja `Conv1d-BatchNorm1d`,",
        "* Kwantyzacja wejścia per-channel z wchłonięciem skal do wag `Conv1` ($W_{\\text{eff}}[o,c,k] = s_{\\text{in}}[c] W[o,c,k]$),",
        "* Wyrównanie skal na dodawaniu rezydualnym (`ADD_M_ID`, `ADD_M_CB`),",
        "* Zaokrąglanie bankierskie (*Banker's rounding*, `FRAC_BITS = 24`) i dokładne dzielenie GAP przez 10 (Algorytm 1),",
        "* Wszystkie wyniki skwantyzowane zweryfikowane **w 100% całkowitoliczbowym symulatorze `BitExactIntegerCNN`** (zero operacji zmiennoprzecinkowych!).",
        "",
        "## 1. Analiza szerokości bitowej na `P0` (`64/128/64`, 70 851 param.)",
        "",
        "| Metoda / Precyzja | Rozmiar wag | Val Macro-F1 (`2019`) | **Test Macro-F1 (`2020`)** | $\\Delta$ vs FP32 | Test Acc | Zgodność FQ↔Int |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **FP32 (referencja)** | `276.8 KB` | `{fp32_p0['val_macro_f1']:.4f}` | **`{fp32_p0['test_macro_f1']:.4f}`** | ref. | `{fp32_p0['test_acc']*100:.2f}%` | — |",
        f"| PTQ INT8 *(per-tensor input)* | `69.2 KB` | `{ptq_pt_int8['val_macro_f1']:.4f}` | `{ptq_pt_int8['test_macro_f1']:.4f}` | `{(ptq_pt_int8['test_macro_f1']-fp32_p0['test_macro_f1'])*100:+.2f}` pkt | `{ptq_pt_int8['test_acc']*100:.2f}%` | `{ptq_pt_int8['fq_vs_int_val_agree_pct']:.2f}%` |",
    ]
    for r in bit_rows:
        kb = 70851 * (r["bits"] / 8.0) / 1024.0
        dp = (r["ptq_test_f1"] - fp32_p0["test_macro_f1"]) * 100.0
        dq = (r["qat_test_f1"] - fp32_p0["test_macro_f1"]) * 100.0
        lines.append(
            f"| PTQ INT{r['bits']} *(per-channel fold)* | `{kb:.1f} KB` | `{r['ptq_val_f1']:.4f}` | `{r['ptq_test_f1']:.4f}` | `{dp:+.2f}` pkt | `{r['ptq_test_acc']*100:.2f}%` | `{r['ptq_agree_pct']:.2f}%` |"
        )
        lines.append(
            f"| **QAT INT{r['bits']}** *(Bit-Exact)* | `{kb:.1f} KB` | **`{r['qat_val_f1']:.4f}`** | **`{r['qat_test_f1']:.4f}`** | **`{dq:+.2f}` pkt** | `{r['qat_test_acc']*100:.2f}%` | `{r['qat_agree_pct']:.2f}%` |"
        )

    lines.extend([
        "",
        "## 2. Ablacja sprzętowa zaokrąglania (`P0 QAT INT8`, test `2020-01-30`)",
        f"* **Banker's rounding (`round-half-to-even`):** Test Macro-F1 = **`{rounding_ablation['banker_test_f1']:.4f}`** (`Acc = {rounding_ablation['banker_test_acc']*100:.2f}%`).",
        f"* **Zwykłe obcinanie (`truncation`, `>> 24`):** Test Macro-F1 = **`{rounding_ablation['trunc_test_f1']:.4f}`** (`Acc = {rounding_ablation['trunc_test_acc']*100:.2f}%`, różnica `{(rounding_ablation['trunc_test_f1']-rounding_ablation['banker_test_f1'])*100:+.2f}` pkt, zmienione predykcje: `{rounding_ablation['flipped_pct']:.2f}%`).",
        "",
        "## 3. Nasz główny wkład badawczy: Structured Pruning × QAT INT8 (pod Kria KV260)",
        "",
        "| Wariant | Kanały | Parametry | Rozmiar INT8 | MAC / inf. | FP32 Test F1 | PTQ INT8 (per-tensor) | PTQ INT8 (per-ch) | **QAT INT8 (Bit-Exact)** | $\\Delta$ vs P0 FP32 | Nagłówek HLS |",
        "| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for r in combo_rows:
        d_p0 = (r["qat_int8_test_f1"] - fp32_p0["test_macro_f1"]) * 100.0
        lines.append(
            f"| **`{r['tag']}`** | `{r['c1']}/{r['c2']}/{r['fc_hidden']}` | `{r['params']:,}` | **`{r['int8_weights_kb']:.1f} KB`** | `{r['macs']/1e3:.1f}k` "
            f"| `{r['fp32_test_f1']:.4f}` | `{r['ptq_pertensor_test_f1']:.4f}` | `{r['ptq_perchan_test_f1']:.4f}` "
            f"| **`{r['qat_int8_test_f1']:.4f}`** | `{d_p0:+.2f}` pkt | `{r['weights_h']}` |"
        )

    lines.extend([
        "",
        "## 4. Gotowa tabela LaTeX do Overleafa (Pruning × QAT INT8)",
        "",
        "```latex",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Kombinacja Structured Channel Pruning oraz kwantyzacji PTQ/QAT INT8 (\\texttt{all5}, \\texttt{compact64}, $H=20$, test 2020-01-30, symulacja bit-exact).}",
        "\\label{tab:pruning_qat}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & Param. & INT8 (KB) & kMAC & FP32 & PTQ (p.-t.) & PTQ (p.-ch.) & QAT INT8 \\\\",
        "\\midrule",
    ])
    for r in combo_rows:
        lines.append(
            f"\\texttt{{{r['tag']}}} ({r['c1']}/{r['c2']}) & {r['params']:,} & {r['int8_weights_kb']:.1f} & {r['macs']/1e3:.1f} & "
            f"{r['fp32_test_f1']:.4f} & {r['ptq_pertensor_test_f1']:.4f} & {r['ptq_perchan_test_f1']:.4f} & \\textbf{{{r['qat_int8_test_f1']:.4f}}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "```",
        "",
        "## 5. Wykresy (300 DPI)",
        "* `bitwidth_ptq_vs_qat.png` — PTQ vs QAT dla INT16 / INT8 / INT6 / INT4 (+ PTQ per-tensor).",
        "* `pruning_x_qat_pareto.png` — Structured Pruning (`P0 / P50 / P75`) × PTQ / QAT INT8.",
    ])

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _load_cnn_ckpt(path: str, device: torch.device) -> Tuple[Residual1DCNN, Dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model = Residual1DCNN(**obj["model_kwargs"]).to(device)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model, obj


def main() -> None:
    p = argparse.ArgumentParser(description="Etap 2.2: PTQ vs QAT, Bit-Width Study & Pruning x QAT INT8")
    p.add_argument("--p0-ckpt", type=str, default="checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt")
    p.add_argument("--p50-ckpt", type=str, default="checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P50.pt")
    p.add_argument("--p75-ckpt", type=str, default="checkpoints/pruned/cnn1d_all5_compact64_H20_roll5k_P75.pt")
    p.add_argument("--out-ckpt-dir", type=str, default="checkpoints/quantized")
    p.add_argument("--hls-weights-dir", type=str, default="hls/weights")
    p.add_argument("--results-dir", type=str, default="results/quantization")
    p.add_argument("--qat-epochs", type=int, default=10)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--train-stride", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    args = p.parse_args()

    t_all = time.time()
    seed_everything(args.seed)
    # Disable TF32 on Ampere GPU so float32 integer MAC accumulation stays 100% bit-exact (full 24-bit mantissa)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_ckpt_dir, exist_ok=True)
    os.makedirs(args.hls_weights_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    print("Loading all5 compact64 dataset (causal_rolling W=5000, H=20)...")
    data_cfg = DataConfig(
        data_dir="data",
        cache_dir="cache",
        symbols=ALL_SYMBOLS,
        feature_set="compact64",
        window_size=10,
        horizon=20,
        alpha_spread=0.15,
        label_mode="smooth",
        threshold_mode="causal_ema",
        val_ratio=0.15,
        train_stride=args.train_stride,
        eval_stride=1,
        norm_mode="causal_rolling",
        norm_window=5000,
        clip_z=10.0,
        use_cache=True,
    )
    bundle = build_datasets(data_cfg)
    train_loader, val_loader, test_loader = make_dataloaders(
        bundle["train_ds"],
        bundle["val_ds"],
        bundle["test_ds"],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    y_tr_active = bundle["train_ds"].labels[bundle["train_ds"].anchors]
    counts = np.bincount(y_tr_active, minlength=3).astype(np.float64)
    inv = np.sqrt(counts.sum() / (3.0 * np.maximum(counts, 1.0)))
    inv = inv / inv.mean()
    cw = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=2.0, weight=cw).to(device)

    # ------------------------------------------------------------------
    # PART A: Bit-Width Study & PTQ vs QAT on P0 (64/128/64)
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART A: BIT-WIDTH STUDY & PTQ vs QAT ON P0 (64/128/64, 70,851 params)")
    print("=" * 92)
    p0_model, p0_obj = _load_cnn_ckpt(args.p0_ckpt, device)
    _, _, p0_val_m = eval_predictions(p0_model, val_loader, device)
    _, _, p0_test_m = eval_predictions(p0_model, test_loader, device)
    fp32_p0 = {
        "val_macro_f1": p0_val_m["macro_f1"],
        "val_acc": p0_val_m["accuracy"],
        "test_macro_f1": p0_test_m["macro_f1"],
        "test_acc": p0_test_m["accuracy"],
    }
    print(f"P0 FP32 Ref | Val F1={fp32_p0['val_macro_f1']:.4f} | Test F1={fp32_p0['test_macro_f1']:.4f} | Acc={fp32_p0['test_acc']*100:.2f}%")

    # A.1: PTQ INT8 per-tensor input (motivation baseline from S. Liu)
    print("\n--- P0 PTQ INT8 (per-tensor input — no input weight-folding) ---")
    _, _, ptq_pt_int8 = run_ptq_point(p0_model, 8, False, train_loader, val_loader, test_loader, device)
    print(
        f"  PTQ INT8 (per-tensor) | Val F1={ptq_pt_int8['val_macro_f1']:.4f} | Test F1={ptq_pt_int8['test_macro_f1']:.4f} "
        f"| Acc={ptq_pt_int8['test_acc']*100:.2f}% | FQ<->Int={ptq_pt_int8['fq_vs_int_val_agree_pct']:.2f}%"
    )

    bit_rows: List[Dict[str, object]] = []
    p0_int8_qat_sim = None
    p0_int8_qat_params = None
    p0_int8_ptq_pc_info = None
    p0_int8_qat_info = None

    for bits in (16, 8, 6, 4):
        print(f"\n--- P0 Full-Integer {bits}-bit (per-channel input weight-folding) ---")
        _, _, ptq_info = run_ptq_point(p0_model, bits, True, train_loader, val_loader, test_loader, device)
        print(
            f"  PTQ INT{bits:02d} (per-ch) | Val F1={ptq_info['val_macro_f1']:.4f} | Test F1={ptq_info['test_macro_f1']:.4f} "
            f"| Acc={ptq_info['test_acc']*100:.2f}% | FQ<->Int={ptq_info['fq_vs_int_val_agree_pct']:.2f}%"
        )

        # Slightly higher LR for aggressive 4-bit QAT recovery
        lr_b = args.qat_lr * (2.0 if bits == 4 else 1.0)
        qmodel, sim, int_params, qat_info = run_qat_point(
            p0_model, bits, True, train_loader, val_loader, test_loader,
            criterion, device, epochs=args.qat_epochs, lr=lr_b, seed=args.seed,
        )
        print(
            f"  QAT INT{bits:02d} (BitEx)  | Val F1={qat_info['val_macro_f1']:.4f} | Test F1={qat_info['test_macro_f1']:.4f} "
            f"| Acc={qat_info['test_acc']*100:.2f}% | FQ<->Int={qat_info['fq_vs_int_val_agree_pct']:.2f}%"
        )

        # Save QAT checkpoint
        torch.save(
            {
                "pruning_tag": "P0",
                "bits": bits,
                "qat_info": qat_info,
                "state_dict": qmodel.cpu().state_dict(),
            },
            os.path.join(args.out_ckpt_dir, f"cnn1d_P0_qat_int{bits}.pt"),
        )

        bit_rows.append(
            {
                "bits": bits,
                "ptq_val_f1": ptq_info["val_macro_f1"],
                "ptq_test_f1": ptq_info["test_macro_f1"],
                "ptq_test_acc": ptq_info["test_acc"],
                "ptq_agree_pct": ptq_info["fq_vs_int_val_agree_pct"],
                "qat_val_f1": qat_info["val_macro_f1"],
                "qat_test_f1": qat_info["test_macro_f1"],
                "qat_test_acc": qat_info["test_acc"],
                "qat_agree_pct": qat_info["fq_vs_int_val_agree_pct"],
                "qat_best_epoch": qat_info["best_epoch"],
            }
        )

        if bits == 8:
            p0_int8_qat_sim = sim
            p0_int8_qat_params = int_params
            p0_int8_ptq_pc_info = ptq_info
            p0_int8_qat_info = qat_info
        else:
            del qmodel, sim
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # A.2: Hardware Rounding Ablation on P0 QAT INT8 (Banker's rounding vs plain truncation)
    print("\n--- Hardware Ablation: Banker's Rounding vs Plain Truncation (P0 QAT INT8) ---")
    assert p0_int8_qat_sim is not None and p0_int8_qat_params is not None
    _, pred_banker, m_banker = eval_predictions(p0_int8_qat_sim, test_loader, device)
    sim_trunc = BitExactIntegerCNN(p0_int8_qat_params, banker=False).to(device)
    _, pred_trunc, m_trunc = eval_predictions(sim_trunc, test_loader, device)
    flipped_pct = float(np.mean(pred_banker != pred_trunc) * 100.0)
    rounding_ablation = {
        "banker_test_f1": m_banker["macro_f1"],
        "banker_test_acc": m_banker["accuracy"],
        "trunc_test_f1": m_trunc["macro_f1"],
        "trunc_test_acc": m_trunc["accuracy"],
        "flipped_pct": round(flipped_pct, 3),
    }
    print(
        f"  Banker's rounding: Test F1={m_banker['macro_f1']:.4f} (Acc={m_banker['accuracy']*100:.2f}%)\n"
        f"  Plain truncation : Test F1={m_trunc['macro_f1']:.4f} (Acc={m_trunc['accuracy']*100:.2f}%) "
        f"| Flipped predictions: {flipped_pct:.2f}%"
    )
    p0_wh = os.path.join(args.hls_weights_dir, "weights_P0_int8.h")
    export_weights_header(p0_int8_qat_params, p0_wh)
    print(f"  Exported Vitis HLS header -> {p0_wh}")
    del p0_int8_qat_sim, sim_trunc
    gc.collect()

    # ------------------------------------------------------------------
    # PART B: Structured Pruning (P0 / P50 / P75) x QAT INT8
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART B: STRUCTURED PRUNING (P0 / P50 / P75) x PTQ / QAT INT8")
    print("=" * 92)
    assert p0_int8_ptq_pc_info is not None and p0_int8_qat_info is not None
    p0_mk = p0_obj["model_kwargs"]
    combo_rows: List[Dict[str, object]] = [
        {
            "tag": "P0",
            "c1": p0_mk["c1"],
            "c2": p0_mk["c2"],
            "fc_hidden": p0_mk["fc_hidden"],
            "params": p0_model.count_parameters(),
            "int8_weights_kb": round(p0_model.count_parameters() / 1024.0, 2),
            "macs": count_cnn1d_macs(p0_mk["in_channels"], p0_mk["c1"], p0_mk["c2"], p0_mk["fc_hidden"]),
            "fp32_val_f1": fp32_p0["val_macro_f1"],
            "fp32_test_f1": fp32_p0["test_macro_f1"],
            "ptq_pertensor_test_f1": ptq_pt_int8["test_macro_f1"],
            "ptq_perchan_test_f1": p0_int8_ptq_pc_info["test_macro_f1"],
            "qat_int8_val_f1": p0_int8_qat_info["val_macro_f1"],
            "qat_int8_test_f1": p0_int8_qat_info["test_macro_f1"],
            "qat_int8_test_acc": p0_int8_qat_info["test_acc"],
            "qat_int8_agree_pct": p0_int8_qat_info["fq_vs_int_val_agree_pct"],
            "weights_h": p0_wh,
        }
    ]
    del p0_model
    gc.collect()

    for tag, ckpt_path in [("P50", args.p50_ckpt), ("P75", args.p75_ckpt)]:
        print(f"\n--- {tag} x INT8 (PTQ per-tensor, PTQ per-channel, QAT INT8 Bit-Exact) ---")
        m_fp, m_obj = _load_cnn_ckpt(ckpt_path, device)
        mk = m_obj["model_kwargs"]
        _, _, m_val = eval_predictions(m_fp, val_loader, device)
        _, _, m_test = eval_predictions(m_fp, test_loader, device)
        print(f"  {tag} FP32 Ref          | Val F1={m_val['macro_f1']:.4f} | Test F1={m_test['macro_f1']:.4f}")

        _, _, ptq_pt_i = run_ptq_point(m_fp, 8, False, train_loader, val_loader, test_loader, device)
        print(f"  {tag} PTQ INT8 (p.-ten) | Val F1={ptq_pt_i['val_macro_f1']:.4f} | Test F1={ptq_pt_i['test_macro_f1']:.4f}")

        _, _, ptq_pc_i = run_ptq_point(m_fp, 8, True, train_loader, val_loader, test_loader, device)
        print(f"  {tag} PTQ INT8 (p.-ch)  | Val F1={ptq_pc_i['val_macro_f1']:.4f} | Test F1={ptq_pc_i['test_macro_f1']:.4f}")

        qm, sim, int_p, qat_i = run_qat_point(
            m_fp, 8, True, train_loader, val_loader, test_loader,
            criterion, device, epochs=args.qat_epochs, lr=args.qat_lr, seed=args.seed,
        )
        print(
            f"  {tag} QAT INT8 (BitEx)  | Val F1={qat_i['val_macro_f1']:.4f} | Test F1={qat_i['test_macro_f1']:.4f} "
            f"| Acc={qat_i['test_acc']*100:.2f}% | FQ<->Int={qat_i['fq_vs_int_val_agree_pct']:.2f}%"
        )

        torch.save(
            {
                "pruning_tag": tag,
                "bits": 8,
                "model_kwargs": mk,
                "qat_info": qat_i,
                "state_dict": qm.cpu().state_dict(),
            },
            os.path.join(args.out_ckpt_dir, f"cnn1d_{tag}_qat_int8.pt"),
        )
        wh_path = os.path.join(args.hls_weights_dir, f"weights_{tag}_int8.h")
        export_weights_header(int_p, wh_path)
        print(f"  Exported Vitis HLS header -> {wh_path}")

        n_params = m_fp.count_parameters()
        combo_rows.append(
            {
                "tag": tag,
                "c1": mk["c1"],
                "c2": mk["c2"],
                "fc_hidden": mk["fc_hidden"],
                "params": n_params,
                "int8_weights_kb": round(n_params / 1024.0, 2),
                "macs": count_cnn1d_macs(mk["in_channels"], mk["c1"], mk["c2"], mk["fc_hidden"]),
                "fp32_val_f1": m_val["macro_f1"],
                "fp32_test_f1": m_test["macro_f1"],
                "ptq_pertensor_test_f1": ptq_pt_i["test_macro_f1"],
                "ptq_perchan_test_f1": ptq_pc_i["test_macro_f1"],
                "qat_int8_val_f1": qat_i["val_macro_f1"],
                "qat_int8_test_f1": qat_i["test_macro_f1"],
                "qat_int8_test_acc": qat_i["test_acc"],
                "qat_int8_agree_pct": qat_i["fq_vs_int_val_agree_pct"],
                "weights_h": wh_path,
            }
        )
        del m_fp, qm, sim
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save JSON, Markdown/LaTeX & 300 DPI plots
    full_json = {
        "fp32_p0": fp32_p0,
        "ptq_pertensor_int8_p0": ptq_pt_int8,
        "bitwidth_study_p0": bit_rows,
        "rounding_ablation_p0_int8": rounding_ablation,
        "pruning_x_qat_int8": combo_rows,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    json_path = os.path.join(args.results_dir, "quantization_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2)

    png_bw = os.path.join(args.results_dir, "bitwidth_ptq_vs_qat.png")
    png_pxq = os.path.join(args.results_dir, "pruning_x_qat_pareto.png")
    md_path = os.path.join(args.results_dir, "quantization_summary.md")
    _plot_bitwidth_study(fp32_p0, ptq_pt_int8, bit_rows, png_bw)
    _plot_pruning_x_qat(combo_rows, png_pxq)
    _write_summary_md(fp32_p0, ptq_pt_int8, bit_rows, rounding_ablation, combo_rows, md_path)

    print("\n" + "=" * 96)
    print(f"ETAP 2.2 QUANTIZATION STUDY COMPLETE IN {time.time() - t_all:.1f}s")
    print("=" * 96)
    print("PART A (P0 Bit-Width Study — Test Macro-F1):")
    print(f"  FP32 Ref: {fp32_p0['test_macro_f1']:.4f}  |  PTQ INT8 (per-tensor): {ptq_pt_int8['test_macro_f1']:.4f}")
    for r in bit_rows:
        print(f"  INT{r['bits']:02d} (per-ch) | PTQ={r['ptq_test_f1']:.4f}  |  QAT (Bit-Exact)={r['qat_test_f1']:.4f}")
    print("\nPART B (Pruning x QAT INT8 — Test Macro-F1):")
    for r in combo_rows:
        print(
            f"  {r['tag']:<4} ({r['int8_weights_kb']:>5.1f} KB, {r['macs']/1e3:>5.1f}k MAC) "
            f"| FP32={r['fp32_test_f1']:.4f} | PTQ(pt)={r['ptq_pertensor_test_f1']:.4f} "
            f"| PTQ(pc)={r['ptq_perchan_test_f1']:.4f} | QAT INT8={r['qat_int8_test_f1']:.4f}"
        )
    print(f"\nSaved -> {md_path}, {png_bw}, {png_pxq}, {json_path}")


if __name__ == "__main__":
    main()
