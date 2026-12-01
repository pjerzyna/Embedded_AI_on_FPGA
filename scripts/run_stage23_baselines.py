"""Etap 2.3: Cross-Architecture & FPGA Toolchain Comparison on Identical Split.

Trains and evaluates under the EXACT same leakage-free split (all5, compact64, H=20,
val_ratio=0.15, purge=30, causal_rolling W=5000, held-out 2020-01-30 test day):
  1. CompactMLP (last64: 64->128->64->32->3, 19.3k params) — hls4ml target
  2. CompactMLP (win640: 640->128->64->3, 90.6k params)    — hls4ml target (matches S. Liu MLP ablation)
  3. XGBoost-Conifer-S (last64, 30 rounds = 90 trees, depth=4)     — Conifer minimal FPGA target
  4. XGBoost-Conifer-M (win3x=192, 50 rounds = 150 trees, depth=4) — Conifer balanced FPGA target

Combines all models (Vitis HLS Residual1DCNN P0/P50/P75 QAT INT8, hls4ml MLPs,
Conifer XGBoost variants, and heavyweight GPU LOBDeepGatedNet) into a master
comparison table (Markdown + LaTeX) and 300 DPI Overleaf Pareto plot in `results/stage23/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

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
from src.metrics import format_metrics_summary
from src.models import CompactMLP, FocalLoss
from src.train import evaluate, seed_everything
from src.train_xgb import run_xgb_experiment

OUT_DIR = "results/stage23"


def train_mlp_variant(
    tag: str,
    input_mode: str,
    hidden_dims: tuple[int, ...],
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 18,
    patience: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    seed: int = 3407,
) -> Dict[str, object]:
    seed_everything(seed)
    t0 = time.time()
    model = CompactMLP(
        in_channels=64,
        window_size=10,
        input_mode=input_mode,
        hidden_dims=hidden_dims,
        num_classes=3,
        dropout=0.2,
    ).to(device)
    n_params = model.count_parameters()
    n_macs = model.count_macs()
    print("=" * 88)
    print(f"RUN: {tag} | mode={input_mode} | hidden={hidden_dims} | params={n_params:,} | MAC={n_macs:,}")
    print("=" * 88)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            bs = y.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, val_m = evaluate(model, val_loader, criterion, device)
        vf1 = val_m["macro_f1"]
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            mark = " *BEST*"
        else:
            no_imp += 1
            mark = ""
        print(
            f"  Ep {ep:02d}/{epochs:02d} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_F1={vf1:.4f} | val_acc={val_m['accuracy']*100:.2f}% | {time.time()-ep_t0:.1f}s{mark}"
        )
        if no_imp >= patience:
            print(f"  Early stopping at epoch {ep} (best={best_ep}, val_F1={best_val_f1:.4f})")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    _, val_best_m = evaluate(model, val_loader, criterion, device)
    _, test_m = evaluate(model, test_loader, criterion, device)
    print(format_metrics_summary(f"VAL  {tag}", val_best_m))
    print(format_metrics_summary(f"TEST {tag}", test_m))

    os.makedirs("checkpoints/mlp_hls4ml", exist_ok=True)
    ckpt_path = os.path.join("checkpoints/mlp_hls4ml", f"{tag}.pt")
    onnx_path = os.path.join("checkpoints/mlp_hls4ml", f"{tag}.onnx")
    torch.save(
        {
            "arch": "CompactMLP",
            "tag": tag,
            "model_kwargs": {
                "in_channels": 64,
                "window_size": 10,
                "input_mode": input_mode,
                "hidden_dims": hidden_dims,
                "num_classes": 3,
                "dropout": 0.2,
            },
            "params": n_params,
            "macs": n_macs,
            "best_epoch": best_ep,
            "val_metrics": val_best_m,
            "test_metrics": test_m,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    # Export clean ONNX (ready for hls4ml / ONNXRuntime CPU benchmark on Kria ARM PS)
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 10, 64)
    torch.onnx.export(
        model_cpu,
        dummy,
        onnx_path,
        input_names=["lob_window"],
        output_names=["logits"],
        opset_version=13,
    )
    print(f"Saved PyTorch -> {ckpt_path} | ONNX (hls4ml/ARM) -> {onnx_path}\n")

    return {
        "tag": tag,
        "toolchain": "hls4ml",
        "arch": f"MLP ({input_mode}, {'-'.join(map(str, hidden_dims))})",
        "params": n_params,
        "int8_kb": round(n_params / 1024.0, 2),
        "macs": n_macs,
        "best_epoch": best_ep,
        "val_macro_f1": val_best_m["macro_f1"],
        "test_macro_f1": test_m["macro_f1"],
        "test_acc": test_m["accuracy"],
        "test_per_class": test_m["per_class"],
        "checkpoint": ckpt_path,
        "onnx": onnx_path,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _count_xgb_nodes(json_path: str) -> tuple[int, int]:
    with open(json_path, "r", encoding="utf-8") as f:
        jm = json.load(f)
    trees = jm.get("learner", {}).get("gradient_booster", {}).get("model", {}).get("trees", [])
    n_nodes = sum(len(t.get("left_children", [])) for t in trees)
    return len(trees), n_nodes


def _plot_toolchain_comparison(master_rows: List[Dict[str, object]], out_png: str) -> None:
    # Filter models with valid cross-day 2020 test metrics
    labels = [r["short_name"] for r in master_rows]
    test_f1 = [r["test_macro_f1"] * 100.0 for r in master_rows]
    val_f1 = [r["val_macro_f1"] * 100.0 for r in master_rows]

    color_map = {
        "Vitis HLS (INT8 QAT)": "#059669",
        "hls4ml (MLP)": "#2563EB",
        "Conifer (XGBoost)": "#D97706",
        "GPU Baseline (No-Leak)": "#6B7280",
    }
    colors = [color_map.get(r["family"], "#4B5563") for r in master_rows]

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)
    bars = ax.barh(y, test_f1, height=0.62, color=colors, edgecolor="black", linewidth=0.6)

    for bar, r in zip(bars, master_rows):
        w = bar.get_width()
        ax.annotate(
            f"{w:.2f}%  ({r['footprint_label']})",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Test Macro-F1 (%) — 2020-01-30 (bez wycieku danych)", fontsize=10)
    ax.set_title("Porównanie architektur i narzędzi FPGA na Kria KV260 (all5, compact64, H=20)", fontsize=10.8, fontweight="bold")
    ax.set_xlim(0, max(test_f1) + 18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Custom legend by family
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="black", label=k) for k, c in color_map.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=8.2, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _write_master_md(master_rows: List[Dict[str, object]], out_md: str) -> None:
    lines = [
        "# Etap 2.3 — Zbiorcze porównanie architektur i narzędzi FPGA (`Kria KV260`)",
        "",
        "**Wspólny protokół bez wycieku:** `all5` (`AAPL, AMZN, MSFT, NVDA, TSLA`), `compact64`, `H = 20`, `causal_rolling (W = 5000)`, train/val `2019-03-27` (85/15, `purge = 30`), test `2020-01-30` (3 366 456 próbek).  ",
        "*(Wyjątek: `LOBDeepGatedNet` z kolumny referencyjnej trenowany był w protokole 70/15/15 per sesja bez ważenia klas, po naprawie przecieku `m_past`.)*",
        "",
        "## 1. Zbiorcza tabela porównawcza (Vitis HLS vs `hls4ml` vs `Conifer`)",
        "",
        "| Model | Narzędzie FPGA | Struktura / Rozmiar | Koszt (MAC / węzły) | Val Macro-F1 | **Test Macro-F1** | Test Acc | Zmieści się na **Kria KV260**? |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in master_rows:
        lines.append(
            f"| **{r['short_name']}** | `{r['toolchain']}` | {r['footprint_label']} | {r['compute_label']} "
            f"| `{r['val_macro_f1']:.4f}` | **`{r['test_macro_f1']:.4f}`** | `{r['test_acc']*100:.2f}%` | {r['kv260_fit']} |"
        )

    lines.extend([
        "",
        "## 2. Gotowa tabela LaTeX do Overleafa (Porównanie narzędzi i modeli)",
        "",
        "```latex",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Porównanie architektur i narzędzi syntezy FPGA pod platformę Kria KV260 (\\texttt{all5}, \\texttt{compact64}, $H=20$, test 2020-01-30).}",
        "\\label{tab:toolchain_comparison}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Model & Narzędzie & Rozmiar & Koszt & Val F1 & Test F1 \\\\",
        "\\midrule",
    ])
    for r in master_rows:
        name_tex = r["short_name"].replace("_", "\\_")
        tool_tex = r["toolchain"].replace("_", "\\_")
        fp_tex = r["footprint_label"].replace("~", "$\\sim$")
        comp_tex = r["compute_label"].replace("~", "$\\sim$")
        lines.append(
            f"{name_tex} & \\texttt{{{tool_tex}}} & {fp_tex} & {comp_tex} & "
            f"{r['val_macro_f1']:.4f} & \\textbf{{{r['test_macro_f1']:.4f}}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "```",
        "",
        "## 3. Wykres (300 DPI)",
        "* `toolchain_comparison.png` — porównanie Test Macro-F1 oraz rozmiaru modeli dla Vitis HLS, `hls4ml` i `Conifer`.",
    ])

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    t_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load dataset once for both MLP variants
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
        train_stride=5,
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
        batch_size=512,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    y_tr_active = bundle["train_ds"].labels[bundle["train_ds"].anchors]
    counts = np.bincount(y_tr_active, minlength=3).astype(np.float64)
    inv = np.sqrt(counts.sum() / (3.0 * np.maximum(counts, 1.0)))
    inv = inv / inv.mean()
    cw = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=2.0, weight=cw).to(device)

    # 2. Train both hls4ml-ready MLP baselines
    mlp_last = train_mlp_variant(
        "mlp_all5_last64_H20_roll5k", "last", (128, 64, 32),
        train_loader, val_loader, test_loader, criterion, device,
    )
    mlp_win = train_mlp_variant(
        "mlp_all5_win640_H20_roll5k", "flatten", (128, 64),
        train_loader, val_loader, test_loader, criterion, device,
    )

    # Free PyTorch dataset RAM before XGBoost Conifer runs
    del bundle, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Train compact Conifer-ready XGBoost variants
    def _xgb_ns(tab_mode: str, n_est: int, max_depth: int, tag: str):
        return argparse.Namespace(
            data_dir="data",
            cache_dir="cache",
            out_model_dir="checkpoints/xgboost",
            results_dir=OUT_DIR,
            symbols=list(ALL_SYMBOLS),
            feature_set="compact64",
            tab_mode=tab_mode,
            window_size=10,
            horizon=20,
            alpha_spread=0.15,
            label_mode="smooth",
            threshold_mode="causal_ema",
            val_ratio=0.15,
            train_stride=5,
            eval_stride=1,
            norm_mode="causal_rolling",
            norm_window=5000,
            clip_z=10.0,
            no_cache=False,
            n_estimators=n_est,
            max_depth=max_depth,
            lr=0.10,
            subsample=0.8,
            colsample=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            min_child_weight=50.0,
            early_stopping=20,
            class_weight="sqrt",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_jobs=4,
            seed=3407,
            run_tag=tag,
        )

    xgb_s = run_xgb_experiment(_xgb_ns("last", n_est=30, max_depth=4, tag="conifer_S"))
    s_trees, s_nodes = _count_xgb_nodes(xgb_s["model_path"])
    gc.collect()

    xgb_m = run_xgb_experiment(_xgb_ns("last_plus_stats", n_est=50, max_depth=4, tag="conifer_M"))
    m_trees, m_nodes = _count_xgb_nodes(xgb_m["model_path"])
    gc.collect()

    # 4. Load Etap 2.2 QAT INT8 results & full XGBoost result to assemble Master Comparison
    with open("results/quantization/quantization_results.json", "r", encoding="utf-8") as f:
        q_res = json.load(f)
    with open("results/causal_norm/xgb_all5_compact64_last_plus_stats_H20_roll5k.json", "r", encoding="utf-8") as f:
        xgb_full = json.load(f)
    f_trees, f_nodes = _count_xgb_nodes(xgb_full["model_path"])

    q_by_tag = {r["tag"]: r for r in q_res["pruning_x_qat_int8"]}

    master_rows = [
        {
            "short_name": "Residual1DCNN P0 (QAT INT8)",
            "family": "Vitis HLS (INT8 QAT)",
            "toolchain": "Vitis HLS",
            "footprint_label": f"{q_by_tag['P0']['int8_weights_kb']:.1f} KB INT8",
            "compute_label": f"{q_by_tag['P0']['macs']/1e3:.1f}k MAC",
            "val_macro_f1": q_by_tag["P0"]["qat_int8_val_f1"],
            "test_macro_f1": q_by_tag["P0"]["qat_int8_test_f1"],
            "test_acc": q_by_tag["P0"]["qat_int8_test_acc"],
            "kv260_fit": "TAK (LO-Arch)",
        },
        {
            "short_name": "Residual1DCNN P50 (QAT INT8)",
            "family": "Vitis HLS (INT8 QAT)",
            "toolchain": "Vitis HLS",
            "footprint_label": f"{q_by_tag['P50']['int8_weights_kb']:.1f} KB INT8",
            "compute_label": f"{q_by_tag['P50']['macs']/1e3:.1f}k MAC",
            "val_macro_f1": q_by_tag["P50"]["qat_int8_val_f1"],
            "test_macro_f1": q_by_tag["P50"]["qat_int8_test_f1"],
            "test_acc": q_by_tag["P50"]["qat_int8_test_acc"],
            "kv260_fit": "TAK (LO-Arch, -70% MAC)",
        },
        {
            "short_name": "Residual1DCNN P75 (QAT INT8)",
            "family": "Vitis HLS (INT8 QAT)",
            "toolchain": "Vitis HLS",
            "footprint_label": f"{q_by_tag['P75']['int8_weights_kb']:.1f} KB INT8",
            "compute_label": f"{q_by_tag['P75']['macs']/1e3:.1f}k MAC",
            "val_macro_f1": q_by_tag["P75"]["qat_int8_val_f1"],
            "test_macro_f1": q_by_tag["P75"]["qat_int8_test_f1"],
            "test_acc": q_by_tag["P75"]["qat_int8_test_acc"],
            "kv260_fit": "TAK (ultra-lekki, -90% MAC)",
        },
        {
            "short_name": "CompactMLP (win640, FP32)",
            "family": "hls4ml (MLP)",
            "toolchain": "hls4ml",
            "footprint_label": f"{mlp_win['int8_kb']:.1f} KB (INT8)",
            "compute_label": f"{mlp_win['macs']/1e3:.1f}k MAC",
            "val_macro_f1": mlp_win["val_macro_f1"],
            "test_macro_f1": mlp_win["test_macro_f1"],
            "test_acc": mlp_win["test_acc"],
            "kv260_fit": "TAK (reuse factor)",
        },
        {
            "short_name": "CompactMLP (last64, FP32)",
            "family": "hls4ml (MLP)",
            "toolchain": "hls4ml",
            "footprint_label": f"{mlp_last['int8_kb']:.1f} KB (INT8)",
            "compute_label": f"{mlp_last['macs']/1e3:.1f}k MAC",
            "val_macro_f1": mlp_last["val_macro_f1"],
            "test_macro_f1": mlp_last["test_macro_f1"],
            "test_acc": mlp_last["test_acc"],
            "kv260_fit": "TAK (niski koszt)",
        },
        {
            "short_name": "XGBoost Full (900 drzew, d=5)",
            "family": "Conifer (XGBoost)",
            "toolchain": "Conifer",
            "footprint_label": f"{f_trees} drzew",
            "compute_label": f"{f_nodes:,} węzłów",
            "val_macro_f1": xgb_full["val_metrics"]["macro_f1"],
            "test_macro_f1": xgb_full["test_metrics"]["macro_f1"],
            "test_acc": xgb_full["test_metrics"]["accuracy"],
            "kv260_fit": "NIE (>100% LUT)",
        },
        {
            "short_name": "XGBoost Conifer-M (150 drzew, d=4)",
            "family": "Conifer (XGBoost)",
            "toolchain": "Conifer",
            "footprint_label": f"{m_trees} drzew",
            "compute_label": f"{m_nodes:,} węzłów",
            "val_macro_f1": xgb_m["val_metrics"]["macro_f1"],
            "test_macro_f1": xgb_m["test_metrics"]["macro_f1"],
            "test_acc": xgb_m["test_metrics"]["accuracy"],
            "kv260_fit": "TAK (Conifer LUT)",
        },
        {
            "short_name": "XGBoost Conifer-S (90 drzew, d=4)",
            "family": "Conifer (XGBoost)",
            "toolchain": "Conifer",
            "footprint_label": f"{s_trees} drzew",
            "compute_label": f"{s_nodes:,} węzłów",
            "val_macro_f1": xgb_s["val_metrics"]["macro_f1"],
            "test_macro_f1": xgb_s["test_metrics"]["macro_f1"],
            "test_acc": xgb_s["test_metrics"]["accuracy"],
            "kv260_fit": "TAK (ultra-lekki LUT)",
        },
        {
            "short_name": "LOBDeepGatedNet (no-leak, in-day)",
            "family": "GPU Baseline (No-Leak)",
            "toolchain": "GPU / PyTorch",
            "footprint_label": "2.17 MB (INT8)",
            "compute_label": "2,261k MAC",
            "val_macro_f1": 0.4219,
            "test_macro_f1": 0.4274,
            "test_acc": 0.6522,
            "kv260_fit": "NIE (>BRAM36, SiLU/SE)",
        },
    ]

    with open(os.path.join(OUT_DIR, "stage23_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "mlp_last64": mlp_last,
                "mlp_win640": mlp_win,
                "xgb_conifer_S": xgb_s,
                "xgb_conifer_M": xgb_m,
                "master_comparison": master_rows,
                "elapsed_sec": round(time.time() - t_all, 1),
            },
            f,
            indent=2,
        )

    png_path = os.path.join(OUT_DIR, "toolchain_comparison.png")
    md_path = os.path.join(OUT_DIR, "stage23_summary.md")
    _plot_toolchain_comparison(master_rows, png_path)
    _write_master_md(master_rows, md_path)

    print("\n" + "=" * 96)
    print(f"ETAP 2.3 COMPLETE IN {time.time() - t_all:.1f}s")
    print("=" * 96)
    for r in master_rows:
        print(
            f"{r['short_name']:<36} | {r['toolchain']:<13} | {r['footprint_label']:<14} "
            f"| Val={r['val_macro_f1']:.4f} | Test={r['test_macro_f1']:.4f} | Acc={r['test_acc']*100:.2f}%"
        )
    print(f"\nSaved -> {md_path}, {png_path}")


if __name__ == "__main__":
    main()
