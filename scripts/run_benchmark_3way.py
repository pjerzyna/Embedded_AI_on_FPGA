"""3-Way LOB Benchmark Runner & Overleaf Report Generator.

Runs under ONE unified leakage-free protocol (H=20, val_ratio=0.15, purge=30,
causal_ema alpha=0.15, train_stride=5, seed=3407):
  1. Feature ablation on NVDA: raw40 vs compact64 vs full96
     - XGBoost (Conifer-ready) + Residual1DCNN (regularized)
     - Plus compact XGBoost (tab_mode='last', 64 features) for minimal Conifer FPGA footprint
  2. Full 5-stock scaling (all5: AAPL, AMZN, MSFT, NVDA, TSLA) on compact64:
     - XGBoost vs regularized Residual1DCNN
  3. Generates publication-ready plots (300 DPI) and Markdown/LaTeX summary in
     `results/benchmark_3way/`.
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

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data import ALL_SYMBOLS
from src.train import train_one_horizon
from src.train_xgb import run_xgb_experiment

OUT_DIR = "results/benchmark_3way"


def _make_xgb_args(symbols, feature_set, tab_mode="last_plus_stats", train_stride=5, run_tag="b3w"):
    return argparse.Namespace(
        data_dir="data",
        cache_dir="cache",
        out_model_dir="checkpoints/xgboost",
        results_dir=OUT_DIR,
        symbols=list(symbols),
        feature_set=feature_set,
        tab_mode=tab_mode,
        window_size=10,
        horizon=20,
        alpha_spread=0.15,
        label_mode="smooth",
        threshold_mode="causal_ema",
        val_ratio=0.15,
        train_stride=train_stride,
        eval_stride=1,
        clip_z=10.0,
        no_cache=False,
        n_estimators=300,
        max_depth=5,
        lr=0.05,
        subsample=0.8,
        colsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_weight=50.0,
        early_stopping=30,
        class_weight="sqrt",
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_jobs=4,
        seed=3407,
        run_tag=run_tag,
    )


def _make_cnn_args(feature_set, train_stride=5, epochs=30, patience=8, run_tag="b3w_reg"):
    return argparse.Namespace(
        data_dir="data",
        cache_dir="cache",
        out_ckpt_dir="checkpoints/benchmark_3way",
        results_dir=OUT_DIR,
        feature_set=feature_set,
        window_size=10,
        alpha_spread=0.15,
        label_mode="smooth",
        threshold_mode="causal_ema",
        val_ratio=0.15,
        warmup_ticks=None,
        train_stride=train_stride,
        clip_z=10.0,
        no_cache=False,
        c1=64,
        c2=128,
        fc_hidden=64,
        dropout=0.3,
        loss="focal",
        focal_gamma=2.0,
        class_weight="sqrt",
        run_tag=run_tag,
        batch_size=512,
        epochs=epochs,
        patience=patience,
        lr=5e-4,
        min_lr=1e-5,
        weight_decay=1e-3,
        num_workers=4,
        seed=3407,
    )


def _plot_ablation(records: List[Dict[str, object]], out_png: str) -> None:
    feat_sets = ["raw40", "compact64", "full96"]
    labels = ["Raw 40\n(raw40)", "Compact 64\n(compact64)", "Full 96\n(full96)"]

    cnn_f1 = []
    xgb_f1 = []
    for fs in feat_sets:
        c = next(r for r in records if r["scope"] == "NVDA" and r["model"] == "Residual1DCNN" and r["feature_set"] == fs)
        x = next(r for r in records if r["scope"] == "NVDA" and r["model"] == "XGBoost (win3x)" and r["feature_set"] == fs)
        cnn_f1.append(c["test_macro_f1"] * 100.0)
        xgb_f1.append(x["test_macro_f1"] * 100.0)

    x_pos = np.arange(len(feat_sets))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    b1 = ax.bar(x_pos - width / 2, cnn_f1, width, label="Residual 1D-CNN (FP32, reg.)", color="#2563EB", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x_pos + width / 2, xgb_f1, width, label="XGBoost (depth=5, Conifer-ready)", color="#059669", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Test Macro-F1 (%) — 2020-01-30", fontsize=10)
    ax.set_title("Ablacja zestawu cech na NVDA (H=20, podział bez wycieku z purge=30)", fontsize=11, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, max(max(cnn_f1), max(xgb_f1)) + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _plot_feature_importance(top_items: List[Dict[str, object]], title: str, out_png: str) -> None:
    top15 = top_items[:15][::-1]
    names = [x["feature"] for x in top15]
    gains = [x["gain"] for x in top15]

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    ax.barh(names, gains, color="#0D9488", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Średni zysk podziału (XGBoost Gain)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _write_summary_md(records: List[Dict[str, object]], top_all5: List[Dict[str, object]], out_md: str) -> None:
    lines = [
        "# Benchmark 3-kierunkowy: XGBoost vs Residual 1D-CNN & Ablacja Cech (`H = 20`)",
        "",
        "**Wspólny protokół bez wycieku danych:**",
        "* Trening + walidacja: `2019-03-27` (chronologicznie 85% / 15%, bufor `purge = 30` ticków, `train_stride = 5`).",
        "* Test (oceniany raz): niezależny dzień `2020-01-30` (`eval_stride = 1`).",
        "* Etykiety: `smooth`, `H = 20`, próg przyczynowy `causal_ema` (`alpha = 0.15`).",
        "* Regularyzacja `Residual1DCNN`: `weight_decay = 1e-3`, `lr = 5e-4`, `class_weight = sqrt`, `FocalLoss (γ=2.0)`.",
        "* `XGBoost` (pod `Conifer`): `max_depth = 5`, `n_estimators <= 300` (early stopping), `class_weight = sqrt`.",
        "",
        "## 1. Wyniki zbiorcze (Markdown)",
        "",
        "| Zakres | Model | Zestaw cech | Wymiar wejścia | Val Macro-F1 | **Test Macro-F1** | Test Acc | F1 Down | F1 Neu | F1 Up |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        lines.append(
            f"| `{r['scope']}` | {r['model']} | `{r['feature_set']}` | `{r['input_shape']}` "
            f"| `{r['val_macro_f1']:.4f}` | **`{r['test_macro_f1']:.4f}`** | `{r['test_acc']*100:.2f}%` "
            f"| `{r['f1_down']:.4f}` | `{r['f1_neu']:.4f}` | `{r['f1_up']:.4f}` |"
        )

    lines.extend([
        "",
        "## 2. Top-10 najważniejszych cech (`XGBoost all5 compact64`, Gain)",
        "",
        "| # | Cecha | Gain |",
        "| :---: | :--- | :---: |",
    ])
    for i, item in enumerate(top_all5[:10], 1):
        lines.append(f"| {i} | `{item['feature']}` | `{item['gain']:.2f}` |")

    lines.extend([
        "",
        "## 3. Gotowa tabela LaTeX do Overleafa (Ablacja + All-5)",
        "",
        "```latex",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Porównanie modeli i ablacja zestawu cech na zbiorze NASDAQ LOB ($H=20$, test 2020-01-30).}",
        "\\label{tab:nasdaq_ablation}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Zakres & Model & Cechy & Val Macro-F1 & Test Macro-F1 & Test Acc (\\%) \\\\",
        "\\midrule",
    ])
    for r in records:
        model_tex = r["model"].replace("_", "\\_")
        fs_tex = r["feature_set"].replace("_", "\\_")
        lines.append(
            f"{r['scope']} & {model_tex} & \\texttt{{{fs_tex}}} & {r['val_macro_f1']:.4f} & "
            f"\\textbf{{{r['test_macro_f1']:.4f}}} & {r['test_acc']*100:.2f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "```",
        "",
        "## 4. Wykresy (300 DPI)",
        "* `ablation_features.png` — ablacja `raw40` vs `compact64` vs `full96` (`NVDA`).",
        "* `xgb_feature_importance.png` — Top-15 cech wg zysku podziału (`all5`, `compact64`).",
    ])

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _extract_row(scope: str, model: str, feature_set: str, input_shape: str, res: Dict[str, object]) -> Dict[str, object]:
    vm = res["val_metrics"]
    tm = res["test_metrics"]
    pc = tm["per_class"]
    return {
        "scope": scope,
        "model": model,
        "feature_set": feature_set,
        "input_shape": input_shape,
        "val_macro_f1": vm["macro_f1"],
        "test_macro_f1": tm["macro_f1"],
        "test_acc": tm["accuracy"],
        "f1_down": pc["Down (-1)"]["f1"],
        "f1_neu": pc["Neutral (0)"]["f1"],
        "f1_up": pc["Up (+1)"]["f1"],
    }


def _load_or_run_xgb(xgb_args) -> Dict[str, object]:
    sym_tag = "all5" if len(xgb_args.symbols) == len(ALL_SYMBOLS) else "_".join(xgb_args.symbols)
    extra_tag = f"_{xgb_args.run_tag}" if xgb_args.run_tag else ""
    run_name = f"xgb_{sym_tag}_{xgb_args.feature_set}_{xgb_args.tab_mode}_H{xgb_args.horizon}{extra_tag}"
    res_path = os.path.join(OUT_DIR, f"{run_name}.json")
    if os.path.exists(res_path):
        print(f"[RESUME] Reusing completed {res_path}")
        with open(res_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_xgb_experiment(xgb_args)


def _load_or_run_cnn(cnn_args, symbols, horizon, device) -> Dict[str, object]:
    sym_tag = "all5" if len(symbols) == len(ALL_SYMBOLS) else "_".join(symbols)
    extra_tag = f"_{cnn_args.run_tag}" if cnn_args.run_tag else ""
    run_name = f"cnn1d_{sym_tag}_{cnn_args.feature_set}_{cnn_args.threshold_mode}_H{horizon}{extra_tag}"
    res_path = os.path.join(OUT_DIR, f"{run_name}.json")
    if os.path.exists(res_path):
        print(f"[RESUME] Reusing completed {res_path}")
        with open(res_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return train_one_horizon(cnn_args, symbols, horizon, device)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records: List[Dict[str, object]] = []

    # ------------------------------------------------------------------
    # PART 1: NVDA Feature Ablation (raw40 vs compact64 vs full96)
    # ------------------------------------------------------------------
    for fs, c_dim in [("raw40", 40), ("compact64", 64), ("full96", 96)]:
        xgb_res = _load_or_run_xgb(_make_xgb_args(["NVDA"], fs, tab_mode="last_plus_stats", train_stride=5))
        records.append(_extract_row("NVDA", "XGBoost (win3x)", fs, f"{3*c_dim}", xgb_res))
        gc.collect()

        cnn_res = _load_or_run_cnn(_make_cnn_args(fs, train_stride=5, epochs=30, patience=8), ("NVDA",), 20, device)
        records.append(_extract_row("NVDA", "Residual1DCNN", fs, f"10x{c_dim}", cnn_res))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compact Conifer-minimal XGBoost (single latest tick: 64 features) on NVDA
    xgb_last_nvda = _load_or_run_xgb(_make_xgb_args(["NVDA"], "compact64", tab_mode="last", train_stride=5))
    records.append(_extract_row("NVDA", "XGBoost (last64)", "compact64", "64", xgb_last_nvda))
    gc.collect()

    # ------------------------------------------------------------------
    # PART 2: All 5 Stocks (all5) on compact64
    # ------------------------------------------------------------------
    xgb_all5 = _load_or_run_xgb(_make_xgb_args(ALL_SYMBOLS, "compact64", tab_mode="last_plus_stats", train_stride=5))
    records.append(_extract_row("all5", "XGBoost (win3x)", "compact64", "192", xgb_all5))
    top_all5 = xgb_all5["top20_features_gain"]
    gc.collect()

    xgb_all5_last = _load_or_run_xgb(_make_xgb_args(ALL_SYMBOLS, "compact64", tab_mode="last", train_stride=5))
    records.append(_extract_row("all5", "XGBoost (last64)", "compact64", "64", xgb_all5_last))
    gc.collect()

    cnn_all5 = _load_or_run_cnn(_make_cnn_args("compact64", train_stride=5, epochs=25, patience=7), ALL_SYMBOLS, 20, device)
    records.append(_extract_row("all5", "Residual1DCNN", "compact64", "10x64", cnn_all5))
    gc.collect()

    # ------------------------------------------------------------------
    # PART 3: Save JSON, Markdown/LaTeX summary & 300 DPI Overleaf plots
    # ------------------------------------------------------------------
    with open(os.path.join(OUT_DIR, "benchmark_records.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    _plot_ablation(records, os.path.join(OUT_DIR, "ablation_features.png"))
    _plot_feature_importance(
        top_all5,
        "Top-15 cech XGBoost (all5, compact64, H=20)",
        os.path.join(OUT_DIR, "xgb_feature_importance.png"),
    )
    _write_summary_md(records, top_all5, os.path.join(OUT_DIR, "benchmark_summary.md"))

    print("\n" + "=" * 88)
    print(f"3-WAY BENCHMARK FINISHED IN {time.time() - t0:.1f}s")
    print("=" * 88)
    for r in records:
        print(
            f"{r['scope']:<5} | {r['model']:<17} | {r['feature_set']:<9} "
            f"| Val F1={r['val_macro_f1']:.4f} | Test F1={r['test_macro_f1']:.4f} | Acc={r['test_acc']*100:.2f}%"
        )


if __name__ == "__main__":
    main()
