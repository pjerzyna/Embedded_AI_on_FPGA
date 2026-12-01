"""Etap 2.1: Structured Channel Pruning Sweep (P0 / P25 / P50 / P75 / P87) on Residual1DCNN.

Starts from the clean FP32 baseline (`cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`),
physically prunes channels (keeping all widths divisible by 8/16 for Vitis HLS on Kria KV260),
measures zero-shot post-pruning Val Macro-F1, runs FP32 recovery fine-tuning, evaluates ONCE
on the held-out 2020-01-30 test day, and generates publication-ready plots & LaTeX tables
in `results/pruning/`.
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
from src.metrics import format_metrics_summary
from src.models import FocalLoss, Residual1DCNN
from src.pruning import count_cnn1d_macs, prune_residual_1dcnn
from src.train import evaluate, seed_everything

# Hardware-aligned channel configurations (all divisible by 8; P0/P25/P50/P75 divisible by 16!)
PRUNE_CONFIGS: List[Tuple[str, int, int, int]] = [
    ("P0", 64, 128, 64),   # 0% channel pruning (Baseline)
    ("P25", 48, 96, 48),   # 25% channels removed (-36% params, -40% MAC)
    ("P50", 32, 64, 32),   # 50% channels removed (-63% params, -69% MAC)
    ("P75", 16, 32, 16),   # 75% channels removed (-85% params, -88% MAC)
    ("P87", 8, 16, 8),     # 87.5% channels removed (-95% params, -96% MAC)
]


def _plot_pruning_curve(records: List[Dict[str, object]], out_png: str) -> None:
    tags = [r["tag"] for r in records]
    param_red = [r["param_reduction_pct"] for r in records]
    macs_k = [r["macs"] / 1e3 for r in records]
    val_f1 = [r["val_macro_f1"] * 100.0 for r in records]
    test_f1 = [r["test_macro_f1"] * 100.0 for r in records]
    zs_val = [r["zero_shot_val_f1"] * 100.0 for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    # Panel A: Macro-F1 vs Parameter Reduction (%)
    ax1.plot(param_red, val_f1, "o-", color="#2563EB", linewidth=2.2, markersize=7, label="Val Macro-F1 (po fine-tuningu)")
    ax1.plot(param_red, test_f1, "s-", color="#059669", linewidth=2.2, markersize=7, label="Test Macro-F1 (2020-01-30, po FT)")
    ax1.plot(param_red, zs_val, "^--", color="#9CA3AF", linewidth=1.4, markersize=6, label="Val Macro-F1 (zero-shot przed FT)")

    for x, y_v, y_t, tag in zip(param_red, val_f1, test_f1, tags):
        ax1.annotate(f"{tag}\n{y_v:.2f}%", (x, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1D4ED8")
        ax1.annotate(f"{y_t:.2f}%", (x, y_t), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, fontweight="bold", color="#047857")

    ax1.set_xlabel("Redukcja liczby parametrów (%)", fontsize=10)
    ax1.set_ylabel("Macro-F1 (%)", fontsize=10)
    ax1.set_title("Structured Channel Pruning: Macro-F1 vs Redukcja wag", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(-5, 102)
    ax1.set_ylim(min(min(zs_val), min(test_f1)) - 6, max(val_f1) + 7)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.2, loc="lower left")

    # Panel B: Pareto — Test Macro-F1 vs MACs (kMAC/inferencję)
    ax2.plot(macs_k, test_f1, "s-", color="#059669", linewidth=2.2, markersize=7, label="Test Macro-F1 (2020-01-30)")
    ax2.plot(macs_k, val_f1, "o--", color="#2563EB", linewidth=1.6, markersize=6, alpha=0.8, label="Val Macro-F1 (2019-03-27)")
    for x, y_t, tag, kb in zip(macs_k, test_f1, tags, [r["int8_weights_kb"] for r in records]):
        ax2.annotate(
            f"{tag} ({kb:.0f} KB)\n{y_t:.2f}%",
            (x, y_t),
            textcoords="offset points",
            xytext=(0, -22 if tag != "P87" else 8),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#047857",
        )

    ax2.set_xlabel("Koszt obliczeniowy (tys. MAC / pojedynczą inferencję)", fontsize=10)
    ax2.set_ylabel("Macro-F1 (%)", fontsize=10)
    ax2.set_title("Krzywa Pareto: Jakość vs Koszt obliczeniowy (Kria KV260)", fontsize=10.5, fontweight="bold")
    ax2.invert_xaxis()  # mniejszy koszt (bardziej skompresowany) po prawej
    ax2.set_ylim(min(test_f1) - 6, max(val_f1) + 6)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _write_summary_md(records: List[Dict[str, object]], out_md: str) -> None:
    base_test = records[0]["test_macro_f1"]
    base_val = records[0]["val_macro_f1"]

    lines = [
        "# Etap 2.1 — Hardware-Aware Structured Channel Pruning (`Residual1DCNN`)",
        "",
        "**Model bazowy (`P0`):** `checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`  ",
        "**Dane:** `all5`, `compact64` (`10×64`), `H = 20`, `causal_rolling (W = 5000)`, test `2020-01-30` (3 366 456 próbek).  ",
        "**Metoda:** sprzężony pruning kanałów (`coupled residual pruning`) wg normy $L_1$ filtrów po złożeniu z BatchNorm + fine-tuning FP32. Wszystkie szerokości warstw zachowują podzielność przez 8/16 pod Vitis HLS na **Kria KV260 (`XCK26`)**.",
        "",
        "## 1. Wyniki zbiorcze (Markdown)",
        "",
        "| Wariant | Kanały (`c1/c2/fc`) | Parametry | Redukcja wag | Szac. INT8 | MAC / inf. | Redukcja MAC | Zero-shot Val F1 | Val F1 (po FT) | **Test F1 (po FT)** | $\\Delta$ Test F1 | Test Acc |",
        "| :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        d_test = (r["test_macro_f1"] - base_test) * 100.0
        d_str = "ref." if r["tag"] == "P0" else f"`{d_test:+.2f}` pkt"
        lines.append(
            f"| **`{r['tag']}`** | `{r['c1']}/{r['c2']}/{r['fc_hidden']}` | `{r['params']:,}` | `-{r['param_reduction_pct']:.1f}%` "
            f"| `{r['int8_weights_kb']:.1f} KB` | `{r['macs']:,}` | `-{r['mac_reduction_pct']:.1f}%` "
            f"| `{r['zero_shot_val_f1']:.4f}` | `{r['val_macro_f1']:.4f}` | **`{r['test_macro_f1']:.4f}`** "
            f"| {d_str} | `{r['test_acc']*100:.2f}%` |"
        )

    lines.extend([
        "",
        "## 2. Gotowa tabela LaTeX do Overleafa",
        "",
        "```latex",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Structured Channel Pruning sieci Residual 1D-CNN (\\texttt{all5}, \\texttt{compact64}, $H=20$, test 2020-01-30).}",
        "\\label{tab:structured_pruning}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Wariant & Kanały & Parametry & Redukcja & INT8 (KB) & kMAC & Val F1 & Test F1 \\\\",
        "\\midrule",
    ])
    for r in records:
        lines.append(
            f"\\texttt{{{r['tag']}}} & {r['c1']}/{r['c2']}/{r['fc_hidden']} & {r['params']:,} & "
            f"$-{r['param_reduction_pct']:.1f}\\%$ & {r['int8_weights_kb']:.1f} & {r['macs']/1e3:.1f} & "
            f"{r['val_macro_f1']:.4f} & \\textbf{{{r['test_macro_f1']:.4f}}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "```",
        "",
        "## 3. Wykres (300 DPI)",
        "* `pruning_curve.png` — krzywa spadku Macro-F1 vs redukcja parametrów oraz krzywa Pareto (Macro-F1 vs kMAC).",
    ])
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Structured Channel Pruning Sweep for Residual1DCNN")
    p.add_argument(
        "--base-ckpt",
        type=str,
        default="checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt",
    )
    p.add_argument("--out-ckpt-dir", type=str, default="checkpoints/pruned")
    p.add_argument("--results-dir", type=str, default="results/pruning")
    p.add_argument("--ft-epochs", type=int, default=12)
    p.add_argument("--ft-patience", type=int, default=5)
    p.add_argument("--ft-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--train-stride", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    args = p.parse_args()

    t_all = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Load baseline checkpoint
    base_obj = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    mk = base_obj["model_kwargs"]
    base_model = Residual1DCNN(**mk).to(device)
    base_model.load_state_dict(base_obj["state_dict"])
    base_model.eval()

    # Load exact same dataset split ONCE for all pruning points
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

    # Identical sqrt class weights + FocalLoss (gamma=2.0) as FP32 baseline
    y_tr_active = bundle["train_ds"].labels[bundle["train_ds"].anchors]
    counts = np.bincount(y_tr_active, minlength=3).astype(np.float64)
    inv = np.sqrt(counts.sum() / (3.0 * np.maximum(counts, 1.0)))
    inv = inv / inv.mean()
    cw = torch.tensor(inv, dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=2.0, weight=cw).to(device)

    records: List[Dict[str, object]] = []

    for tag, c1, c2, fc_h in PRUNE_CONFIGS:
        print("=" * 88)
        print(f"PRUNING POINT: {tag}  |  channels=(c1={c1}, c2={c2}, fc={fc_h})")
        print("=" * 88)

        if tag == "P0":
            # Evaluate baseline directly (no pruning, no extra fine-tuning)
            _, val_m = evaluate(base_model, val_loader, criterion, device)
            _, test_m = evaluate(base_model, test_loader, criterion, device)
            n_params = base_model.count_parameters()
            n_macs = count_cnn1d_macs(mk["in_channels"], c1, c2, fc_h)
            rec = {
                "tag": tag,
                "c1": c1,
                "c2": c2,
                "fc_hidden": fc_h,
                "params": n_params,
                "param_reduction_pct": 0.0,
                "int8_weights_kb": round(n_params / 1024.0, 2),
                "macs": n_macs,
                "mac_reduction_pct": 0.0,
                "zero_shot_val_f1": val_m["macro_f1"],
                "val_macro_f1": val_m["macro_f1"],
                "val_acc": val_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "test_acc": test_m["accuracy"],
                "test_per_class": test_m["per_class"],
                "best_ft_epoch": 0,
                "checkpoint": args.base_ckpt,
            }
            print(format_metrics_summary(f"VAL  {tag}", val_m))
            print(format_metrics_summary(f"TEST {tag}", test_m))
            records.append(rec)
            continue

        # 1. Physically prune channels from base_model
        seed_everything(args.seed)
        pruned_model, pinfo = prune_residual_1dcnn(base_model, c1, c2, fc_h)
        _, zs_val_m = evaluate(pruned_model, val_loader, criterion, device)
        print(
            f"Pruned -> params={pinfo['params']:,} (-{pinfo['param_reduction_pct']:.1f}%), "
            f"MACs={pinfo['macs']:,} (-{pinfo['mac_reduction_pct']:.1f}%), "
            f"INT8~{pinfo['int8_weights_kb']:.1f} KB"
        )
        print(f"  Zero-shot (before FT) Val Macro-F1 = {zs_val_m['macro_f1']:.4f} (Acc={zs_val_m['accuracy']*100:.2f}%)")

        # 2. Recovery fine-tuning (FP32)
        optimizer = torch.optim.Adam(pruned_model.parameters(), lr=args.ft_lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.ft_epochs, eta_min=1e-5)

        best_val_f1 = -1.0
        best_ep = 0
        best_state = None
        no_imp = 0

        for ep in range(1, args.ft_epochs + 1):
            t_ep = time.time()
            pruned_model.train()
            tr_loss_sum = 0.0
            tr_n = 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(pruned_model(x), y)
                loss.backward()
                optimizer.step()
                bs = y.size(0)
                tr_loss_sum += float(loss.item()) * bs
                tr_n += bs

            scheduler.step()
            tr_loss = tr_loss_sum / max(tr_n, 1)
            val_loss, val_m = evaluate(pruned_model, val_loader, criterion, device)
            vf1 = val_m["macro_f1"]
            lr_now = optimizer.param_groups[0]["lr"]
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in pruned_model.state_dict().items()}
                no_imp = 0
                mark = " *BEST*"
            else:
                no_imp += 1
                mark = ""
            print(
                f"  FT Ep {ep:02d}/{args.ft_epochs:02d} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
                f"| val_F1={vf1:.4f} | val_acc={val_m['accuracy']*100:.2f}% | lr={lr_now:.1e} | {time.time()-t_ep:.1f}s{mark}"
            )
            if no_imp >= args.ft_patience:
                print(f"  Early stopping at FT epoch {ep} (best={best_ep}, val_F1={best_val_f1:.4f})")
                break

        # 3. Restore best FT weights and evaluate ONCE on 2020-01-30 test day
        assert best_state is not None
        pruned_model.load_state_dict(best_state)
        _, val_best_m = evaluate(pruned_model, val_loader, criterion, device)
        _, test_m = evaluate(pruned_model, test_loader, criterion, device)
        print(format_metrics_summary(f"VAL  {tag} (after FT)", val_best_m))
        print(format_metrics_summary(f"TEST {tag} (after FT)", test_m))

        ckpt_path = os.path.join(args.out_ckpt_dir, f"cnn1d_all5_compact64_H20_roll5k_{tag}.pt")
        torch.save(
            {
                "arch": "Residual1DCNN",
                "pruning_tag": tag,
                "model_kwargs": {
                    "in_channels": mk["in_channels"],
                    "c1": c1,
                    "c2": c2,
                    "fc_hidden": fc_h,
                    "dropout": mk["dropout"],
                },
                "pruning_info": pinfo,
                "data_config": bundle["split_summary"],
                "feature_names": bundle["feature_names"],
                "best_ft_epoch": best_ep,
                "zero_shot_val_metrics": zs_val_m,
                "val_metrics": val_best_m,
                "test_metrics": test_m,
                "state_dict": best_state,
            },
            ckpt_path,
        )

        records.append(
            {
                "tag": tag,
                **pinfo,
                "zero_shot_val_f1": zs_val_m["macro_f1"],
                "val_macro_f1": val_best_m["macro_f1"],
                "val_acc": val_best_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "test_acc": test_m["accuracy"],
                "test_per_class": test_m["per_class"],
                "best_ft_epoch": best_ep,
                "checkpoint": ckpt_path,
            }
        )
        del pruned_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save JSON, Markdown/LaTeX summary & 300 DPI plot
    json_path = os.path.join(args.results_dir, "pruning_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    png_path = os.path.join(args.results_dir, "pruning_curve.png")
    _plot_pruning_curve(records, png_path)

    md_path = os.path.join(args.results_dir, "pruning_summary.md")
    _write_summary_md(records, md_path)

    print("\n" + "=" * 96)
    print(f"STRUCTURED PRUNING SWEEP COMPLETE IN {time.time() - t_all:.1f}s")
    print("=" * 96)
    for r in records:
        print(
            f"{r['tag']:<4} ({r['c1']:>2}/{r['c2']:>3}/{r['fc_hidden']:>2}) | params={r['params']:>6,} (-{r['param_reduction_pct']:>4.1f}%) "
            f"| MAC={r['macs']/1e3:>5.1f}k (-{r['mac_reduction_pct']:>4.1f}%) "
            f"| ZS_Val={r['zero_shot_val_f1']:.4f} | Val={r['val_macro_f1']:.4f} | Test={r['test_macro_f1']:.4f} | Acc={r['test_acc']*100:.2f}%"
        )
    print(f"\nSaved -> {md_path}, {png_path}, {json_path}")


if __name__ == "__main__":
    main()
