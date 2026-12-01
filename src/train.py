"""Train and evaluate the Residual 1D-CNN baseline across horizons (e.g. H=20 vs H=100).

Usage examples:
  # Fast comparison H=20 vs H=100 on NVDA:
  python -m src.train --symbols NVDA --horizons 20 100

  # Full 5-stock run for H=100:
  python -m src.train --symbols all --horizons 100

  # Raw40 vs Full96 ablation on NVDA:
  python -m src.train --symbols NVDA --horizons 100 --feature-set raw40
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import ALL_SYMBOLS, DataConfig, build_datasets, make_dataloaders
from .metrics import compute_classification_metrics, format_metrics_summary
from .models import FocalLoss, Residual1DCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, object]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return total_loss / max(total_n, 1), metrics


def train_one_horizon(
    args: argparse.Namespace,
    symbols: Tuple[str, ...],
    horizon: int,
    device: torch.device,
) -> Dict[str, object]:
    seed_everything(args.seed)
    t_start = time.time()

    sym_tag = "all5" if len(symbols) == len(ALL_SYMBOLS) else "_".join(symbols)
    extra_tag = f"_{args.run_tag}" if args.run_tag else ""
    run_name = f"cnn1d_{sym_tag}_{args.feature_set}_{args.threshold_mode}_H{horizon}{extra_tag}"
    print("=" * 80)
    print(f"RUN: {run_name}  |  device={device}  |  seed={args.seed}")
    print("=" * 80)

    data_cfg = DataConfig(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        symbols=symbols,
        feature_set=args.feature_set,
        window_size=args.window_size,
        horizon=horizon,
        alpha_spread=args.alpha_spread,
        label_mode=args.label_mode,
        threshold_mode=args.threshold_mode,
        val_ratio=args.val_ratio,
        warmup_ticks=args.warmup_ticks,
        train_stride=args.train_stride,
        norm_mode=args.norm_mode,
        norm_window=args.norm_window,
        clip_z=args.clip_z,
        use_cache=not args.no_cache,
    )

    t_data = time.time()
    bundle = build_datasets(data_cfg)
    summary = bundle["split_summary"]
    print(
        f"Data ready in {time.time() - t_data:.1f}s | C_in={bundle['in_features']} "
        f"| purge_gap={summary['purge_gap']} ticks"
    )
    print(f"  Train: {summary['train_samples']:>9,}  classes={summary['train_class_pct']}")
    print(f"  Val  : {summary['val_samples']:>9,}  classes={summary['val_class_pct']}")
    print(f"  Test : {summary['test_samples']:>9,}  classes={summary['test_class_pct']}")

    train_loader, val_loader, test_loader = make_dataloaders(
        bundle["train_ds"],
        bundle["val_ds"],
        bundle["test_ds"],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = Residual1DCNN(
        in_channels=bundle["in_features"],
        c1=args.c1,
        c2=args.c2,
        fc_hidden=args.fc_hidden,
        dropout=args.dropout,
    ).to(device)
    n_params = model.count_parameters()
    print(f"Model: Residual1DCNN | params={n_params:,} (FP32={n_params*4/1024:.1f} KB, INT8~{n_params/1024:.1f} KB)")

    class_weight_tensor = None
    if args.class_weight != "none":
        y_tr_active = bundle["train_ds"].labels[bundle["train_ds"].anchors]
        counts = np.bincount(y_tr_active, minlength=3).astype(np.float64)
        inv = counts.sum() / (3.0 * np.maximum(counts, 1.0))
        if args.class_weight == "sqrt":
            inv = np.sqrt(inv)
        # Normalize so mean weight == 1.0
        inv = inv / inv.mean()
        class_weight_tensor = torch.tensor(inv, dtype=torch.float32, device=device)
        print(f"Class weights ({args.class_weight}): {[round(float(w), 3) for w in inv]}")

    if args.loss == "focal":
        criterion: nn.Module = FocalLoss(gamma=args.focal_gamma, weight=class_weight_tensor).to(device)
    elif args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor).to(device)
    else:
        raise ValueError(f"Unknown loss '{args.loss}'")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr
    )

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, val_m = evaluate(model, val_loader, criterion, device)
        val_f1 = val_m["macro_f1"]
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - ep_t0

        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            marker = " *BEST*"
        else:
            no_improve += 1
            marker = ""

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": val_f1,
                "val_acc": val_m["accuracy"],
                "lr": lr_now,
                "sec": round(dt, 2),
            }
        )
        print(
            f"  Ep {epoch:03d}/{args.epochs:03d} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_F1={val_f1:.4f} | val_acc={val_m['accuracy']*100:.2f}% | lr={lr_now:.1e} | {dt:.1f}s{marker}"
        )

        if no_improve >= args.patience:
            print(f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, val_F1={best_val_f1:.4f})")
            break

    # Restore best validation checkpoint and evaluate ONCE on held-out test day (2020-01-30)
    assert best_state is not None
    model.load_state_dict(best_state)
    _, val_best_m = evaluate(model, val_loader, criterion, device)
    test_loss, test_m = evaluate(model, test_loader, criterion, device)

    print("\n" + format_metrics_summary(f"VAL  H={horizon}", val_best_m))
    print(format_metrics_summary(f"TEST H={horizon}", test_m))
    print(f"  Test confusion matrix (rows=true D/N/U, cols=pred D/N/U): {test_m['confusion_matrix']}")

    # Save checkpoint & JSON report
    os.makedirs(args.out_ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    ckpt_path = os.path.join(args.out_ckpt_dir, f"{run_name}.pt")
    torch.save(
        {
            "arch": "Residual1DCNN",
            "run_name": run_name,
            "model_kwargs": {
                "in_channels": bundle["in_features"],
                "c1": args.c1,
                "c2": args.c2,
                "fc_hidden": args.fc_hidden,
                "dropout": args.dropout,
            },
            "data_config": summary,
            "feature_names": bundle["feature_names"],
            "norm_stats": bundle["norm_stats"],
            "best_epoch": best_epoch,
            "val_metrics": val_best_m,
            "test_metrics": test_m,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    result = {
        "run_name": run_name,
        "checkpoint": ckpt_path,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "total_time_sec": round(time.time() - t_start, 1),
        "split_summary": summary,
        "val_metrics": val_best_m,
        "test_metrics": test_m,
        "test_loss": round(test_loss, 5),
        "history": history,
    }
    res_path = os.path.join(args.results_dir, f"{run_name}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved metrics    -> {res_path}\n")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Residual 1D-CNN LOB Baseline Trainer (H=20 / H=100)")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--cache-dir", type=str, default="cache")
    p.add_argument("--out-ckpt-dir", type=str, default="checkpoints/baseline")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--symbols", nargs="+", default=["NVDA"], help="Stock symbols or 'all'")
    p.add_argument("--horizons", nargs="+", type=int, default=[20, 100], help="Prediction horizons to run")
    p.add_argument("--feature-set", type=str, default="compact64", choices=["compact64", "full96", "raw40"])
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--alpha-spread", type=float, default=0.15)
    p.add_argument("--label-mode", type=str, default="smooth", choices=["smooth", "step"])
    p.add_argument("--threshold-mode", type=str, default="causal_ema", choices=["causal_ema", "train_mean"])
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--warmup-ticks", type=int, default=None)
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument(
        "--norm-mode",
        type=str,
        default="causal_rolling",
        choices=["train_zscore", "causal_rolling", "causal_expanding"],
    )
    p.add_argument("--norm-window", type=int, default=5000)
    p.add_argument("--clip-z", type=float, default=10.0)
    p.add_argument("--no-cache", action="store_true")

    # Model hyperparameters (matching Table 4 of S. Liu, IEEE Access 2026)
    p.add_argument("--c1", type=int, default=64)
    p.add_argument("--c2", type=int, default=128)
    p.add_argument("--fc-hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)

    # Training hyperparameters
    p.add_argument("--loss", type=str, default="focal", choices=["focal", "ce"])
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--class-weight", type=str, default="none", choices=["none", "sqrt", "balanced"])
    p.add_argument("--run-tag", type=str, default="")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    symbols = ALL_SYMBOLS if (len(args.symbols) == 1 and args.symbols[0].lower() == "all") else tuple(s.upper() for s in args.symbols)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for h in args.horizons:
        results.append(train_one_horizon(args, symbols, h, device))

    if len(results) > 1:
        print("=" * 80)
        print("SIDE-BY-SIDE HORIZON COMPARISON")
        print("=" * 80)
        header = f"{'Horizon':<9} | {'Val F1':>8} | {'Test F1':>8} | {'Test Acc':>9} | {'F1 Down':>8} | {'F1 Neu':>8} | {'F1 Up':>8} | {'Best Ep':>7}"
        print(header)
        print("-" * len(header))
        for r in results:
            h = r["split_summary"]["horizon"]
            vm = r["val_metrics"]
            tm = r["test_metrics"]
            pc = tm["per_class"]
            print(
                f"H={h:<7} | {vm['macro_f1']:>8.4f} | {tm['macro_f1']:>8.4f} | {tm['accuracy']*100:>8.2f}% "
                f"| {pc['Down (-1)']['f1']:>8.4f} | {pc['Neutral (0)']['f1']:>8.4f} | {pc['Up (+1)']['f1']:>8.4f} | {r['best_epoch']:>7d}"
            )

        sym_tag = "all5" if len(symbols) == len(ALL_SYMBOLS) else "_".join(symbols)
        cmp_path = os.path.join(args.results_dir, f"compare_{sym_tag}_{args.feature_set}.json")
        with open(cmp_path, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "horizon": r["split_summary"]["horizon"],
                        "val_macro_f1": r["val_metrics"]["macro_f1"],
                        "test_macro_f1": r["test_metrics"]["macro_f1"],
                        "test_accuracy": r["test_metrics"]["accuracy"],
                        "test_per_class": r["test_metrics"]["per_class"],
                        "test_class_pct": r["split_summary"]["test_class_pct"],
                        "best_epoch": r["best_epoch"],
                        "checkpoint": r["checkpoint"],
                    }
                    for r in results
                ],
                f,
                indent=2,
            )
        print(f"\nSaved comparison summary -> {cmp_path}")


if __name__ == "__main__":
    main()
