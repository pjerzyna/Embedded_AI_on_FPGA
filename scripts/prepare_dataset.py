"""Universal LOB dataset preparation CLI for PyTorch, QKeras (hls4ml), and XGBoost (Conifer).

End-to-end leakage-free pipeline:
  1. Filters Regular Trading Hours (RTH: 09:30–16:00, 0 NaNs).
  2. Reconstructs mid-price path via cumsum(-prev_mid).
  3. Computes strictly causal features ('compact64', 'full96', or 'raw40').
  4. Splits 2019-03-27 chronologically into train/val with purge/embargo = T + H;
     keeps 2020-01-30 strictly as held-out test set.
  5. Fits per-stock Z-score normalization ONLY on train rows.
  6. Exports ready-to-use (T=10, N) windows + labels + metadata to `.npz` + `.meta.json`.

Usage examples:
  # Compact zero-copy export for NVDA (compact64, H=20, 85/15 split):
  python scripts/prepare_dataset.py --symbols NVDA --feature-set compact64 --horizon 20

  # Direct materialized (N, 10, 64) windows for QKeras / hls4ml (subsampled train_stride=5):
  python scripts/prepare_dataset.py --symbols NVDA --feature-set compact64 --horizon 20 --train-stride 5 --format windows

  # Full 5-stock dataset in compact zero-copy format (fits easily on disk & RAM):
  python scripts/prepare_dataset.py --symbols all --feature-set compact64 --horizon 20 --format compact
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# Allow running directly via `python scripts/prepare_dataset.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data import ALL_SYMBOLS, DataConfig, build_datasets
from src.export_utils import materialize_windows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare leakage-free RTH LOB windows (10, N) for PyTorch / QKeras / XGBoost."
    )
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--cache-dir", type=str, default="cache")
    p.add_argument("--out-dir", type=str, default="prepared")
    p.add_argument("--symbols", nargs="+", default=["NVDA"], help="Stock tickers or 'all'")
    p.add_argument("--feature-set", type=str, default="compact64", choices=["compact64", "full96", "raw40"])
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--horizon", type=int, default=20, help="Prediction horizon H (e.g. 20 or 100)")
    p.add_argument("--alpha-spread", type=float, default=0.15)
    p.add_argument("--label-mode", type=str, default="smooth", choices=["smooth", "step"])
    p.add_argument("--threshold-mode", type=str, default="causal_ema", choices=["causal_ema", "train_mean"])
    p.add_argument("--val-ratio", type=float, default=0.15, help="Chronological validation share on 2019-03-27")
    p.add_argument("--train-stride", type=int, default=1, help="Subsample stride for train anchors")
    p.add_argument("--eval-stride", type=int, default=1, help="Subsample stride for val/test anchors")
    p.add_argument(
        "--norm-mode",
        type=str,
        default="causal_rolling",
        choices=["train_zscore", "causal_rolling", "causal_expanding"],
        help="Normalization mode (default: causal_rolling eliminates cross-day regime shift without leakage)",
    )
    p.add_argument("--norm-window", type=int, default=5000, help="Trailing tick window for causal_rolling")
    p.add_argument("--clip-z", type=float, default=10.0)
    p.add_argument(
        "--format",
        type=str,
        default="compact",
        choices=["compact", "windows"],
        help=(
            "'compact' stores zero-copy rows+anchors (recommended for all5 / stride=1); "
            "'windows' materializes (N, T, C) arrays directly in the .npz file."
        ),
    )
    p.add_argument("--compressed", action="store_true", help="Use np.savez_compressed (smaller file, slower save)")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    symbols = (
        ALL_SYMBOLS
        if (len(args.symbols) == 1 and args.symbols[0].lower() == "all")
        else tuple(s.upper() for s in args.symbols)
    )
    sym_tag = "all5" if len(symbols) == len(ALL_SYMBOLS) else "_".join(symbols)

    cfg = DataConfig(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        symbols=symbols,
        feature_set=args.feature_set,
        window_size=args.window_size,
        horizon=args.horizon,
        alpha_spread=args.alpha_spread,
        label_mode=args.label_mode,
        threshold_mode=args.threshold_mode,
        val_ratio=args.val_ratio,
        train_stride=args.train_stride,
        eval_stride=args.eval_stride,
        norm_mode=args.norm_mode,
        norm_window=args.norm_window,
        clip_z=args.clip_z,
        use_cache=not args.no_cache,
    )

    print(f"Building leakage-free dataset: symbols={symbols}, features={args.feature_set}, H={args.horizon}")
    bundle = build_datasets(cfg)
    tr_ds = bundle["train_ds"]
    va_ds = bundle["val_ds"]
    te_ds = bundle["test_ds"]
    summary = bundle["split_summary"]

    meta = {
        **summary,
        "format": args.format,
        "feature_names": bundle["feature_names"],
        "class_mapping": {"0": "Down (-1)", "1": "Neutral (0)", "2": "Up (+1)"},
    }

    os.makedirs(args.out_dir, exist_ok=True)
    stride_tag = f"_s{args.train_stride}" if args.train_stride > 1 else ""
    base_name = f"lob_{sym_tag}_{args.feature_set}_T{args.window_size}_H{args.horizon}{stride_tag}_{args.format}"
    npz_path = os.path.join(args.out_dir, f"{base_name}.npz")
    meta_path = os.path.join(args.out_dir, f"{base_name}.meta.json")

    payload = {
        "format": np.array(args.format),
        "meta_json": np.array(json.dumps(meta)),
    }

    # Include per-stock normalization stats so FPGA / downstream inference can reproduce Z-score
    for sym, st in bundle["norm_stats"].items():
        payload[f"norm_mean_{sym}"] = st["mean"]
        payload[f"norm_std_{sym}"] = st["std"]

    if args.format == "compact":
        payload.update(
            {
                "train_X_rows": tr_ds.features,
                "train_y_rows": tr_ds.labels.astype(np.int8),
                "train_anchors": tr_ds.anchors,
                "val_X_rows": va_ds.features,
                "val_y_rows": va_ds.labels.astype(np.int8),
                "val_anchors": va_ds.anchors,
                "test_X_rows": te_ds.features,
                "test_y_rows": te_ds.labels.astype(np.int8),
                "test_anchors": te_ds.anchors,
            }
        )
    else:
        # Materialize full (N, T, C) windows
        est_gb = (
            (len(tr_ds) + len(va_ds) + len(te_ds))
            * args.window_size
            * bundle["in_features"]
            * 4
            / (1024**3)
        )
        print(f"Materializing (N, {args.window_size}, {bundle['in_features']}) windows (~{est_gb:.2f} GB)...")
        payload.update(
            {
                "X_train": materialize_windows(tr_ds.features, tr_ds.anchors, args.window_size),
                "y_train": tr_ds.labels[tr_ds.anchors].astype(np.int8),
                "X_val": materialize_windows(va_ds.features, va_ds.anchors, args.window_size),
                "y_val": va_ds.labels[va_ds.anchors].astype(np.int8),
                "X_test": materialize_windows(te_ds.features, te_ds.anchors, args.window_size),
                "y_test": te_ds.labels[te_ds.anchors].astype(np.int8),
            }
        )

    save_fn = np.savez_compressed if args.compressed else np.savez
    save_fn(npz_path, **payload)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    size_mb = os.path.getsize(npz_path) / (1024**2)
    print("\n=== EXPORT COMPLETE ===")
    print(f"  File       : {npz_path} ({size_mb:.1f} MB)")
    print(f"  Metadata   : {meta_path}")
    print(f"  Window     : ({args.window_size}, {bundle['in_features']})  |  purge_gap={summary['purge_gap']} ticks")
    print(f"  Train      : {summary['train_samples']:>9,}  {summary['train_class_pct']}")
    print(f"  Val ({int(args.val_ratio*100):>2}%)  : {summary['val_samples']:>9,}  {summary['val_class_pct']}")
    print(f"  Test       : {summary['test_samples']:>9,}  {summary['test_class_pct']}")
    print(f"  Elapsed    : {time.time() - t0:.1f}s")
    print("\nQuick usage:")
    print(f"  PyTorch : from src.export_utils import load_for_pytorch; tr, va, te, meta = load_for_pytorch('{npz_path}')")
    print(f"  QKeras  : from src.export_utils import load_for_keras;   tr, va, te, meta = load_for_keras('{npz_path}')")
    print(f"  XGBoost : from src.export_utils import load_for_xgboost; tr, va, te, meta = load_for_xgboost('{npz_path}')")


if __name__ == "__main__":
    main()
