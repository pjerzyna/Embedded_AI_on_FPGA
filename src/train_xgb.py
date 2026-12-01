"""Train and evaluate XGBoost (Conifer-ready) on the exact leakage-free LOB split.

Supports:
  - Feature sets: raw40, compact64, full96
  - Tabular window projection: 'last' (C features, smallest Conifer FPGA footprint)
    or 'last_plus_stats' (3*C: last tick + window mean + window delta)
  - Class weighting ('none', 'sqrt', 'balanced')
  - Saves Conifer-compatible JSON model, Top-K feature importance, and full metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import xgboost as xgb

from .data import ALL_SYMBOLS, DataConfig, build_datasets
from .export_utils import _windows_to_tabular
from .metrics import compute_classification_metrics, format_metrics_summary


def _expand_feature_names(base_names: List[str], mode: str) -> List[str]:
    if mode == "last":
        return list(base_names)
    if mode == "last_plus_stats":
        return (
            [f"{n}__last" for n in base_names]
            + [f"{n}__win_mean" for n in base_names]
            + [f"{n}__win_delta" for n in base_names]
        )
    if mode == "flatten":
        return [f"t{t}_{n}" for t in range(10) for n in base_names]
    return list(base_names)


def _predict_dataset_chunked(
    clf: xgb.XGBClassifier,
    ds,
    window_size: int,
    tab_mode: str,
    chunk_size: int = 150_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream tabular projection + GPU prediction in chunks so all5 test never spikes RAM/VRAM."""
    n = len(ds.anchors)
    preds = []
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        x_chunk = _windows_to_tabular(ds.features, ds.anchors[s:e], None, window_size, tab_mode)
        preds.append(clf.predict(x_chunk))
    y_true = ds.labels[ds.anchors].astype(np.int32)
    return y_true, np.concatenate(preds, axis=0)


def _compute_sample_weights(y: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=3).astype(np.float64)
    w_cls = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    if mode == "sqrt":
        w_cls = np.sqrt(w_cls)
    w_cls = w_cls / w_cls.mean()
    return w_cls[y].astype(np.float32)


def run_xgb_experiment(args: argparse.Namespace) -> Dict[str, object]:
    t0 = time.time()
    symbols = (
        ALL_SYMBOLS
        if (len(args.symbols) == 1 and args.symbols[0].lower() == "all")
        else tuple(s.upper() for s in args.symbols)
    )
    sym_tag = "all5" if len(symbols) == len(ALL_SYMBOLS) else "_".join(symbols)
    extra_tag = f"_{args.run_tag}" if args.run_tag else ""
    run_name = f"xgb_{sym_tag}_{args.feature_set}_{args.tab_mode}_H{args.horizon}{extra_tag}"

    print("=" * 80)
    print(f"RUN: {run_name}  |  symbols={symbols}  |  device={args.device}")
    print("=" * 80)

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
    bundle = build_datasets(cfg)
    tr_ds, va_ds, te_ds = bundle["train_ds"], bundle["val_ds"], bundle["test_ds"]
    summary = bundle["split_summary"]

    X_tr = _windows_to_tabular(tr_ds.features, tr_ds.anchors, None, args.window_size, args.tab_mode)
    y_tr = tr_ds.labels[tr_ds.anchors].astype(np.int32)
    # For very large validation sets (e.g. all5), evaluate early-stopping on strided val to fit 4GB VRAM,
    # while still computing final VAL & TEST metrics on 100% of samples via chunked streaming.
    va_es_stride = max(1, len(va_ds.anchors) // 250_000)
    va_es_anchors = va_ds.anchors[::va_es_stride]
    X_va_es = _windows_to_tabular(va_ds.features, va_es_anchors, None, args.window_size, args.tab_mode)
    y_va_es = va_ds.labels[va_es_anchors].astype(np.int32)

    feat_names = _expand_feature_names(bundle["feature_names"], args.tab_mode)
    sw_tr = _compute_sample_weights(y_tr, args.class_weight)
    sw_va_es = _compute_sample_weights(y_va_es, args.class_weight)

    print(
        f"Data shapes: train={X_tr.shape}, val_es={X_va_es.shape} (full val={len(va_ds):,}), "
        f"test={len(te_ds):,} | class_weight={args.class_weight}"
    )

    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        subsample=args.subsample,
        colsample_bytree=args.colsample,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        min_child_weight=args.min_child_weight,
        tree_method="hist",
        device=args.device,
        eval_metric="mlogloss",
        early_stopping_rounds=args.early_stopping,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )

    t_fit = time.time()
    clf.fit(
        X_tr,
        y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_va_es, y_va_es)],
        sample_weight_eval_set=[sw_va_es] if sw_va_es is not None else None,
        verbose=False,
    )
    fit_sec = time.time() - t_fit
    best_iter = int(getattr(clf, "best_iteration", args.n_estimators - 1))

    # Free training matrices before streaming full val/test evaluation
    n_in_feats = int(X_tr.shape[1])
    del X_tr, X_va_es, sw_tr, sw_va_es
    y_va, val_pred = _predict_dataset_chunked(clf, va_ds, args.window_size, args.tab_mode)
    y_te, test_pred = _predict_dataset_chunked(clf, te_ds, args.window_size, args.tab_mode)
    val_m = compute_classification_metrics(y_va, val_pred)
    test_m = compute_classification_metrics(y_te, test_pred)

    print(f"Trained in {fit_sec:.1f}s | best_iteration={best_iter} (max_depth={args.max_depth})")
    print(format_metrics_summary(f"VAL  XGB H={args.horizon}", val_m))
    print(format_metrics_summary(f"TEST XGB H={args.horizon}", test_m))

    # Feature importance by gain (maps f0..f{D-1} to actual names)
    booster = clf.get_booster()
    raw_gain = booster.get_score(importance_type="gain")
    imp_list: List[Tuple[str, float]] = []
    for k, v in raw_gain.items():
        idx = int(k[1:]) if k.startswith("f") and k[1:].isdigit() else -1
        name = feat_names[idx] if 0 <= idx < len(feat_names) else k
        imp_list.append((name, float(v)))
    imp_list.sort(key=lambda kv: kv[1], reverse=True)
    top20 = [{"feature": n, "gain": round(g, 3)} for n, g in imp_list[:20]]

    print("  Top-10 features (gain):")
    for item in top20[:10]:
        print(f"    {item['feature']:<34} gain={item['gain']:.2f}")

    os.makedirs(args.out_model_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    model_path = os.path.join(args.out_model_dir, f"{run_name}.json")
    clf.save_model(model_path)

    result = {
        "run_name": run_name,
        "model_type": "XGBoost",
        "model_path": model_path,
        "tab_mode": args.tab_mode,
        "n_input_features": n_in_feats,
        "max_depth": args.max_depth,
        "n_estimators_max": args.n_estimators,
        "best_iteration": best_iter,
        "class_weight": args.class_weight,
        "fit_sec": round(fit_sec, 1),
        "total_time_sec": round(time.time() - t0, 1),
        "split_summary": summary,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "top20_features_gain": top20,
    }
    res_path = os.path.join(args.results_dir, f"{run_name}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved Conifer-ready XGBoost model -> {model_path}")
    print(f"Saved metrics                     -> {res_path}\n")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XGBoost (Conifer-ready) LOB Trainer")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--cache-dir", type=str, default="cache")
    p.add_argument("--out-model-dir", type=str, default="checkpoints/xgboost")
    p.add_argument("--results-dir", type=str, default="results/benchmark_3way")
    p.add_argument("--symbols", nargs="+", default=["NVDA"])
    p.add_argument("--feature-set", type=str, default="compact64", choices=["compact64", "full96", "raw40"])
    p.add_argument("--tab-mode", type=str, default="last_plus_stats", choices=["last", "last_plus_stats", "flatten"])
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--alpha-spread", type=float, default=0.15)
    p.add_argument("--label-mode", type=str, default="smooth", choices=["smooth", "step"])
    p.add_argument("--threshold-mode", type=str, default="causal_ema", choices=["causal_ema", "train_mean"])
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--train-stride", type=int, default=5)
    p.add_argument("--eval-stride", type=int, default=1)
    p.add_argument(
        "--norm-mode",
        type=str,
        default="causal_rolling",
        choices=["train_zscore", "causal_rolling", "causal_expanding"],
    )
    p.add_argument("--norm-window", type=int, default=5000)
    p.add_argument("--clip-z", type=float, default=10.0)
    p.add_argument("--no-cache", action="store_true")

    # Conifer-friendly tree hyperparameters (compact depth 4–6 maps cleanly to FPGA LUTs)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample", type=float, default=0.8)
    p.add_argument("--reg-alpha", type=float, default=1.0)
    p.add_argument("--reg-lambda", type=float, default=5.0)
    p.add_argument("--min-child-weight", type=float, default=50.0)
    p.add_argument("--early-stopping", type=int, default=30)
    p.add_argument("--class-weight", type=str, default="sqrt", choices=["none", "sqrt", "balanced"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--run-tag", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    run_xgb_experiment(parse_args())
