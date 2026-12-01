"""Leakage-controlled dataset construction, caching, labeling, and zero-copy windowing.

Protocol (matching project guidelines & S. Liu, IEEE Access 2026):
- Training + validation: trading day 2019-03-27, chronological split (no shuffle)
  with a purge/embargo gap of `window_size + horizon` ticks between train and val
  so no training label horizon overlaps any validation input window.
- Test: held-out trading day 2020-01-30 (strictly disjoint in time).
- Normalization: per-stock Z-score fitted ONLY on the training split of 2019-03-27.
- Sliding windows: never cross stock or day boundaries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .features import (
    EPS,
    _causal_ema,
    extract_features,
    load_rth_dataframe,
    reconstruct_price_path,
)

ALL_SYMBOLS: Tuple[str, ...] = ("AAPL", "AMZN", "MSFT", "NVDA", "TSLA")
TRAIN_DAY: str = "2019-03-27"
TEST_DAY: str = "2020-01-30"
CLASS_NAMES: Tuple[str, ...] = ("Down (-1)", "Neutral (0)", "Up (+1)")


@dataclass
class DataConfig:
    data_dir: str = "data"
    cache_dir: str = "cache"
    symbols: Tuple[str, ...] = ("NVDA",)
    feature_set: str = "full96"         # "full96" or "raw40"
    window_size: int = 10               # T = 10 ticks (per LOB-FPGA)
    horizon: int = 100                  # H = 100 or H = 20
    alpha_spread: float = 0.15          # threshold multiplier on spread
    label_mode: str = "smooth"          # "smooth" (FI-2010 Eq.3) or "step"
    threshold_mode: str = "causal_ema"  # "causal_ema" (regime-adaptive, causal) or "train_mean"
    val_ratio: float = 0.10             # last 10% of 2019-03-27 chronologically
    warmup_ticks: int = 100             # skip initial rolling-window warmup ticks per RTH day
    clip_z: Optional[float] = 10.0      # clip extreme Z-scores for numerical & INT8 stability
    use_cache: bool = True


def _load_or_build_day_cache(
    symbol: str,
    day: str,
    data_dir: str,
    cache_dir: str,
    feature_set: str,
    use_cache: bool = True,
) -> Dict[str, np.ndarray]:
    """Load preprocessed RTH features & price path from disk cache, or build them."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{symbol}_{day}_{feature_set}.npz")

    if use_cache and os.path.exists(cache_path):
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    csv_path = os.path.join(data_dir, f"{symbol}_{day}.csv.gz")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing raw data file: {csv_path}")

    rth = load_rth_dataframe(csv_path)
    features, feature_names = extract_features(rth, feature_set=feature_set)
    price_path = reconstruct_price_path(rth)
    spread_1 = np.maximum(
        (rth["ask_price_1"] - rth["bid_price_1"]).to_numpy(dtype=np.float64),
        EPS,
    )
    ema_spread_100 = np.maximum(_causal_ema(spread_1, span=100), EPS)

    payload = {
        "features": features.astype(np.float32),
        "price_path": price_path.astype(np.float64),
        "spread_1": spread_1.astype(np.float64),
        "ema_spread_100": ema_spread_100.astype(np.float64),
        "feature_names": np.array(feature_names),
    }
    if use_cache:
        np.savez(cache_path, **payload)
    return payload


def compute_labels(
    price_path: np.ndarray,
    horizon: int,
    threshold: np.ndarray | float,
    label_mode: str = "smooth",
) -> np.ndarray:
    """Compute 3-class LOB direction labels: 0=Down(-1), 1=Neutral(0), 2=Up(+1).

    For indices t >= len(price_path) - horizon, assigns -1 (invalid, excluded from anchors).
    """
    n = len(price_path)
    valid = n - horizon
    labels = np.full(n, -1, dtype=np.int64)
    if valid <= 0:
        return labels

    if label_mode == "smooth":
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(price_path, out=cs[1:])
        m_plus = (cs[1 + horizon : n + 1] - cs[1 : valid + 1]) / float(horizon)
        diff = m_plus - price_path[:valid]
    elif label_mode == "step":
        diff = price_path[horizon:] - price_path[:valid]
    else:
        raise ValueError(f"Unknown label_mode='{label_mode}'. Expected 'smooth' or 'step'.")

    thr = threshold[:valid] if isinstance(threshold, np.ndarray) else float(threshold)
    y_valid = np.ones(valid, dtype=np.int64)  # 1 = Neutral
    y_valid[diff < -thr] = 0                  # 0 = Down (-1)
    y_valid[diff > thr] = 2                   # 2 = Up (+1)
    labels[:valid] = y_valid
    return labels


class LOBWindowDataset(Dataset):
    """Zero-copy sliding-window dataset with vectorized batch gather (`__getitems__`).

    Stores a single contiguous float32 feature array `X` and int64 label array `y`
    plus a list of safe anchor indices `anchors` such that for every anchor `t`:
      - window `X[t - window_size + 1 : t + 1]` lies strictly inside one stock & day,
      - label is `y[t]` (already verified valid and purge-separated).
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        anchors: np.ndarray,
        window_size: int = 10,
    ) -> None:
        self.features = np.ascontiguousarray(features, dtype=np.float32)
        self.labels = np.ascontiguousarray(labels, dtype=np.int64)
        self.anchors = np.ascontiguousarray(anchors, dtype=np.int64)
        self.window_size = int(window_size)
        self._offsets = np.arange(-self.window_size + 1, 1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t = int(self.anchors[idx])
        win = self.features[t - self.window_size + 1 : t + 1]
        return torch.from_numpy(win.copy()), torch.tensor(self.labels[t], dtype=torch.long)

    def __getitems__(self, indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batch fetch (used natively by PyTorch >= 2.0 DataLoader)."""
        t = self.anchors[indices]
        idx_2d = t[:, None] + self._offsets[None, :]  # (B, T)
        x_batch = self.features[idx_2d]               # (B, T, C)
        y_batch = self.labels[t]                      # (B,)
        return torch.from_numpy(x_batch), torch.from_numpy(y_batch)


def _passthrough_collate(batch):
    """When __getitems__ already returns a batched (X, y) tuple, pass it through directly."""
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], torch.Tensor):
        return batch
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def class_distribution(labels: np.ndarray, anchors: np.ndarray) -> Dict[str, float]:
    """Return per-class percentage breakdown on the active anchor indices."""
    y = labels[anchors]
    total = max(len(y), 1)
    return {
        CLASS_NAMES[c]: round(100.0 * float(np.sum(y == c)) / total, 2)
        for c in range(3)
    }


def build_datasets(cfg: DataConfig) -> Dict[str, object]:
    """Build leakage-controlled train, val, and test LOBWindowDatasets.

    Returns a dictionary containing:
      - train_ds, val_ds, test_ds: LOBWindowDataset instances
      - feature_names: list[str]
      - in_features: int
      - norm_stats: dict[symbol -> (mean, std)]
      - split_summary: dict with sample counts & class balances
    """
    train_feats_list, train_labels_list, train_anchors_list = [], [], []
    val_feats_list, val_labels_list, val_anchors_list = [], [], []
    test_feats_list, test_labels_list, test_anchors_list = [], [], []

    train_offset = 0
    val_offset = 0
    test_offset = 0

    norm_stats: Dict[str, Dict[str, np.ndarray]] = {}
    feature_names: List[str] = []
    purge_gap = cfg.window_size + cfg.horizon
    start_anchor = max(cfg.window_size - 1, cfg.warmup_ticks if cfg.feature_set == "full96" else 0)

    for sym in cfg.symbols:
        tr_raw = _load_or_build_day_cache(
            sym, TRAIN_DAY, cfg.data_dir, cfg.cache_dir, cfg.feature_set, cfg.use_cache
        )
        te_raw = _load_or_build_day_cache(
            sym, TEST_DAY, cfg.data_dir, cfg.cache_dir, cfg.feature_set, cfg.use_cache
        )
        if not feature_names:
            feature_names = [str(x) for x in tr_raw["feature_names"]]

        n_tr_day = len(tr_raw["features"])
        n_te_day = len(te_raw["features"])

        # Valid anchor range on training day: [start_anchor, n_tr_day - horizon - 1]
        tr_day_max_anchor = n_tr_day - cfg.horizon - 1
        n_valid_tr_day = tr_day_max_anchor - start_anchor + 1
        if n_valid_tr_day <= purge_gap + 100:
            raise ValueError(f"Not enough samples in {sym} {TRAIN_DAY} for H={cfg.horizon}")

        # Chronological split: last val_ratio of valid anchors -> validation
        n_val = int(round(n_valid_tr_day * cfg.val_ratio))
        val_start = tr_day_max_anchor - n_val + 1
        train_end = val_start - purge_gap  # inclusive max anchor for train
        if train_end <= start_anchor:
            raise ValueError(f"Purge gap {purge_gap} exceeds training split for {sym}")

        # Verify zero overlap: (train_end + horizon) < (val_start - window_size + 1)
        assert train_end + cfg.horizon < val_start - cfg.window_size + 1, "Train/Val leakage detected!"

        # Compute thresholds strictly causally (or from train split only)
        if cfg.threshold_mode == "causal_ema":
            thr_tr = cfg.alpha_spread * tr_raw["ema_spread_100"]
            thr_te = cfg.alpha_spread * te_raw["ema_spread_100"]
        elif cfg.threshold_mode == "train_mean":
            mean_spr_train = float(np.mean(tr_raw["spread_1"][: train_end + 1]))
            thr_tr = cfg.alpha_spread * mean_spr_train
            thr_te = cfg.alpha_spread * mean_spr_train
        else:
            raise ValueError(f"Unknown threshold_mode='{cfg.threshold_mode}'")

        y_tr_day = compute_labels(tr_raw["price_path"], cfg.horizon, thr_tr, cfg.label_mode)
        y_te_day = compute_labels(te_raw["price_path"], cfg.horizon, thr_te, cfg.label_mode)

        # Fit per-stock Z-score STRICTLY on training rows [0 : train_end + 1]
        x_tr_fit = tr_raw["features"][: train_end + 1].astype(np.float64)
        mean = np.mean(x_tr_fit, axis=0)
        std = np.std(x_tr_fit, axis=0)
        std = np.where(std < EPS, 1.0, std)
        norm_stats[sym] = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}

        def _normalize(x: np.ndarray) -> np.ndarray:
            xn = (x.astype(np.float32) - norm_stats[sym]["mean"]) / norm_stats[sym]["std"]
            if cfg.clip_z is not None:
                np.clip(xn, -cfg.clip_z, cfg.clip_z, out=xn)
            return xn

        x_tr_norm = _normalize(tr_raw["features"])
        x_te_norm = _normalize(te_raw["features"])

        # Slice train and val arrays independently so each Dataset owns only its split rows
        # Train uses rows [0 .. train_end]
        tr_slice_end = train_end + 1
        tr_anchors = np.arange(start_anchor, train_end + 1, dtype=np.int64)
        train_feats_list.append(x_tr_norm[:tr_slice_end])
        train_labels_list.append(y_tr_day[:tr_slice_end])
        train_anchors_list.append(tr_anchors + train_offset)
        train_offset += tr_slice_end

        # Val uses rows [val_start - window_size + 1 .. tr_day_max_anchor]
        val_row_start = val_start - cfg.window_size + 1
        val_row_end = tr_day_max_anchor + 1
        val_anchors_local = np.arange(val_start, tr_day_max_anchor + 1, dtype=np.int64) - val_row_start
        val_feats_list.append(x_tr_norm[val_row_start:val_row_end])
        val_labels_list.append(y_tr_day[val_row_start:val_row_end])
        val_anchors_list.append(val_anchors_local + val_offset)
        val_offset += (val_row_end - val_row_start)

        # Test uses rows [0 .. te_max_anchor]
        te_max_anchor = n_te_day - cfg.horizon - 1
        te_row_end = te_max_anchor + 1
        te_anchors = np.arange(start_anchor, te_max_anchor + 1, dtype=np.int64)
        test_feats_list.append(x_te_norm[:te_row_end])
        test_labels_list.append(y_te_day[:te_row_end])
        test_anchors_list.append(te_anchors + test_offset)
        test_offset += te_row_end

    train_X = np.concatenate(train_feats_list, axis=0)
    train_y = np.concatenate(train_labels_list, axis=0)
    train_anc = np.concatenate(train_anchors_list, axis=0)

    val_X = np.concatenate(val_feats_list, axis=0)
    val_y = np.concatenate(val_labels_list, axis=0)
    val_anc = np.concatenate(val_anchors_list, axis=0)

    test_X = np.concatenate(test_feats_list, axis=0)
    test_y = np.concatenate(test_labels_list, axis=0)
    test_anc = np.concatenate(test_anchors_list, axis=0)

    train_ds = LOBWindowDataset(train_X, train_y, train_anc, cfg.window_size)
    val_ds = LOBWindowDataset(val_X, val_y, val_anc, cfg.window_size)
    test_ds = LOBWindowDataset(test_X, test_y, test_anc, cfg.window_size)

    split_summary = {
        "symbols": list(cfg.symbols),
        "feature_set": cfg.feature_set,
        "in_features": int(train_X.shape[1]),
        "window_size": cfg.window_size,
        "horizon": cfg.horizon,
        "purge_gap": purge_gap,
        "label_mode": cfg.label_mode,
        "threshold_mode": cfg.threshold_mode,
        "alpha_spread": cfg.alpha_spread,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "train_class_pct": class_distribution(train_y, train_anc),
        "val_class_pct": class_distribution(val_y, val_anc),
        "test_class_pct": class_distribution(test_y, test_anc),
    }

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "feature_names": feature_names,
        "in_features": int(train_X.shape[1]),
        "norm_stats": norm_stats,
        "split_summary": split_summary,
    }


def make_dataloaders(
    train_ds: LOBWindowDataset,
    val_ds: LOBWindowDataset,
    test_ds: LOBWindowDataset,
    batch_size: int = 512,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create fast DataLoaders (train shuffled at anchor level, val/test chronological)."""
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_passthrough_collate,
        persistent_workers=(num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader
