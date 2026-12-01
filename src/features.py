"""Strictly causal LOB preprocessing and feature engineering for NASDAQ CSV.GZ data.

Key guarantees:
1. Filters exclusively Regular Trading Hours (RTH): 09:30:00–16:00:00
   (timestamp_ns in [34200e9, 57600e9]) -> 0 NaNs, strictly monotonic timestamps.
2. Reconstructs relative mid-price path inside RTH via cumsum(-prev_mid) with
   delta[0] = 0.0 (preventing pre-market jump artifact).
3. Computes strictly causal features (depend only on ticks <= t).
   - "compact64": 64 hardware-friendly features (40 base LOB levels + L1–L5
     spreads + L1–L10 OBI + cumulative Bid/Ask volumes + short-term time diffs).
     Divisible by 8, 16, 32, 64 for Vitis HLS folding; no slow w=50/100 windows.
   - "full96": 96 scale-robust microstructure features (divisible by 8 & 16 for
     Vitis HLS dimension-aware mixed-factor folding).
   - "raw40": 40 raw LOB price/volume levels (for feature ablation).
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd

RTH_START_NS: int = 34200 * 10**9  # 09:30:00
RTH_END_NS: int = 57600 * 10**9    # 16:00:00
EPS: float = 1e-6


def _causal_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Exact causal rolling mean over the last `window` ticks (including t)."""
    n = len(x)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=cs[1:])
    idx = np.arange(1, n + 1)
    start = np.maximum(0, idx - window)
    counts = (idx - start).astype(np.float64)
    return (cs[idx] - cs[start]) / counts


def _causal_rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Exact causal rolling sum over the last `window` ticks (including t)."""
    n = len(x)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=cs[1:])
    idx = np.arange(1, n + 1)
    start = np.maximum(0, idx - window)
    return cs[idx] - cs[start]


def _causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """Causal exponential moving average initialized at x[0]."""
    return pd.Series(x, dtype=np.float64).ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def load_rth_dataframe(csv_gz_path: str) -> pd.DataFrame:
    """Load a NASDAQ LOB .csv.gz file and filter to RTH (09:30–16:00)."""
    df = pd.read_csv(csv_gz_path)
    ts = df["timestamp_ns"].to_numpy()
    mask = (ts >= RTH_START_NS) & (ts <= RTH_END_NS)
    rth = df.loc[mask].reset_index(drop=True)
    if rth.isna().any().any():
        raise ValueError(f"Unexpected NaNs found after RTH filtering in {csv_gz_path}")
    return rth


def reconstruct_price_path(rth: pd.DataFrame) -> np.ndarray:
    """Reconstruct relative RTH mid-price path from prev_mid (= m_{t-1} - m_t)."""
    prev_mid = rth["prev_mid"].to_numpy(dtype=np.float64)
    deltas = -prev_mid.copy()
    deltas[0] = 0.0  # remove pre-market-to-RTH jump at first RTH tick
    return np.cumsum(deltas, dtype=np.float64)


def extract_features_raw40(rth: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    """Extract the 40 raw LOB price and volume columns (10 bid + 10 ask levels)."""
    cols = []
    for i in range(1, 11):
        cols.extend([f"ask_price_{i}", f"ask_volume_{i}", f"bid_price_{i}", f"bid_volume_{i}"])
    feats = rth[cols].to_numpy(dtype=np.float32)
    return feats, cols


def extract_features_full96(rth: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    """Extract 96 strictly causal, scale-robust microstructure features.

    Breakdown (total = 96, divisible by 8 and 16 for HLS mixed-factor folding):
      Group A (20): log1p(bid_volume_1..10), log1p(ask_volume_1..10)
      Group B (20): spread_1, spread_1/ema_spread_100,
                    bid_price_2..10 / spread_1 (9), ask_price_2..10 / spread_1 (9)
      Group C (18): adjacent dimensionless level price gaps (9 bid + 9 ask)
      Group D (22): per-level OBI (10), cumulative OBI at k={2,3,5,10} (4),
                    depth-weighted VWAP mid-offset at k={3,5,10} (3),
                    log1p cumulative bid/ask volumes at k={5,10} (4),
                    L1 volume concentration ratio (1)
      Group E (16): instantaneous mid return / spread_1 (1),
                    cumulative mid returns over w={5,10,20,50,100} / ema_spread (5),
                    realized abs-return volatility over w={10,50,100} (3),
                    L1 OFI proxy + rolling mean OFI over w={10,50} (3),
                    bid & ask book slopes (2),
                    log1p(dt_us) + rolling mean log1p(dt_us) over w=20 (2)
    """
    n = len(rth)
    bid_p = rth[[f"bid_price_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ask_p = rth[[f"ask_price_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    bid_v = rth[[f"bid_volume_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ask_v = rth[[f"ask_volume_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ts_ns = rth["timestamp_ns"].to_numpy(dtype=np.int64)
    prev_mid = rth["prev_mid"].to_numpy(dtype=np.float64)

    deltas = -prev_mid.copy()
    deltas[0] = 0.0

    spread_1 = np.maximum(ask_p[:, 0] - bid_p[:, 0], EPS)
    ema_spread_100 = np.maximum(_causal_ema(spread_1, span=100), EPS)

    feat_list: list[np.ndarray] = []
    names: list[str] = []

    # --- Group A (20): log1p volumes ---
    log_bid_v = np.log1p(np.maximum(bid_v, 0.0))
    log_ask_v = np.log1p(np.maximum(ask_v, 0.0))
    feat_list.append(log_bid_v)
    names.extend([f"log_bid_vol_{i}" for i in range(1, 11)])
    feat_list.append(log_ask_v)
    names.extend([f"log_ask_vol_{i}" for i in range(1, 11)])

    # --- Group B (20): spread regime & dimensionless book shape ---
    feat_list.append(np.log1p(spread_1 / 0.01)[:, None])
    names.append("log_spread_1_cents")
    feat_list.append((spread_1 / ema_spread_100)[:, None])
    names.append("spread_1_rel_ema100")

    # Note: level 1 bid_p/spread_1 == -0.5 and ask_p/spread_1 == +0.5 (constant), so start at level 2
    feat_list.append(bid_p[:, 1:] / spread_1[:, None])
    names.extend([f"bid_price_{i}_norm_spr" for i in range(2, 11)])
    feat_list.append(ask_p[:, 1:] / spread_1[:, None])
    names.extend([f"ask_price_{i}_norm_spr" for i in range(2, 11)])

    # --- Group C (18): adjacent dimensionless price gaps ---
    bid_gaps = (bid_p[:, :-1] - bid_p[:, 1:]) / spread_1[:, None]
    ask_gaps = (ask_p[:, 1:] - ask_p[:, :-1]) / spread_1[:, None]
    feat_list.append(bid_gaps)
    names.extend([f"bid_gap_{i}_{i+1}_norm" for i in range(1, 10)])
    feat_list.append(ask_gaps)
    names.extend([f"ask_gap_{i}_{i+1}_norm" for i in range(1, 10)])

    # --- Group D (22): OBI, depth-weighted VWAP mid-offset, cumulative volumes ---
    obi_lvl = (bid_v - ask_v) / (bid_v + ask_v + EPS)
    feat_list.append(obi_lvl)
    names.extend([f"obi_lvl_{i}" for i in range(1, 11)])

    cum_bid_v = np.cumsum(bid_v, axis=1)
    cum_ask_v = np.cumsum(ask_v, axis=1)
    for k in (2, 3, 5, 10):
        cb = cum_bid_v[:, k - 1]
        ca = cum_ask_v[:, k - 1]
        feat_list.append(((cb - ca) / (cb + ca + EPS))[:, None])
        names.append(f"cum_obi_{k}")

    for k in (3, 5, 10):
        vwap_b = np.sum(bid_p[:, :k] * bid_v[:, :k], axis=1) / (cum_bid_v[:, k - 1] + EPS)
        vwap_a = np.sum(ask_p[:, :k] * ask_v[:, :k], axis=1) / (cum_ask_v[:, k - 1] + EPS)
        vwap_mid_off = 0.5 * (vwap_b + vwap_a) / spread_1
        feat_list.append(vwap_mid_off[:, None])
        names.append(f"vwap_mid_off_{k}")

    for k in (5, 10):
        feat_list.append(np.log1p(np.maximum(cum_bid_v[:, k - 1], 0.0))[:, None])
        names.append(f"log_cum_bid_vol_{k}")
        feat_list.append(np.log1p(np.maximum(cum_ask_v[:, k - 1], 0.0))[:, None])
        names.append(f"log_cum_ask_vol_{k}")

    l1_conc = (bid_v[:, 0] + ask_v[:, 0]) / (cum_bid_v[:, 9] + cum_ask_v[:, 9] + EPS)
    feat_list.append(l1_conc[:, None])
    names.append("l1_vol_concentration")

    # --- Group E (16): causal returns, realized vol, OFI proxy, book slopes, inter-tick dt ---
    ret_1 = deltas / spread_1
    feat_list.append(ret_1[:, None])
    names.append("mid_ret_1_norm")

    for w in (5, 10, 20, 50, 100):
        cum_ret = _causal_rolling_sum(deltas, w) / ema_spread_100
        feat_list.append(cum_ret[:, None])
        names.append(f"mid_ret_{w}_norm")

    abs_ret = np.abs(deltas) / ema_spread_100
    for w in (10, 50, 100):
        rvol = _causal_rolling_mean(abs_ret, w)
        feat_list.append(rvol[:, None])
        names.append(f"realized_abs_vol_{w}")

    # Causal L1 Order Flow Imbalance (Cont et al., 2014 style using mid-shift deltas)
    # Absolute L1 price change: d_bid1 = deltas + (bid_p_1[t] - bid_p_1[t-1])
    d_bid1_p = np.zeros(n, dtype=np.float64)
    d_ask1_p = np.zeros(n, dtype=np.float64)
    d_bid1_p[1:] = deltas[1:] + (bid_p[1:, 0] - bid_p[:-1, 0])
    d_ask1_p[1:] = deltas[1:] + (ask_p[1:, 0] - ask_p[:-1, 0])

    vb1 = bid_v[:, 0]
    va1 = ask_v[:, 0]
    vb1_prev = np.empty(n, dtype=np.float64)
    va1_prev = np.empty(n, dtype=np.float64)
    vb1_prev[0], vb1_prev[1:] = vb1[0], vb1[:-1]
    va1_prev[0], va1_prev[1:] = va1[0], va1[:-1]

    e_bid = np.where(d_bid1_p > 1e-9, vb1, np.where(d_bid1_p < -1e-9, -vb1_prev, vb1 - vb1_prev))
    e_ask = np.where(d_ask1_p < -1e-9, va1, np.where(d_ask1_p > 1e-9, -va1_prev, va1 - va1_prev))
    e_bid[0] = 0.0
    e_ask[0] = 0.0
    ofi_1 = (e_bid - e_ask) / (vb1 + va1 + EPS)
    feat_list.append(ofi_1[:, None])
    names.append("ofi_1_norm")

    for w in (10, 50):
        feat_list.append(_causal_rolling_mean(ofi_1, w)[:, None])
        names.append(f"ofi_1_ma_{w}")

    # Book slopes (depth volume per unit spread distance at level 10)
    bid_slope = np.log1p(cum_bid_v[:, 9]) / (np.abs(bid_p[:, 9]) / spread_1 + EPS)
    ask_slope = np.log1p(cum_ask_v[:, 9]) / (np.abs(ask_p[:, 9]) / spread_1 + EPS)
    feat_list.append(bid_slope[:, None])
    names.append("bid_book_slope")
    feat_list.append(ask_slope[:, None])
    names.append("ask_book_slope")

    # Inter-tick arrival time (microseconds, log-scaled)
    dt_us = np.zeros(n, dtype=np.float64)
    dt_us[1:] = np.maximum((ts_ns[1:] - ts_ns[:-1]) / 1e3, 0.0)
    log_dt = np.log1p(dt_us)
    feat_list.append(log_dt[:, None])
    names.append("log_dt_us")
    feat_list.append(_causal_rolling_mean(log_dt, 20)[:, None])
    names.append("log_dt_us_ma20")

    feats = np.concatenate(feat_list, axis=1).astype(np.float32)
    assert feats.shape == (n, 96), f"Expected 96 features, got {feats.shape[1]}"
    assert len(names) == 96, f"Expected 96 names, got {len(names)}"
    return feats, names


def extract_features_compact64(rth: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    """Extract 64 strictly causal, FPGA-friendly microstructure features.

    Breakdown (total = 64, divisible by 8/16/32/64 for Vitis HLS folding):
      Group 1 (40): centered bid_price_1..10, ask_price_1..10,
                    log1p(bid_volume_1..10), log1p(ask_volume_1..10)
      Group 2 ( 5): explicit spreads L1..L5 (ask_price_i - bid_price_i)
      Group 3 (10): Order Book Imbalance L1..L10: (Vb_i - Va_i) / (Vb_i + Va_i)
      Group 4 ( 5): log1p cumulative Bid/Ask volumes at L5 & L10 (4) + cum_obi_10 (1)
      Group 5 ( 4): short-term causal time diffs normalized by spread_1:
                    mid_diff_1, mid_diff_5, mid_diff_10 + log1p(dt_us)
    """
    n = len(rth)
    bid_p = rth[[f"bid_price_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ask_p = rth[[f"ask_price_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    bid_v = rth[[f"bid_volume_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ask_v = rth[[f"ask_volume_{i}" for i in range(1, 11)]].to_numpy(dtype=np.float64)
    ts_ns = rth["timestamp_ns"].to_numpy(dtype=np.int64)
    prev_mid = rth["prev_mid"].to_numpy(dtype=np.float64)

    deltas = -prev_mid.copy()
    deltas[0] = 0.0
    spread_1 = np.maximum(ask_p[:, 0] - bid_p[:, 0], EPS)

    feat_list: list[np.ndarray] = []
    names: list[str] = []

    # --- Group 1 (40): base LOB levels (centered prices + log-compressed volumes) ---
    feat_list.append(bid_p)
    names.extend([f"bid_price_{i}" for i in range(1, 11)])
    feat_list.append(ask_p)
    names.extend([f"ask_price_{i}" for i in range(1, 11)])
    feat_list.append(np.log1p(np.maximum(bid_v, 0.0)))
    names.extend([f"log_bid_vol_{i}" for i in range(1, 11)])
    feat_list.append(np.log1p(np.maximum(ask_v, 0.0)))
    names.extend([f"log_ask_vol_{i}" for i in range(1, 11)])

    # --- Group 2 (5): explicit spreads L1..L5 ---
    spreads_5 = ask_p[:, :5] - bid_p[:, :5]
    feat_list.append(spreads_5)
    names.extend([f"spread_{i}" for i in range(1, 6)])

    # --- Group 3 (10): Order Book Imbalance L1..L10 ---
    obi_10 = (bid_v - ask_v) / (bid_v + ask_v + EPS)
    feat_list.append(obi_10)
    names.extend([f"obi_lvl_{i}" for i in range(1, 11)])

    # --- Group 4 (5): cumulative Bid/Ask volumes (L5, L10) + cumulative OBI L10 ---
    cum_bid_v = np.cumsum(bid_v, axis=1)
    cum_ask_v = np.cumsum(ask_v, axis=1)
    for k in (5, 10):
        feat_list.append(np.log1p(np.maximum(cum_bid_v[:, k - 1], 0.0))[:, None])
        names.append(f"log_cum_bid_vol_{k}")
        feat_list.append(np.log1p(np.maximum(cum_ask_v[:, k - 1], 0.0))[:, None])
        names.append(f"log_cum_ask_vol_{k}")
    cum_obi_10 = (cum_bid_v[:, 9] - cum_ask_v[:, 9]) / (cum_bid_v[:, 9] + cum_ask_v[:, 9] + EPS)
    feat_list.append(cum_obi_10[:, None])
    names.append("cum_obi_10")

    # --- Group 5 (4): short-term causal time differences (1, 5, 10 ticks) + inter-tick dt ---
    feat_list.append((deltas / spread_1)[:, None])
    names.append("mid_diff_1_norm")
    for w in (5, 10):
        feat_list.append((_causal_rolling_sum(deltas, w) / spread_1)[:, None])
        names.append(f"mid_diff_{w}_norm")

    dt_us = np.zeros(n, dtype=np.float64)
    dt_us[1:] = np.maximum((ts_ns[1:] - ts_ns[:-1]) / 1e3, 0.0)
    feat_list.append(np.log1p(dt_us)[:, None])
    names.append("log_dt_us")

    feats = np.concatenate(feat_list, axis=1).astype(np.float32)
    assert feats.shape == (n, 64), f"Expected 64 features, got {feats.shape[1]}"
    assert len(names) == 64, f"Expected 64 names, got {len(names)}"
    return feats, names


def extract_features(rth: pd.DataFrame, feature_set: str = "compact64") -> Tuple[np.ndarray, list[str]]:
    """Dispatch feature extractor by name ('compact64', 'full96', or 'raw40')."""
    if feature_set == "compact64":
        return extract_features_compact64(rth)
    if feature_set == "full96":
        return extract_features_full96(rth)
    if feature_set == "raw40":
        return extract_features_raw40(rth)
    raise ValueError(
        f"Unknown feature_set='{feature_set}'. Expected 'compact64', 'full96', or 'raw40'."
    )
