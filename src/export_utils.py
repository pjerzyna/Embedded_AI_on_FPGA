"""Universal dataset loaders for PyTorch, QKeras/Keras (hls4ml), and XGBoost (Conifer).

Works transparently with both `.npz` export formats produced by `scripts/prepare_dataset.py`:
  - format="compact": zero-copy rows + anchors + labels (small disk/RAM footprint, scales to all 5 stocks)
  - format="windows": pre-materialized (N, T, C) arrays + labels (direct NumPy indexing)
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

from .data import LOBWindowDataset, make_dataloaders


def _load_meta(npz_path: str, npz_obj) -> Dict[str, object]:
    meta_json = npz_obj["meta_json"].item()
    return json.loads(str(meta_json))


def materialize_windows(
    features: np.ndarray,
    anchors: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Materialize (N, T, C) float32 sliding windows from compact rows + anchor indices."""
    offsets = np.arange(-window_size + 1, 1, dtype=np.int64)
    idx_2d = anchors[:, None] + offsets[None, :]
    return np.ascontiguousarray(features[idx_2d], dtype=np.float32)


def load_for_pytorch(
    npz_path: str,
    batch_size: int = 512,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    """Load exported dataset directly into PyTorch DataLoaders yielding (B, T, C) and (B,).

    Returns:
      (train_loader, val_loader, test_loader, meta)
    """
    d = np.load(npz_path, allow_pickle=False)
    meta = _load_meta(npz_path, d)
    fmt = str(d["format"].item())
    T = int(meta["window_size"])

    if fmt == "compact":
        train_ds = LOBWindowDataset(d["train_X_rows"], d["train_y_rows"], d["train_anchors"], T)
        val_ds = LOBWindowDataset(d["val_X_rows"], d["val_y_rows"], d["val_anchors"], T)
        test_ds = LOBWindowDataset(d["test_X_rows"], d["test_y_rows"], d["test_anchors"], T)
        train_loader, val_loader, test_loader = make_dataloaders(
            train_ds, val_ds, test_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return train_loader, val_loader, test_loader, meta

    if fmt == "windows":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        def _make(x_arr, y_arr, shuffle):
            ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr.astype(np.int64)))
            return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)

        return (
            _make(d["X_train"], d["y_train"], True),
            _make(d["X_val"], d["y_val"], False),
            _make(d["X_test"], d["y_test"], False),
            meta,
        )

    raise ValueError(f"Unsupported export format '{fmt}' in {npz_path}")


class _CompactWindowSequence:
    """Zero-copy mini-batch generator yielding (B, T, C) float32 & (B,) int32 for Keras/QKeras."""

    def __init__(
        self,
        X_rows: np.ndarray,
        y_rows: np.ndarray,
        anchors: np.ndarray,
        window_size: int,
        batch_size: int = 512,
        shuffle: bool = False,
        one_hot: bool = False,
        seed: int = 3407,
    ) -> None:
        self.X_rows = np.ascontiguousarray(X_rows, dtype=np.float32)
        self.y_rows = np.ascontiguousarray(y_rows, dtype=np.int32)
        self.anchors = np.ascontiguousarray(anchors, dtype=np.int64)
        self.window_size = int(window_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.one_hot = bool(one_hot)
        self._offsets = np.arange(-self.window_size + 1, 1, dtype=np.int64)
        self._rng = np.random.default_rng(seed)
        self._order = np.arange(len(self.anchors), dtype=np.int64)
        if self.shuffle:
            self._rng.shuffle(self._order)

    def __len__(self) -> int:
        return int(np.ceil(len(self.anchors) / self.batch_size))

    def __getitem__(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        start = batch_idx * self.batch_size
        end = min(start + self.batch_size, len(self.anchors))
        sel = self._order[start:end]
        t = self.anchors[sel]
        x = self.X_rows[t[:, None] + self._offsets[None, :]]
        y = self.y_rows[t]
        if self.one_hot:
            y_oh = np.zeros((len(y), 3), dtype=np.float32)
            y_oh[np.arange(len(y)), y] = 1.0
            return x, y_oh
        return x, y

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self._rng.shuffle(self._order)


def _wrap_keras_sequence(seq_cls):
    """If Keras/TensorFlow is installed, subclass keras.utils.Sequence so model.fit() accepts it natively."""
    try:
        from tensorflow.keras.utils import Sequence  # type: ignore
    except ImportError:
        try:
            from keras.utils import Sequence  # type: ignore
        except ImportError:
            return seq_cls

    class KerasLOBSequence(seq_cls, Sequence):
        pass

    return KerasLOBSequence


def load_for_keras(
    npz_path: str,
    batch_size: int = 512,
    as_arrays: bool = False,
    one_hot: bool = False,
    seed: int = 3407,
):
    """Load exported dataset for QKeras / Keras / hls4ml.

    Parameters:
      as_arrays=False (default): returns zero-copy Keras Sequence generators
          (train_seq, val_seq, test_seq, meta) yielding (B, T, C) float32 batches.
      as_arrays=True: materializes full NumPy arrays
          ((X_train, y_train), (X_val, y_val), (X_test, y_test), meta) of shape (N, T, C).
      one_hot=True: converts integer labels {0, 1, 2} to one-hot float32 (N, 3).
    """
    d = np.load(npz_path, allow_pickle=False)
    meta = _load_meta(npz_path, d)
    fmt = str(d["format"].item())
    T = int(meta["window_size"])

    def _to_oh(y: np.ndarray) -> np.ndarray:
        if not one_hot:
            return y.astype(np.int32)
        oh = np.zeros((len(y), 3), dtype=np.float32)
        oh[np.arange(len(y)), y] = 1.0
        return oh

    if fmt == "windows":
        X_tr, y_tr = d["X_train"], _to_oh(d["y_train"])
        X_va, y_va = d["X_val"], _to_oh(d["y_val"])
        X_te, y_te = d["X_test"], _to_oh(d["y_test"])
        return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), meta

    if fmt == "compact":
        if as_arrays:
            X_tr = materialize_windows(d["train_X_rows"], d["train_anchors"], T)
            y_tr = _to_oh(d["train_y_rows"][d["train_anchors"]])
            X_va = materialize_windows(d["val_X_rows"], d["val_anchors"], T)
            y_va = _to_oh(d["val_y_rows"][d["val_anchors"]])
            X_te = materialize_windows(d["test_X_rows"], d["test_anchors"], T)
            y_te = _to_oh(d["test_y_rows"][d["test_anchors"]])
            return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), meta

        SeqCls = _wrap_keras_sequence(_CompactWindowSequence)
        tr_seq = SeqCls(d["train_X_rows"], d["train_y_rows"], d["train_anchors"], T, batch_size, True, one_hot, seed)
        va_seq = SeqCls(d["val_X_rows"], d["val_y_rows"], d["val_anchors"], T, batch_size, False, one_hot, seed)
        te_seq = SeqCls(d["test_X_rows"], d["test_y_rows"], d["test_anchors"], T, batch_size, False, one_hot, seed)
        return tr_seq, va_seq, te_seq, meta

    raise ValueError(f"Unsupported export format '{fmt}' in {npz_path}")


def _windows_to_tabular(
    X_rows: Optional[np.ndarray],
    anchors: Optional[np.ndarray],
    X_win: Optional[np.ndarray],
    window_size: int,
    mode: str,
    chunk_size: int = 100_000,
) -> np.ndarray:
    """Convert (N, T, C) windows into 2D tabular matrix for XGBoost / Conifer (memory-safe)."""
    if mode == "last":
        if X_win is not None:
            return np.ascontiguousarray(X_win[:, -1, :], dtype=np.float32)
        assert X_rows is not None and anchors is not None
        return np.ascontiguousarray(X_rows[anchors], dtype=np.float32)

    if X_win is not None:
        if mode == "flatten":
            return np.ascontiguousarray(X_win.reshape(len(X_win), -1), dtype=np.float32)
        if mode == "last_plus_stats":
            last = X_win[:, -1, :]
            mean = X_win.mean(axis=1)
            delta = last - X_win[:, 0, :]
            return np.ascontiguousarray(np.concatenate([last, mean, delta], axis=1), dtype=np.float32)
        raise ValueError(f"Unknown tabular mode='{mode}'.")

    assert X_rows is not None and anchors is not None
    n = len(anchors)
    c = X_rows.shape[1]
    if mode == "flatten":
        out = np.empty((n, window_size * c), dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            w = materialize_windows(X_rows, anchors[s:e], window_size)
            out[s:e] = w.reshape(e - s, -1)
        return out
    if mode == "last_plus_stats":
        # Chunked computation avoids materializing an (N, T, C) temporary (saves ~8.6 GB on all5!)
        out = np.empty((n, 3 * c), dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            w = materialize_windows(X_rows, anchors[s:e], window_size)
            last = w[:, -1, :]
            out[s:e, :c] = last
            out[s:e, c : 2 * c] = w.mean(axis=1)
            out[s:e, 2 * c :] = last - w[:, 0, :]
        return out

    raise ValueError(f"Unknown tabular mode='{mode}'. Expected 'last', 'last_plus_stats', or 'flatten'.")


def load_for_xgboost(
    npz_path: str,
    mode: str = "last_plus_stats",
):
    """Load exported dataset as 2D (N, D) float32 matrices ready for XGBoost / Conifer.

    Modes:
      - "last":            (N, C)       — latest tick in window (smallest FPGA Conifer footprint)
      - "last_plus_stats": (N, 3 * C)   — last tick + window mean + (last - first) delta
      - "flatten":         (N, T * C)   — full flattened (10, C) window

    Returns:
      ((X_train, y_train), (X_val, y_val), (X_test, y_test), meta)
    """
    d = np.load(npz_path, allow_pickle=False)
    meta = _load_meta(npz_path, d)
    fmt = str(d["format"].item())
    T = int(meta["window_size"])

    if fmt == "windows":
        X_tr = _windows_to_tabular(None, None, d["X_train"], T, mode)
        y_tr = d["y_train"].astype(np.int32)
        X_va = _windows_to_tabular(None, None, d["X_val"], T, mode)
        y_va = d["y_val"].astype(np.int32)
        X_te = _windows_to_tabular(None, None, d["X_test"], T, mode)
        y_te = d["y_test"].astype(np.int32)
        return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), meta

    if fmt == "compact":
        X_tr = _windows_to_tabular(d["train_X_rows"], d["train_anchors"], None, T, mode)
        y_tr = d["train_y_rows"][d["train_anchors"]].astype(np.int32)
        X_va = _windows_to_tabular(d["val_X_rows"], d["val_anchors"], None, T, mode)
        y_va = d["val_y_rows"][d["val_anchors"]].astype(np.int32)
        X_te = _windows_to_tabular(d["test_X_rows"], d["test_anchors"], None, T, mode)
        y_te = d["test_y_rows"][d["test_anchors"]].astype(np.int32)
        return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), meta

    raise ValueError(f"Unsupported export format '{fmt}' in {npz_path}")


def dataset_info(npz_path: str) -> Dict[str, object]:
    """Read metadata from an exported .npz bundle without loading feature arrays."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(npz_path)
    with np.load(npz_path, allow_pickle=False) as d:
        return _load_meta(npz_path, d)
