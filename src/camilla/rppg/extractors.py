"""Vectorized spatial rPPG pulse extractors (POS & CHROM).

Follows the Strategy pattern (`SpatialPulseExtractor`), mapping a 3D RGB history
tensor `(T, N_cells, 3)` into raw BVP waveforms `(T, N_cells)` with systolic
blood volume peaks oriented upward.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class SpatialPulseExtractor(ABC):
    """Abstract strategy for multi-cell optical pulse extraction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Display name of the extraction algorithm."""

    @abstractmethod
    def extract(self, rgb_seq: np.ndarray, fs: float = 30.0) -> np.ndarray:
        """Transform `(T, N_cells, 3)` RGB history into `(T, N_cells)` BVP signal."""


class POSExtractor(SpatialPulseExtractor):
    """Vectorized overlap-add Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME 2017)."""

    def __init__(self, window_sec: float = 1.6) -> None:
        self.window_sec = window_sec

    @property
    def name(self) -> str:
        return "POS (正交肤色投影)"

    def extract(self, rgb_seq: np.ndarray, fs: float = 30.0) -> np.ndarray:
        t_len, n_cells, _ = rgb_seq.shape
        win_len = max(12, min(t_len, int(round(self.window_sec * fs))))
        if t_len < 12:
            return np.zeros((t_len, n_cells), dtype=np.float32)

        rgb = rgb_seq.astype(np.float32)
        windows = sliding_window_view(rgb, window_shape=win_len, axis=0)
        means = np.maximum(windows.mean(axis=-1, keepdims=True), 1.0)
        cn = windows / means

        r_n = cn[:, :, 0, :]
        g_n = cn[:, :, 1, :]
        b_n = cn[:, :, 2, :]

        s1 = g_n - b_n
        s2 = g_n + b_n - 2.0 * r_n

        alpha = s1.std(axis=-1, keepdims=True) / (s2.std(axis=-1, keepdims=True) + 1e-7)
        h_win = -(s1 + alpha * s2)
        h_win = h_win - h_win.mean(axis=-1, keepdims=True)

        out = np.zeros((t_len, n_cells), dtype=np.float32)
        counts = np.zeros((t_len, 1), dtype=np.float32)
        num_win = h_win.shape[0]
        for k in range(win_len):
            out[k : k + num_win, :] += h_win[:, :, k]
            counts[k : k + num_win, 0] += 1.0

        out /= np.maximum(counts, 1.0)
        return (out * 1000.0).astype(np.float32)


class CHROMExtractor(SpatialPulseExtractor):
    """Vectorized overlap-add Chrominance rPPG (De Haan & Jeanne, IEEE TBME 2013)."""

    def __init__(self, window_sec: float = 1.6) -> None:
        self.window_sec = window_sec

    @property
    def name(self) -> str:
        return "CHROM (色度差分投影)"

    def extract(self, rgb_seq: np.ndarray, fs: float = 30.0) -> np.ndarray:
        t_len, n_cells, _ = rgb_seq.shape
        win_len = max(12, min(t_len, int(round(self.window_sec * fs))))
        if t_len < 12:
            return np.zeros((t_len, n_cells), dtype=np.float32)

        rgb = rgb_seq.astype(np.float32)
        windows = sliding_window_view(rgb, window_shape=win_len, axis=0)
        means = np.maximum(windows.mean(axis=-1, keepdims=True), 1.0)
        cn = windows / means

        r_n = cn[:, :, 0, :]
        g_n = cn[:, :, 1, :]
        b_n = cn[:, :, 2, :]

        xs = 3.0 * r_n - 2.0 * g_n
        ys = 1.5 * r_n + g_n - 1.5 * b_n

        alpha = xs.std(axis=-1, keepdims=True) / (ys.std(axis=-1, keepdims=True) + 1e-7)
        h_win = xs - alpha * ys
        h_win = h_win - h_win.mean(axis=-1, keepdims=True)

        out = np.zeros((t_len, n_cells), dtype=np.float32)
        counts = np.zeros((t_len, 1), dtype=np.float32)
        num_win = h_win.shape[0]
        for k in range(win_len):
            out[k : k + num_win, :] += h_win[:, :, k]
            counts[k : k + num_win, 0] += 1.0

        out /= np.maximum(counts, 1.0)
        return (out * 1000.0).astype(np.float32)
