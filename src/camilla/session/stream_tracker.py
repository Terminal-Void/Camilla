"""Causal streaming waveform filter for 60 FPS rigid-scrolling monitor traces.

Unlike zero-phase batch `sosfiltfilt` (whose right boundary morphs retroactively
as future samples arrive), this causal IIR streamer emits immutable per-frame
filtered points `(t_k, y_k)`. Combined with a continuous 60 FPS UI clock
`x = t_k - t_now` over a fixed `[-window_sec, 0]` axis, waveforms translate
smoothly from right to left like a clinical bedside monitor.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Optional

import numpy as np
from scipy import signal as sp_signal

from camilla.domain.models import BANDS, ExtractorKind, GridFrameSample, MonitoringChannel, TargetKind


@dataclass
class ScrollingTraceBundle:
    """Time-aligned immutable trace arrays for 60 FPS UI rendering."""

    channel_traces: dict[str, tuple[np.ndarray, np.ndarray]]
    global_trace: tuple[np.ndarray, np.ndarray]
    focus_bands: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    elapsed_sec: float = 0.0
    resp_ready: bool = False
    mayer_ready: bool = False


class CausalWaveformStreamer:
    """Stateful per-frame causal POS/CHROM + Butterworth IIR streamer."""

    def __init__(self, fs: float = 30.0, history_sec: float = BANDS.buffer_max_sec) -> None:
        self.fs = fs
        self.history_sec = history_sec
        self._lock = threading.Lock()
        self._dt_ema: float = 1.0 / fs
        self._build_filters(fs)

        self._grid_shape: Optional[tuple[int, int]] = None
        self._last_target_kind: TargetKind = TargetKind.NONE
        self._rgb_win: deque[np.ndarray] = deque(maxlen=max(12, int(round(1.6 * fs))))
        self._dc_ema: Optional[np.ndarray] = None

        self._zi_cardiac: Optional[np.ndarray] = None
        self._zi_resp: Optional[np.ndarray] = None
        self._zi_mayer: Optional[np.ndarray] = None

        self._rms_cardiac: Optional[np.ndarray] = None
        self._rms_resp: Optional[np.ndarray] = None
        self._rms_mayer: Optional[np.ndarray] = None

        # Ring of (timestamp, cardiac_norm_flat, resp_norm_flat, mayer_norm_flat, cov_flat)
        self._points: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()

    def _build_filters(self, fs: float) -> None:
        fs_c = float(np.clip(fs, 10.0, 90.0))
        self.fs = fs_c
        nyq = 0.48 * fs_c
        c_lo, c_hi = BANDS.cardiac_display_hz
        self._sos_cardiac = sp_signal.butter(2, [c_lo, min(c_hi, nyq)], btype="bandpass", fs=fs_c, output="sos")
        self._sos_resp = sp_signal.butter(2, list(BANDS.respiratory_hz), btype="bandpass", fs=fs_c, output="sos")
        self._sos_mayer = sp_signal.butter(2, list(BANDS.mayer_hz), btype="bandpass", fs=fs_c, output="sos")

    def clear(self) -> None:
        with self._lock:
            self._reset_unlocked(None)

    def _reset_unlocked(self, shape: Optional[tuple[int, int]]) -> None:
        self._grid_shape = shape
        self._last_target_kind = TargetKind.NONE
        self._rgb_win.clear()
        self._points.clear()
        self._dc_ema = None
        if shape is None:
            self._zi_cardiac = None
            self._zi_resp = None
            self._zi_mayer = None
            self._rms_cardiac = None
            self._rms_resp = None
            self._rms_mayer = None
            return

        n_cells = shape[0] * shape[1]
        # Start from rest: the input is ~0 at start-up, so a unit-step initial state would
        # only create a spurious transient that the peak-hold AGC would latch onto.
        self._zi_cardiac = np.zeros((self._sos_cardiac.shape[0], 2, n_cells), dtype=np.float64)
        self._zi_resp = np.zeros((self._sos_resp.shape[0], 2, n_cells), dtype=np.float64)
        self._zi_mayer = np.zeros((self._sos_mayer.shape[0], 2, n_cells), dtype=np.float64)

        self._rms_cardiac = np.full(n_cells, 0.05, dtype=np.float32)
        self._rms_resp = np.full(n_cells, 0.05, dtype=np.float32)
        self._rms_mayer = np.full(n_cells, 0.05, dtype=np.float32)

    def push(self, sample: GridFrameSample, extractor_kind: ExtractorKind) -> None:
        shape = sample.grid_rgb.shape[:2]
        n_cells = shape[0] * shape[1]

        with self._lock:
            if sample.target_kind == TargetKind.NONE or float(np.max(sample.skin_coverage)) <= 0.0:
                # Brief detector dropouts must not wipe the scrolling history;
                # stale history is discarded on the next push if the gap is long.
                return

            if self._grid_shape != shape or self._zi_cardiac is None:
                self._reset_unlocked(shape)
            elif self._last_target_kind != TargetKind.NONE and sample.target_kind != self._last_target_kind:
                self._reset_unlocked(shape)
            elif self._points and sample.timestamp - self._points[-1][0] > 1.0:
                self._reset_unlocked(shape)
            self._last_target_kind = sample.target_kind

            if self._points:
                dt = sample.timestamp - self._points[-1][0]
                if dt <= 0.0:
                    return
                if 0.008 <= dt <= 0.20:
                    self._dt_ema = 0.90 * self._dt_ema + 0.10 * dt
                    est_fs = 1.0 / self._dt_ema
                    # Re-tune IIR cutoffs if webcam drops to e.g. 15-20 FPS in dim evening light
                    if abs(est_fs - self.fs) / max(self.fs, 1.0) > 0.18:
                        self._build_filters(est_fs)
                        self._rgb_win = deque(self._rgb_win, maxlen=max(12, int(round(1.6 * self.fs))))
                        self._zi_cardiac = np.zeros((self._sos_cardiac.shape[0], 2, n_cells), dtype=np.float64)
                        self._zi_resp = np.zeros((self._sos_resp.shape[0], 2, n_cells), dtype=np.float64)
                        self._zi_mayer = np.zeros((self._sos_mayer.shape[0], 2, n_cells), dtype=np.float64)

            rgb_flat = sample.grid_rgb.reshape(n_cells, 3).astype(np.float32)
            cov_flat = sample.skin_coverage.reshape(n_cells).astype(np.float32)
            self._rgb_win.append(rgb_flat)

            # 1. Causal fast chrominance point over trailing 1.6s window
            if len(self._rgb_win) < 4:
                fast_raw = np.zeros(n_cells, dtype=np.float64)
            else:
                win_arr = np.stack(self._rgb_win, axis=0)  # (W, N, 3)
                means = np.maximum(win_arr.mean(axis=0, keepdims=True), 1.0)
                cn = win_arr / means
                if extractor_kind == ExtractorKind.CHROM:
                    xs = 3.0 * cn[:, :, 0] - 2.0 * cn[:, :, 1]
                    ys = 1.5 * cn[:, :, 0] + cn[:, :, 1] - 1.5 * cn[:, :, 2]
                    xs_z = xs - xs.mean(axis=0, keepdims=True)
                    ys_z = ys - ys.mean(axis=0, keepdims=True)
                    alpha = xs_z.std(axis=0) / (ys_z.std(axis=0) + 1e-6)
                    fast_raw = ((xs_z[-1] - alpha * ys_z[-1]) * 1000.0).astype(np.float64)
                else:
                    s1 = cn[:, :, 1] - cn[:, :, 2]
                    s2 = cn[:, :, 1] + cn[:, :, 2] - 2.0 * cn[:, :, 0]
                    s1_z = s1 - s1.mean(axis=0, keepdims=True)
                    s2_z = s2 - s2.mean(axis=0, keepdims=True)
                    alpha = s1_z.std(axis=0) / (s2_z.std(axis=0) + 1e-6)
                    fast_raw = (-(s1_z[-1] + alpha * s2_z[-1]) * 1000.0).astype(np.float64)

            # 2. Causal slow baseline chrominance point (preserving <0.5 Hz waves)
            if self._dc_ema is None:
                self._dc_ema = np.maximum(rgb_flat.copy(), 1.0)
                slow_raw = np.zeros(n_cells, dtype=np.float64)
            else:
                self._dc_ema = 0.992 * self._dc_ema + 0.008 * np.maximum(rgb_flat, 1.0)
                cn_s = rgb_flat / self._dc_ema
                slow_raw = (-((cn_s[:, 1] - cn_s[:, 2]) + 0.6 * (cn_s[:, 1] + cn_s[:, 2] - 2.0 * cn_s[:, 0])) * 1000.0).astype(np.float64)

            # 3. Single-step stateful causal IIR filtering
            assert self._zi_cardiac is not None and self._zi_resp is not None and self._zi_mayer is not None
            y_c, self._zi_cardiac = sp_signal.sosfilt(self._sos_cardiac, fast_raw[None, :], axis=0, zi=self._zi_cardiac)
            y_r, self._zi_resp = sp_signal.sosfilt(self._sos_resp, slow_raw[None, :], axis=0, zi=self._zi_resp)
            y_m, self._zi_mayer = sp_signal.sosfilt(self._sos_mayer, slow_raw[None, :], axis=0, zi=self._zi_mayer)

            yc_1d = y_c[0].astype(np.float32)
            yr_1d = y_r[0].astype(np.float32)
            ym_1d = y_m[0].astype(np.float32)

            # 4. Peak-hold AGC: instant attack, slow release -> never clips on start-up and
            #    keeps a steady visual scale (no jumping from per-window re-normalisation).
            assert self._rms_cardiac is not None and self._rms_resp is not None and self._rms_mayer is not None
            self._rms_cardiac = np.maximum(np.abs(yc_1d), self._rms_cardiac * 0.994)
            self._rms_resp = np.maximum(np.abs(yr_1d), self._rms_resp * 0.998)
            self._rms_mayer = np.maximum(np.abs(ym_1d), self._rms_mayer * 0.998)

            cn_out = np.clip(1.5 * yc_1d / np.maximum(self._rms_cardiac, 0.05), -2.4, 2.4)
            rn_out = np.clip(1.5 * yr_1d / np.maximum(self._rms_resp, 0.05), -2.4, 2.4)
            mn_out = np.clip(1.5 * ym_1d / np.maximum(self._rms_mayer, 0.05), -2.4, 2.4)

            self._points.append((sample.timestamp, cn_out, rn_out, mn_out, cov_flat))
            cutoff = sample.timestamp - self.history_sec
            while len(self._points) > 2 and self._points[0][0] < cutoff:
                self._points.popleft()

    def get_scrolling_traces(
        self,
        channels: list[MonitoringChannel],
        focus_channel_idx: int,
        now_ts: float,
        bvp_window_sec: float = 8.0,
        band_window_sec: float = 10.0,
    ) -> Optional[ScrollingTraceBundle]:
        """Project immutable causal history onto smooth 60 FPS scrolling X coordinates."""
        with self._lock:
            if len(self._points) < 3 or self._grid_shape is None:
                return None
            pts = list(self._points)
            rows, cols = self._grid_shape

        t_arr = np.array([p[0] for p in pts], dtype=np.float64)
        elapsed_sec = float(t_arr[-1] - t_arr[0])
        resp_ready = elapsed_sec >= BANDS.min_resp_sec
        mayer_ready = elapsed_sec >= BANDS.min_mayer_sec

        # Anchor smooth 60 FPS cursor closely to real wall-clock without drifting if paused
        latest_t = float(t_arr[-1])
        cursor_t = min(max(now_ts, latest_t), latest_t + 0.12)
        rel_all = (t_arr - cursor_t).astype(np.float32)

        c_mat = np.stack([p[1] for p in pts], axis=0)  # (T, N)
        r_mat = np.stack([p[2] for p in pts], axis=0)
        m_mat = np.stack([p[3] for p in pts], axis=0)
        cov_latest = pts[-1][4]

        bvp_mask = rel_all >= -bvp_window_sec
        band_mask = rel_all >= -band_window_sec
        t_bvp = rel_all[bvp_mask]
        t_band = rel_all[band_mask]

        # Global skin-weighted trace
        g_weights = np.where(cov_latest >= 0.25, cov_latest, 0.0)
        if float(np.sum(g_weights)) > 1e-5:
            g_weights = g_weights / float(np.sum(g_weights))
        else:
            g_weights = np.full_like(cov_latest, 1.0 / max(1, len(cov_latest)))
        global_y = np.tensordot(c_mat[bvp_mask], g_weights, axes=([1], [0]))

        ch_traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        focus_bands: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

        for idx, ch in enumerate(channels):
            cell_ids: list[int] = []
            w_list: list[float] = []
            for cell in sorted(ch.cells):
                if 0 <= cell.row < rows and 0 <= cell.col < cols:
                    cid = cell.row * cols + cell.col
                    cell_ids.append(cid)
                    w_list.append(max(float(cov_latest[cid]), 0.15))
            if not cell_ids:
                continue

            w_arr = np.array(w_list, dtype=np.float32)
            w_arr /= float(np.sum(w_arr))
            y_ch = np.tensordot(c_mat[bvp_mask][:, cell_ids], w_arr, axes=([1], [0]))
            ch_traces[ch.channel_id] = (t_bvp, y_ch)

            if idx == min(max(0, focus_channel_idx), len(channels) - 1):
                fc = np.tensordot(c_mat[band_mask][:, cell_ids], w_arr, axes=([1], [0]))
                fr = np.tensordot(r_mat[band_mask][:, cell_ids], w_arr, axes=([1], [0])) if resp_ready else np.zeros(0, dtype=np.float32)
                fm = np.tensordot(m_mat[band_mask][:, cell_ids], w_arr, axes=([1], [0])) if mayer_ready else np.zeros(0, dtype=np.float32)
                focus_bands = (t_band, fc, fr, fm)

        return ScrollingTraceBundle(
            channel_traces=ch_traces,
            global_trace=(t_bvp, global_y),
            focus_bands=focus_bands,
            elapsed_sec=elapsed_sec,
            resp_ready=resp_ready,
            mayer_ready=mayer_ready,
        )
