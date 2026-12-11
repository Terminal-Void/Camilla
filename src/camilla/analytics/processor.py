"""Spatial perfusion, consensus harmonic HR estimation, phase-lag, and liveness analytics."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from scipy import signal as sp_signal

from camilla.domain.models import (
    AnalyticsSnapshot,
    BandSignals,
    ChannelTelemetry,
    MonitoringChannel,
    TargetKind,
    TissueState,
    ToolboxState,
)
from camilla.rppg.extractors import SpatialPulseExtractor


def _parabolic_peak_freq(freqs: np.ndarray, spectrum: np.ndarray, idx: int) -> float:
    """Sub-bin quadratic interpolation around discrete spectral peak `idx`."""
    if idx <= 0 or idx >= len(spectrum) - 1:
        return float(freqs[idx])
    y0 = float(np.log(max(spectrum[idx - 1], 1e-12)))
    y1 = float(np.log(max(spectrum[idx], 1e-12)))
    y2 = float(np.log(max(spectrum[idx + 1], 1e-12)))
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return float(freqs[idx])
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    df = float(freqs[1] - freqs[0])
    return float(freqs[idx]) + delta * df


def _fundamental_from_psd(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_min: float = 0.78,
    f_max: float = 2.65,
    prior_f0_hz: Optional[float] = None,
) -> tuple[float, float]:
    """Resolve the fundamental heart frequency (Hz) and its SNR (dB) from a PSD.

    Harmonic-comb score for a candidate `f`:
        S(f) = P(f) + 0.5 * P(2f) - 0.5 * P(f/2)
    A true fundamental has energy at 2f (dicrotic harmonic) but none at f/2, while
    a mistaken 2nd-harmonic candidate has strong energy at f/2 and is penalised.
    An optional weak prior around the previously tracked rate favours continuity
    (suppresses sudden x2 / x0.5 jumps) without preventing real rate changes.
    """
    band = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(band):
        return 0.0, -15.0

    band_indices = np.where(band)[0]
    f_band = freqs[band_indices]
    p_band = psd[band_indices].astype(np.float64)
    p_max = float(np.max(p_band))
    if p_max <= 1e-12:
        return 0.0, -15.0

    p_2f = np.interp(2.0 * f_band, freqs, psd, left=0.0, right=0.0)
    p_half = np.interp(0.5 * f_band, freqs, psd, left=0.0, right=0.0)
    score = p_band + 0.5 * p_2f - 0.5 * p_half

    if prior_f0_hz is not None and prior_f0_hz > 0.6:
        score = score * (0.6 + 0.4 * np.exp(-(((f_band - prior_f0_hz) / 0.22) ** 2)))

    peak_global_idx = int(band_indices[int(np.argmax(score))])
    f0_hz = _parabolic_peak_freq(freqs, psd, peak_global_idx)

    # Narrowband harmonic SNR (f0 + 2*f0 vs the rest of the cardiac/noise band)
    sig_mask = ((np.abs(freqs - f0_hz) <= 0.13) | (np.abs(freqs - 2.0 * f0_hz) <= 0.15)) & (freqs >= 0.65)
    noise_mask = (freqs >= 0.50) & (freqs <= 4.00) & (~sig_mask)
    p_sig = float(np.sum(psd[sig_mask])) + 1e-12
    p_noise = float(np.sum(psd[noise_mask])) + 1e-12
    snr_db = float(10.0 * np.log10(p_sig / p_noise))
    return f0_hz, snr_db


class MultiBandFilterBank:
    """Zero-phase Butterworth SOS filter bank for physiological frequency bands."""

    def __init__(self, fs: float = 30.0) -> None:
        self.fs = fs
        self._sos_cardiac = sp_signal.butter(3, [0.75, 2.80], btype="bandpass", fs=fs, output="sos")
        self._sos_resp = sp_signal.butter(2, [0.15, 0.45], btype="bandpass", fs=fs, output="sos")
        self._sos_mayer = sp_signal.butter(2, [0.05, 0.15], btype="bandpass", fs=fs, output="sos")

    def filter_cardiac_matrix(self, raw_bvp: np.ndarray) -> np.ndarray:
        if raw_bvp.shape[0] < 36:
            return np.zeros_like(raw_bvp, dtype=np.float32)
        detrended = sp_signal.detrend(raw_bvp, axis=0)
        return sp_signal.sosfiltfilt(self._sos_cardiac, detrended, axis=0).astype(np.float32)

    def decompose_bands(
        self,
        timestamps: np.ndarray,
        cardiac_source_1d: np.ndarray,
        full_window_hemo_1d: Optional[np.ndarray] = None,
    ) -> BandSignals:
        n = len(cardiac_source_1d)
        rel_t = (timestamps - timestamps[-1]).astype(np.float32) if n > 0 else np.zeros(0, dtype=np.float32)
        if n < 45:
            z = np.zeros(n, dtype=np.float32)
            return BandSignals(timestamps=rel_t, cardiac=z, respiratory=z.copy(), mayer=z.copy())

        sig_fast = sp_signal.detrend(cardiac_source_1d.astype(np.float64))
        low_src = full_window_hemo_1d if full_window_hemo_1d is not None else cardiac_source_1d
        sig_slow = sp_signal.detrend(low_src.astype(np.float64))

        cardiac = sp_signal.sosfiltfilt(self._sos_cardiac, sig_fast).astype(np.float32)
        resp = sp_signal.sosfiltfilt(self._sos_resp, sig_slow).astype(np.float32) if n >= 90 else np.zeros(n, dtype=np.float32)
        mayer = sp_signal.sosfiltfilt(self._sos_mayer, sig_slow).astype(np.float32) if n >= 150 else np.zeros(n, dtype=np.float32)
        return BandSignals(timestamps=rel_t, cardiac=cardiac, respiratory=resp, mayer=mayer)


class SpatialPhysiologyAnalyzer:
    """Computes spatial perfusion maps, consensus HR, Hilbert phase lag, and channel metrics."""

    # Frequency resolution is ~1/T: below ~8 s a heart-rate readout is not trustworthy,
    # and respiration (0.15-0.45 Hz) needs at least ~2 cycles.
    MIN_WINDOW_SEC = 8.0
    MIN_RESP_WINDOW_SEC = 12.0

    def __init__(self, fs: float = 30.0) -> None:
        self.fs = fs
        self.filters = MultiBandFilterBank(fs=fs)
        self._bpm_history: deque[float] = deque(maxlen=5)
        self._smoothed_bpm: Optional[float] = None

    def reset_tracker(self) -> None:
        self._bpm_history.clear()
        self._smoothed_bpm = None

    @staticmethod
    def _full_window_chrominance(rgb_1d: np.ndarray) -> np.ndarray:
        dc = np.maximum(np.mean(rgb_1d, axis=0, keepdims=True), 1.0)
        cn = rgb_1d / dc
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = float(np.std(s1)) / (float(np.std(s2)) + 1e-7)
        return (-(s1 + alpha * s2) * 1000.0).astype(np.float32)

    def _estimate_spatial_consensus_hr(
        self,
        cardiac_all: np.ndarray,
        cov_flat: np.ndarray,
    ) -> tuple[float, float]:
        """Stack SQI-weighted PSDs across all active skin grid cells to find true fundamental HR."""
        t_len, _ = cardiac_all.shape
        skin_idx = np.where(cov_flat >= 0.30)[0]
        if len(skin_idx) == 0 or t_len < 45:
            return 0.0, -15.0

        cells_sig = cardiac_all[:, skin_idx]
        stds = np.std(cells_sig, axis=0, keepdims=True)
        valid_cols = (stds[0] > 1e-6)
        if not np.any(valid_cols):
            return 0.0, -15.0

        cells_unit = cells_sig[:, valid_cols] / stds[:, valid_cols]
        cov_valid = cov_flat[skin_idx][valid_cols]

        nfft = max(2048, t_len * 4)
        win = np.hanning(t_len)[:, None].astype(np.float32)
        specs = np.abs(np.fft.rfft(cells_unit * win, n=nfft, axis=0)) ** 2  # (F, M)
        freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)

        band = (freqs >= 0.78) & (freqs <= 2.65)
        band_pow = specs[band, :]
        # Weight each cell by squared spectral concentration so noisy border cells vanish
        concentration = np.max(band_pow, axis=0) / (np.sum(band_pow, axis=0) + 1e-9)
        cell_weights = cov_valid * (concentration ** 2)
        w_sum = float(np.sum(cell_weights))
        if w_sum <= 1e-9:
            return 0.0, -15.0

        consensus_psd = np.tensordot(specs, cell_weights / w_sum, axes=([1], [0]))
        prior = (self._smoothed_bpm / 60.0) if self._smoothed_bpm else None
        f0_hz, snr_db = _fundamental_from_psd(freqs, consensus_psd, prior_f0_hz=prior)
        raw_bpm = f0_hz * 60.0

        if raw_bpm > 0.0 and snr_db >= -3.0:
            self._bpm_history.append(raw_bpm)
            med_bpm = float(np.median(self._bpm_history))
            if self._smoothed_bpm is None:
                self._smoothed_bpm = med_bpm
            else:
                # Smooth physiological transition
                delta = np.clip(med_bpm - self._smoothed_bpm, -6.0, 6.0)
                self._smoothed_bpm = float(self._smoothed_bpm + 0.45 * delta)
            return self._smoothed_bpm, snr_db

        return raw_bpm, snr_db

    def _estimate_respiration_rpm(self, resp_sig: np.ndarray) -> float:
        if len(resp_sig) < 90 or float(np.std(resp_sig)) < 1e-7:
            return 0.0
        nfft = max(2048, len(resp_sig) * 4)
        freqs, psd = sp_signal.welch(resp_sig, fs=self.fs, nperseg=len(resp_sig), nfft=nfft)
        band = (freqs >= 0.15) & (freqs <= 0.45)
        if not np.any(band):
            return 0.0
        idx = int(np.where(band)[0][int(np.argmax(psd[band]))])
        return _parabolic_peak_freq(freqs, psd, idx) * 60.0

    def _vectorized_cell_snr(self, cardiac_mat: np.ndarray, f_hr_hz: float) -> np.ndarray:
        t_len, n_cells = cardiac_mat.shape
        if t_len < 45 or f_hr_hz <= 0.0:
            return np.full(n_cells, -15.0, dtype=np.float32)

        win = np.hanning(t_len)[:, None].astype(np.float32)
        spec = np.abs(np.fft.rfft(cardiac_mat * win, axis=0)) ** 2
        freqs = np.fft.rfftfreq(t_len, d=1.0 / self.fs)

        sig_mask = (np.abs(freqs - f_hr_hz) <= 0.14) | (np.abs(freqs - 2.0 * f_hr_hz) <= 0.16)
        noise_mask = (freqs >= 0.50) & (freqs <= 4.00) & (~sig_mask)
        p_sig = np.sum(spec[sig_mask, :], axis=0) + 1e-12
        p_noise = np.sum(spec[noise_mask, :], axis=0) + 1e-12
        return (10.0 * np.log10(p_sig / p_noise)).astype(np.float32)

    def analyze(
        self,
        timestamps: np.ndarray,
        rgb_grid_seq: np.ndarray,
        skin_coverage_latest: np.ndarray,
        target_kind: TargetKind,
        target_label: str,
        fps: float,
        extractor: SpatialPulseExtractor,
        selected_channels: list[MonitoringChannel],
        toolbox_state: Optional[ToolboxState] = None,
    ) -> AnalyticsSnapshot:
        t_len, rows, cols, _ = rgb_grid_seq.shape
        n_cells = rows * cols
        tb = toolbox_state or ToolboxState()
        buf_sec = float(timestamps[-1] - timestamps[0]) if t_len >= 2 else 0.0

        if target_kind == TargetKind.NONE or t_len < 45 or buf_sec < self.MIN_WINDOW_SEC:
            if target_kind == TargetKind.NONE:
                self.reset_tracker()
            if target_kind == TargetKind.NONE:
                status = "未检测到目标"
            else:
                status = f"信号预热采集中 ({buf_sec:.1f}/{self.MIN_WINDOW_SEC:.0f}s)..."
            zeros_2d = np.zeros((rows, cols), dtype=np.float32)
            return AnalyticsSnapshot(
                timestamp=float(timestamps[-1]) if t_len > 0 else 0.0,
                grid_rows=rows,
                grid_cols=cols,
                buffer_seconds=buf_sec,
                fps=fps,
                target_kind=target_kind,
                target_label=target_label,
                liveness_status=status,
                is_living_skin=False,
                global_bpm=0.0,
                respiration_rpm=0.0,
                global_snr_db=-15.0,
                global_plv=0.0,
                skin_coverage_map=skin_coverage_latest.copy(),
                perfusion_map=zeros_2d,
                phase_ms_map=zeros_2d.copy(),
                snr_db_map=np.full((rows, cols), -15.0, dtype=np.float32),
                tissue_state_map=np.zeros((rows, cols), dtype=np.int32),
                global_timestamps=np.zeros(0, dtype=np.float32),
                global_bvp_wave=np.zeros(0, dtype=np.float32),
                channels=[],
                toolbox=tb,
            )

        rgb_flat = rgb_grid_seq.reshape(t_len, n_cells, 3)
        cov_flat = skin_coverage_latest.reshape(n_cells)
        skin_mask = cov_flat >= 0.25

        # 1. Extract raw BVP across all cells & filter cardiac band
        raw_bvp_all = extractor.extract(rgb_flat, fs=self.fs)
        cardiac_all = self.filters.filter_cardiac_matrix(raw_bvp_all)

        # 2. Spatial Consensus Fundamental Heart Rate
        global_bpm, global_snr_db = self._estimate_spatial_consensus_hr(cardiac_all, cov_flat)
        f_hr_hz = global_bpm / 60.0

        # 3. Build SNR + coverage weighted global reference trace
        snr_flat = self._vectorized_cell_snr(cardiac_all, f_hr_hz)
        if np.any(skin_mask):
            snr_gain = np.clip(snr_flat + 4.0, 0.1, 16.0)
            weights = cov_flat * snr_gain * skin_mask.astype(np.float32)
            weights /= max(float(np.sum(weights)), 1e-6)
            global_rgb = np.tensordot(rgb_flat, weights, axes=([1], [0]))[:, None, :]
        else:
            global_rgb = np.mean(rgb_flat, axis=1, keepdims=True)

        global_raw = extractor.extract(global_rgb, fs=self.fs)[:, 0]
        global_slow = self._full_window_chrominance(global_rgb[:, 0, :])
        global_bands = self.filters.decompose_bands(timestamps, global_raw, global_slow)
        global_bvp = global_bands.cardiac
        resp_rpm = (
            self._estimate_respiration_rpm(global_bands.respiratory)
            if buf_sec >= self.MIN_RESP_WINDOW_SEC
            else 0.0
        )

        # 4. Spatial Perfusion Index & Hilbert Phase Lag (ms)
        pi_flat = (2.828 * np.std(cardiac_all, axis=0)).astype(np.float32) * np.clip(cov_flat, 0.0, 1.0)

        trim = max(6, t_len // 10)
        analytic_cells = sp_signal.hilbert(cardiac_all, axis=0)[trim:-trim, :]
        analytic_ref = sp_signal.hilbert(global_bvp)[trim:-trim, None]

        phase_diff = np.angle(analytic_cells) - np.angle(analytic_ref)
        complex_phasor = np.mean(np.exp(1j * phase_diff), axis=0)
        plv_flat = np.abs(complex_phasor).astype(np.float32)
        mean_phase_rad = np.angle(complex_phasor).astype(np.float32)

        if f_hr_hz >= 0.5:
            phase_ms_flat = (-mean_phase_rad / (2.0 * np.pi * f_hr_hz) * 1000.0).astype(np.float32)
            phase_ms_flat = np.clip(phase_ms_flat, -250.0, 250.0)
        else:
            phase_ms_flat = np.zeros(n_cells, dtype=np.float32)
        phase_ms_flat = np.where(skin_mask, phase_ms_flat, 0.0)

        # 5. Hemodynamic Liveness Classification
        tissue_flat = np.full(n_cells, int(TissueState.NON_SKIN), dtype=np.int32)
        perfused_cells = skin_mask & (snr_flat >= -1.8) & (plv_flat >= 0.36)
        tissue_flat[skin_mask & (~perfused_cells)] = int(TissueState.LOW_SIGNAL)
        tissue_flat[perfused_cells] = int(TissueState.PERFUSED)

        global_plv = float(np.mean(plv_flat[skin_mask])) if np.any(skin_mask) else 0.0
        perfused_ratio = float(np.sum(perfused_cells)) / max(1, int(np.sum(skin_mask)))
        is_living = bool(np.any(skin_mask) and global_snr_db >= -1.8 and perfused_ratio >= 0.22)

        if not np.any(skin_mask):
            liveness_status = "未检出有效皮肤像素"
        elif is_living:
            liveness_status = f"活体微循环已锁定 ({int(np.sum(perfused_cells))}/{int(np.sum(skin_mask))} 皮肤格同相搏动)"
        else:
            liveness_status = "皮肤色度检出 | 脉搏微弱或有晃动干扰"

        # 6. Selected Multi-Partition Channel Telemetries
        channel_telemetries: list[ChannelTelemetry] = []
        nfft = max(2048, t_len * 4)
        for ch in selected_channels:
            valid_indices: list[int] = []
            cell_weights: list[float] = []
            mean_cov = 0.0
            for cell in sorted(ch.cells):
                if 0 <= cell.row < rows and 0 <= cell.col < cols:
                    idx = cell.row * cols + cell.col
                    valid_indices.append(idx)
                    cell_weights.append(max(float(cov_flat[idx]), 0.10))
                    mean_cov += float(cov_flat[idx])
            if not valid_indices:
                continue
            mean_cov /= len(valid_indices)

            w_arr = np.array(cell_weights, dtype=np.float32)
            w_arr /= float(np.sum(w_arr))
            ch_rgb = np.tensordot(rgb_flat[:, valid_indices, :], w_arr, axes=([1], [0]))[:, None, :]
            ch_raw = extractor.extract(ch_rgb, fs=self.fs)[:, 0]
            ch_slow = self._full_window_chrominance(ch_rgb[:, 0, :])
            ch_bands = self.filters.decompose_bands(timestamps, ch_raw, ch_slow)
            ch_bvp = ch_bands.cardiac

            ch_analytic = sp_signal.hilbert(ch_bvp)[trim:-trim]
            ch_dphi = np.angle(ch_analytic) - np.angle(analytic_ref[:, 0])
            ch_phasor = np.mean(np.exp(1j * ch_dphi))
            ch_plv = float(np.abs(ch_phasor))
            ch_lag_ms = (
                float(-np.angle(ch_phasor) / (2.0 * np.pi * f_hr_hz) * 1000.0)
                if f_hr_hz >= 0.5
                else 0.0
            )

            nperseg = min(len(ch_bvp), int(8.0 * self.fs))
            psd_f, psd_p = sp_signal.welch(ch_bvp, fs=self.fs, nperseg=nperseg, nfft=nfft)
            # All skin regions share ONE heart: only look for this region's peak within
            # +-12 % of the global rate, so a noisy region can never report a x2 / x0.5 rate.
            if f_hr_hz >= 0.6:
                ch_f0, ch_snr = _fundamental_from_psd(
                    psd_f, psd_p, f_min=0.88 * f_hr_hz, f_max=1.12 * f_hr_hz
                )
                ch_bpm = ch_f0 * 60.0 if (mean_cov >= 0.18 and ch_snr >= -3.5) else 0.0
            else:
                ch_snr = -15.0
                ch_bpm = 0.0
            disp_m = (psd_f >= 0.10) & (psd_f <= 3.60)
            ch_pi = float(2.828 * np.std(ch_bvp)) * min(1.0, mean_cov / 0.25)

            channel_telemetries.append(
                ChannelTelemetry(
                    channel=ch,
                    timestamps=ch_bands.timestamps,
                    bvp_wave=ch_bvp,
                    bands=ch_bands,
                    psd_freqs_hz=psd_f[disp_m].astype(np.float32),
                    psd_power=psd_p[disp_m].astype(np.float32),
                    bpm=ch_bpm,
                    perfusion_index=ch_pi,
                    snr_db=ch_snr,
                    phase_lag_ms=ch_lag_ms,
                    plv=ch_plv,
                )
            )

        return AnalyticsSnapshot(
            timestamp=float(timestamps[-1]),
            grid_rows=rows,
            grid_cols=cols,
            buffer_seconds=buf_sec,
            fps=fps,
            target_kind=target_kind,
            target_label=target_label,
            liveness_status=liveness_status,
            is_living_skin=is_living,
            global_bpm=global_bpm,
            respiration_rpm=resp_rpm,
            global_snr_db=global_snr_db,
            global_plv=global_plv,
            skin_coverage_map=skin_coverage_latest.copy(),
            perfusion_map=pi_flat.reshape(rows, cols),
            phase_ms_map=phase_ms_flat.reshape(rows, cols),
            snr_db_map=snr_flat.reshape(rows, cols),
            tissue_state_map=tissue_flat.reshape(rows, cols),
            global_timestamps=global_bands.timestamps,
            global_bvp_wave=global_bvp,
            channels=channel_telemetries,
            toolbox=tb,
        )
