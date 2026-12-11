"""Spatial optical modulation (AC/DC), coherent whole-skin HR, narrowband LOO-PLV, and quality gates."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from scipy import signal as sp_signal

from camilla.domain.models import (
    BANDS,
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
    f_min: float = BANDS.hr_search_hz[0],
    f_max: float = BANDS.hr_search_hz[1],
    prior_f0_hz: Optional[float] = None,
) -> tuple[float, float]:
    """Resolve fundamental heart frequency (Hz) and standard in-band SNR (dB).

    Uses Harmonic-Comb scoring `S(f) = P(f) + 0.5 * P(2f) - 0.5 * P(f/2)` across
    the harmonic-preserving PSD (up to 5.2 Hz), while evaluating SNR within the
    standard rPPG cardiac band [0.65, 3.20] Hz (De Haan & Jeanne definition) so
    high-frequency 3.2-5.5 Hz camera shot noise does not artificially depress SNR.
    """
    band = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(band):
        return 0.0, -15.0

    band_indices = np.where(band)[0]
    f_band = freqs[band_indices]
    p_band = psd[band_indices].astype(np.float64)
    if float(np.max(p_band)) <= 1e-12:
        return 0.0, -15.0

    p_2f = np.interp(2.0 * f_band, freqs, psd, left=0.0, right=0.0)
    p_half = np.interp(0.5 * f_band, freqs, psd, left=0.0, right=0.0)
    score = p_band + 0.5 * p_2f - 0.5 * p_half

    if prior_f0_hz is not None and prior_f0_hz > 0.6:
        score = score * (0.65 + 0.35 * np.exp(-(((f_band - prior_f0_hz) / 0.25) ** 2)))

    peak_global_idx = int(band_indices[int(np.argmax(score))])
    f0_hz = _parabolic_peak_freq(freqs, psd, peak_global_idx)

    n_lo, n_hi = BANDS.noise_band_hz
    in_band = (freqs >= n_lo) & (freqs <= n_hi)
    sig_mask = in_band & ((np.abs(freqs - f0_hz) <= 0.15) | (np.abs(freqs - 2.0 * f0_hz) <= 0.16))
    noise_mask = in_band & (~sig_mask)
    p_sig = float(np.sum(psd[sig_mask])) + 1e-12
    p_noise = float(np.sum(psd[noise_mask])) + 1e-12
    snr_db = float(10.0 * np.log10(p_sig / p_noise))
    return f0_hz, snr_db


class MultiBandFilterBank:
    """Zero-phase Butterworth SOS filter bank aligned with `BANDS`."""

    def __init__(self, fs: float = 30.0) -> None:
        self.fs = fs
        self._sos_harmonic = sp_signal.butter(3, list(BANDS.cardiac_filter_hz), btype="bandpass", fs=fs, output="sos")
        self._sos_cardiac = sp_signal.butter(3, list(BANDS.cardiac_display_hz), btype="bandpass", fs=fs, output="sos")
        self._sos_resp = sp_signal.butter(2, list(BANDS.respiratory_hz), btype="bandpass", fs=fs, output="sos")
        self._sos_mayer = sp_signal.butter(2, list(BANDS.mayer_hz), btype="bandpass", fs=fs, output="sos")

    def filter_harmonic_matrix(self, raw_bvp: np.ndarray) -> np.ndarray:
        """Wide cardiac passband (0.70-5.20 Hz) preserving 2nd harmonics for HR comb."""
        if raw_bvp.shape[0] < 36:
            return np.zeros_like(raw_bvp, dtype=np.float32)
        return sp_signal.sosfiltfilt(self._sos_harmonic, sp_signal.detrend(raw_bvp, axis=0), axis=0).astype(np.float32)

    def filter_cardiac_matrix(self, raw_bvp: np.ndarray) -> np.ndarray:
        """Clean in-band cardiac passband (0.70-3.20 Hz) for waveforms & AC/DC."""
        if raw_bvp.shape[0] < 36:
            return np.zeros_like(raw_bvp, dtype=np.float32)
        return sp_signal.sosfiltfilt(self._sos_cardiac, sp_signal.detrend(raw_bvp, axis=0), axis=0).astype(np.float32)

    def filter_narrowband_matrix(self, raw_bvp: np.ndarray, f0_hz: float, half_bw: float = 0.35) -> np.ndarray:
        """Adaptive mono-component narrowband filter centered on `f0_hz` for clean Hilbert phase."""
        if raw_bvp.shape[0] < 36 or f0_hz < 0.5:
            return self.filter_cardiac_matrix(raw_bvp)
        lo = max(0.55, f0_hz - half_bw)
        hi = min(3.40, f0_hz + half_bw)
        if hi - lo < 0.25:
            return self.filter_cardiac_matrix(raw_bvp)
        sos_nb = sp_signal.butter(3, [lo, hi], btype="bandpass", fs=self.fs, output="sos")
        return sp_signal.sosfiltfilt(sos_nb, sp_signal.detrend(raw_bvp, axis=0), axis=0).astype(np.float32)

    def decompose_bands(
        self,
        timestamps: np.ndarray,
        cardiac_source_1d: np.ndarray,
        full_window_hemo_1d: Optional[np.ndarray] = None,
    ) -> BandSignals:
        n = len(cardiac_source_1d)
        rel_t = (timestamps - timestamps[-1]).astype(np.float32) if n > 0 else np.zeros(0, dtype=np.float32)
        span = float(timestamps[-1] - timestamps[0]) if n >= 2 else 0.0
        if n < 45:
            z = np.zeros(n, dtype=np.float32)
            return BandSignals(timestamps=rel_t, cardiac=z, respiratory=z.copy(), mayer=z.copy())

        sig_fast = sp_signal.detrend(cardiac_source_1d.astype(np.float64))
        low_src = full_window_hemo_1d if full_window_hemo_1d is not None else cardiac_source_1d
        sig_slow = sp_signal.detrend(low_src.astype(np.float64))

        cardiac = sp_signal.sosfiltfilt(self._sos_cardiac, sig_fast).astype(np.float32)

        resp_valid = span >= BANDS.min_resp_sec and n >= int(BANDS.min_resp_sec * self.fs * 0.9)
        mayer_valid = span >= BANDS.min_mayer_sec and n >= int(BANDS.min_mayer_sec * self.fs * 0.9)

        resp = sp_signal.sosfiltfilt(self._sos_resp, sig_slow).astype(np.float32) if resp_valid else np.zeros(n, dtype=np.float32)
        mayer = sp_signal.sosfiltfilt(self._sos_mayer, sig_slow).astype(np.float32) if mayer_valid else np.zeros(n, dtype=np.float32)
        return BandSignals(
            timestamps=rel_t,
            cardiac=cardiac,
            respiratory=resp,
            mayer=mayer,
            resp_valid=resp_valid,
            mayer_valid=mayer_valid,
        )


class SpatialPhysiologyAnalyzer:
    """Computes coherent whole-skin HR, narrowband LOO-PLV, AC/DC maps, and quality gates."""

    MIN_WINDOW_SEC = BANDS.min_hr_sec
    MIN_RESP_WINDOW_SEC = BANDS.min_resp_sec
    MIN_MAYER_WINDOW_SEC = BANDS.min_mayer_sec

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

    def _green_ac_dc_permille(self, green_mat: np.ndarray) -> np.ndarray:
        """Compute true optical Green-channel pulsatile AC/DC modulation (‰)."""
        dc = np.maximum(np.mean(green_mat, axis=0, keepdims=True), 1.0)
        rel_permille = -(green_mat / dc - 1.0) * 1000.0
        ac_cardiac = self.filters.filter_cardiac_matrix(rel_permille)
        return (2.828 * np.std(ac_cardiac, axis=0)).astype(np.float32)

    def _estimate_coherent_global_hr(self, global_harmonic_bvp: np.ndarray) -> tuple[float, float]:
        """Estimate global HR & in-band SNR from spatially-averaged whole-skin RGB.

        Coherent spatial averaging before POS/FFT reduces uncorrelated cell noise.
        Correlated illumination and motion remain in the pooled signal.
        """
        t_len = len(global_harmonic_bvp)
        if t_len < 45 or float(np.std(global_harmonic_bvp)) < 1e-7:
            return 0.0, -15.0

        nfft = max(2048, t_len * 4)
        win = np.hanning(t_len).astype(np.float32)
        psd = np.abs(np.fft.rfft(global_harmonic_bvp * win, n=nfft)) ** 2
        freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)

        prior = (self._smoothed_bpm / 60.0) if self._smoothed_bpm else None
        f0_hz, snr_db = _fundamental_from_psd(freqs, psd, prior_f0_hz=prior)
        return f0_hz * 60.0, snr_db

    def _smooth_valid_bpm(self, bpm: float) -> float:
        """Update the displayed rate only after the current window passes quality gates."""
        self._bpm_history.append(bpm)
        median_bpm = float(np.median(self._bpm_history))
        if self._smoothed_bpm is None:
            self._smoothed_bpm = median_bpm
        else:
            delta = np.clip(median_bpm - self._smoothed_bpm, -6.0, 6.0)
            self._smoothed_bpm = float(self._smoothed_bpm + 0.45 * delta)
        return self._smoothed_bpm

    def _estimate_respiration_rpm(self, resp_sig: np.ndarray) -> float:
        if len(resp_sig) < 90 or float(np.std(resp_sig)) < BANDS.min_resp_band_std:
            return 0.0
        nfft = max(2048, len(resp_sig) * 4)
        freqs, psd = sp_signal.welch(resp_sig, fs=self.fs, nperseg=len(resp_sig), nfft=nfft)
        r_lo, r_hi = BANDS.respiratory_hz
        band = (freqs >= r_lo) & (freqs <= r_hi)
        if not np.any(band):
            return 0.0
        idx = int(np.where(band)[0][int(np.argmax(psd[band]))])
        return _parabolic_peak_freq(freqs, psd, idx) * 60.0

    def _vectorized_cell_snr(self, cardiac_mat: np.ndarray, f_hr_hz: float) -> np.ndarray:
        """Per-cell in-band SNR (0.65-3.20 Hz) around the locked global heart frequency."""
        t_len, n_cells = cardiac_mat.shape
        if t_len < 45 or f_hr_hz <= 0.0:
            return np.full(n_cells, -15.0, dtype=np.float32)

        win = np.hanning(t_len)[:, None].astype(np.float32)
        spec = np.abs(np.fft.rfft(cardiac_mat * win, axis=0)) ** 2
        freqs = np.fft.rfftfreq(t_len, d=1.0 / self.fs)

        n_lo, n_hi = BANDS.noise_band_hz
        in_band = (freqs >= n_lo) & (freqs <= n_hi)
        sig_mask = in_band & ((np.abs(freqs - f_hr_hz) <= 0.15) | (np.abs(freqs - 2.0 * f_hr_hz) <= 0.16))
        noise_mask = in_band & (~sig_mask)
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
        mean_motion_level: float = 0.0,
        max_frame_gap_sec: float = 0.0,
    ) -> AnalyticsSnapshot:
        t_len_full, rows, cols, _ = rgb_grid_seq.shape
        n_cells = rows * cols
        tb = toolbox_state or ToolboxState()
        buf_sec = float(timestamps[-1] - timestamps[0]) if t_len_full >= 2 else 0.0

        if target_kind == TargetKind.NONE or t_len_full < 45 or buf_sec < self.MIN_WINDOW_SEC:
            if target_kind == TargetKind.NONE:
                self.reset_tracker()
            status = (
                "未检测到目标"
                if target_kind == TargetKind.NONE
                else f"信号预热采集中 ({buf_sec:.1f}/{self.MIN_WINDOW_SEC:.0f}s)..."
            )
            zeros_2d = np.zeros((rows, cols), dtype=np.float32)
            return AnalyticsSnapshot(
                timestamp=float(timestamps[-1]) if t_len_full > 0 else 0.0,
                grid_rows=rows,
                grid_cols=cols,
                buffer_seconds=buf_sec,
                fps=fps,
                target_kind=target_kind,
                target_label=target_label,
                signal_status=status,
                has_coherent_signal=False,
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

        rgb_full_flat = rgb_grid_seq.reshape(t_len_full, n_cells, 3)
        cov_flat = skin_coverage_latest.reshape(n_cells)
        skin_mask = cov_flat >= 0.25

        # Slice trailing 10 s for crisp cardiac analysis (avoids 25 s HRV spectral smearing
        # and lets transient blinks/motion clear in <=10 s), while keeping full 25 s for slow bands.
        n_cardiac = min(t_len_full, int(round(BANDS.cardiac_window_sec * self.fs)))
        ts_c = timestamps[-n_cardiac:]
        rgb_c = rgb_full_flat[-n_cardiac:]

        # 1. Pool valid skin RGB before POS/FFT to reduce uncorrelated pixel noise.
        if np.any(skin_mask):
            init_w = (cov_flat * skin_mask.astype(np.float32)).astype(np.float32)
            init_w /= max(float(np.sum(init_w)), 1e-6)
        else:
            init_w = np.full(n_cells, 1.0 / max(1, n_cells), dtype=np.float32)

        global_rgb_c = np.tensordot(rgb_c, init_w, axes=([1], [0]))[:, None, :]
        global_raw_c = extractor.extract(global_rgb_c, fs=self.fs)[:, 0]
        global_harm_c = self.filters.filter_harmonic_matrix(global_raw_c[:, None])[:, 0]

        candidate_bpm, global_snr_db = self._estimate_coherent_global_hr(global_harm_c)
        f_hr_hz = candidate_bpm / 60.0

        # 2. Per-cell extraction on trailing 10 s cardiac slice
        raw_bvp_all = extractor.extract(rgb_c, fs=self.fs)
        cardiac_all = self.filters.filter_cardiac_matrix(raw_bvp_all)
        snr_flat = self._vectorized_cell_snr(cardiac_all, f_hr_hz)

        # Refine spatial weights using per-cell SNR for LOO-PLV and slow-band pooling
        if np.any(skin_mask):
            snr_gain = np.clip(snr_flat + 5.0, 0.15, 16.0)
            weights = (cov_flat * snr_gain * skin_mask.astype(np.float32)).astype(np.float32)
            weights /= max(float(np.sum(weights)), 1e-6)
        else:
            weights = init_w

        # Full-window global trace for respiratory and low-frequency trends.
        global_rgb_full = np.tensordot(rgb_full_flat, weights, axes=([1], [0]))[:, None, :]
        global_raw_full = extractor.extract(global_rgb_full, fs=self.fs)[:, 0]
        global_slow_full = self._full_window_chrominance(global_rgb_full[:, 0, :])
        global_bands = self.filters.decompose_bands(timestamps, global_raw_full, global_slow_full)
        global_bvp = global_bands.cardiac
        resp_rpm = (
            self._estimate_respiration_rpm(global_bands.respiratory)
            if global_bands.resp_valid
            else 0.0
        )

        # 3. Unscaled Green-Channel Optical AC/DC Modulation (‰) — identical definition for map & channels
        ac_dc_raw_flat = self._green_ac_dc_permille(rgb_c[:, :, 1])
        ac_dc_map_flat = np.where(skin_mask, ac_dc_raw_flat, 0.0).astype(np.float32)
        global_ac_dc = float(self._green_ac_dc_permille(global_rgb_c[:, :, 1])[0])

        # 4. Adaptive Narrowband (f0 +- 0.35 Hz) Strict Leave-One-Out Hilbert PLV & Phase Offset
        # Narrowband filtering eliminates broadband sensor noise before Hilbert phase extraction.
        narrow_all = self.filters.filter_narrowband_matrix(raw_bvp_all, f_hr_hz)
        trim = max(6, n_cardiac // 10)
        z_cells = sp_signal.hilbert(narrow_all, axis=0)[trim:-trim, :]
        z_rms = np.sqrt(np.mean(np.abs(z_cells) ** 2, axis=0, keepdims=True)) + 1e-6
        z_unit = z_cells / z_rms
        z_global = np.sum(z_unit * weights[None, :], axis=1, keepdims=True)  # (M, 1)

        n_skin_cells = int(np.sum(skin_mask))
        loo_denom = 1.0 - weights
        has_indep_ref = skin_mask & (loo_denom > 0.08) & (n_skin_cells >= 2)
        z_loo = z_global - z_unit * weights[None, :]

        phase_diff = np.angle(z_cells) - np.angle(np.where(has_indep_ref[None, :], z_loo, 1.0 + 0.0j))
        complex_phasor = np.mean(np.exp(1j * phase_diff), axis=0)
        plv_flat = np.where(has_indep_ref, np.abs(complex_phasor), 0.0).astype(np.float32)
        mean_phase_rad = np.where(has_indep_ref, np.angle(complex_phasor), 0.0).astype(np.float32)

        if f_hr_hz >= 0.5:
            phase_ms_flat = (-mean_phase_rad / (2.0 * np.pi * f_hr_hz) * 1000.0).astype(np.float32)
            phase_ms_flat = np.clip(phase_ms_flat, -250.0, 250.0)
        else:
            phase_ms_flat = np.zeros(n_cells, dtype=np.float32)
        phase_valid_mask = has_indep_ref & (snr_flat >= -2.5)
        phase_ms_flat = np.where(phase_valid_mask, phase_ms_flat, 0.0)

        # 5. Heuristic Signal-Quality & Coherence Gates
        tissue_flat = np.full(n_cells, int(TissueState.NON_SKIN), dtype=np.int32)
        amp_ok_cells = (ac_dc_raw_flat >= BANDS.min_ac_dc_permille) & (ac_dc_raw_flat <= BANDS.max_ac_dc_permille)
        # Narrowband (0.7 Hz over ~8 s) pure-noise PLV floor is ~0.36; threshold 0.50 cleanly separates
        # uncorrelated noise (~0.36) from real dim-light skin (~0.75-0.95).
        coherent_cells = has_indep_ref & amp_ok_cells & (snr_flat >= -3.0) & (plv_flat >= 0.50)
        tissue_flat[skin_mask & (~coherent_cells)] = int(TissueState.LOW_SIGNAL)
        tissue_flat[coherent_cells] = int(TissueState.COHERENT_SIGNAL)

        global_plv = float(np.mean(plv_flat[has_indep_ref])) if np.any(has_indep_ref) else 0.0
        coherent_ratio = float(np.sum(coherent_cells)) / max(1, int(np.sum(has_indep_ref)))

        fps_ok = fps >= BANDS.min_effective_fps
        gap_ok = max_frame_gap_sec <= BANDS.max_frame_gap_sec
        motion_ok = mean_motion_level <= BANDS.max_motion_level
        amp_ok = BANDS.min_ac_dc_permille <= global_ac_dc <= BANDS.max_ac_dc_permille
        snr_ok = global_snr_db >= -1.0
        quality_ok = bool(np.any(skin_mask) and fps_ok and gap_ok and motion_ok and amp_ok and snr_ok)

        # Whole-face coherent SNR threshold (0.0 dB) strongly rejects noise while passing dim webcams
        has_coherent_signal = bool(
            quality_ok
            and np.any(has_indep_ref)
            and global_snr_db >= 0.0
            and coherent_ratio >= 0.18
        )

        reported_global_bpm = self._smooth_valid_bpm(candidate_bpm) if has_coherent_signal else 0.0
        reported_resp_rpm = resp_rpm if quality_ok and resp_rpm > 0.0 else 0.0

        if not np.any(skin_mask):
            coherence_status = "未检出有效观测像素"
        elif not fps_ok:
            coherence_status = f"帧率偏低 ({fps:.1f} FPS < 12) | 暂停输出心率"
        elif not gap_ok:
            coherence_status = f"检测到明显掉帧 (间隔 {max_frame_gap_sec:.2f}s) | 暂停输出心率"
        elif not motion_ok:
            coherence_status = "检测到较大运动干扰 | 暂停输出心率"
        elif not amp_ok:
            coherence_status = f"光学调制幅度异常 ({global_ac_dc:.2f} ‰) | 暂停输出心率"
        elif not np.any(has_indep_ref):
            coherence_status = "有效网格不足 (<2格) | 无法评估留一空间同步性"
        elif has_coherent_signal:
            n_ok, n_tot = int(np.sum(coherent_cells)), int(np.sum(has_indep_ref))
            if target_kind == TargetKind.CUSTOM_ROI:
                coherence_status = f"心搏频段信号空间一致 ({n_ok}/{n_tot}格 / SNR {global_snr_db:+.1f} dB / 自定义ROI)"
            else:
                coherence_status = f"检测到空间一致的心搏频段信号 ({n_ok}/{n_tot}格 | SNR {global_snr_db:+.1f} dB)"
        else:
            coherence_status = f"区域已检出 | SNR {global_snr_db:+.1f} dB (周期信号较弱或受光照影响)"

        # 6. Selected Multi-Partition Channel Telemetries
        channel_telemetries: list[ChannelTelemetry] = []
        nfft = max(2048, n_cardiac * 4)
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
            ch_rgb_full = np.tensordot(rgb_full_flat[:, valid_indices, :], w_arr, axes=([1], [0]))[:, None, :]
            ch_raw_full = extractor.extract(ch_rgb_full, fs=self.fs)[:, 0]
            ch_slow_full = self._full_window_chrominance(ch_rgb_full[:, 0, :])
            ch_bands = self.filters.decompose_bands(timestamps, ch_raw_full, ch_slow_full)

            # Trailing 10 s slice for channel cardiac metrics & narrowband LOO-PLV
            ch_rgb_c = ch_rgb_full[-n_cardiac:]
            ch_raw_c = extractor.extract(ch_rgb_c, fs=self.fs)[:, 0]
            ch_bvp_c = self.filters.filter_cardiac_matrix(ch_raw_c[:, None])[:, 0]
            ch_nb_c = self.filters.filter_narrowband_matrix(ch_raw_c[:, None], f_hr_hz)[:, 0]

            ch_analytic = sp_signal.hilbert(ch_nb_c)[trim:-trim]
            ch_w_contrib = float(np.sum(weights[valid_indices]))
            ch_has_indep_ref = (1.0 - ch_w_contrib > 0.08) and (n_skin_cells >= 2)
            if ch_has_indep_ref:
                ch_ref = z_global[:, 0] - np.sum(
                    z_unit[:, valid_indices] * weights[valid_indices][None, :], axis=1
                )
                ch_dphi = np.angle(ch_analytic) - np.angle(ch_ref)
                ch_phasor = np.mean(np.exp(1j * ch_dphi))
                ch_plv = float(np.abs(ch_phasor))
                ch_phase_rad = float(np.angle(ch_phasor))
            else:
                ch_plv = 0.0
                ch_phase_rad = 0.0

            nperseg = min(len(ch_bvp_c), int(8.0 * self.fs))
            psd_f, psd_p = sp_signal.welch(ch_bvp_c, fs=self.fs, nperseg=nperseg, nfft=nfft)
            if quality_ok and f_hr_hz >= 0.6:
                ch_f0, ch_snr = _fundamental_from_psd(
                    psd_f, psd_p, f_min=0.88 * f_hr_hz, f_max=1.12 * f_hr_hz
                )
                ch_bpm = (
                    ch_f0 * 60.0
                    if (
                        has_coherent_signal
                        and ch_has_indep_ref
                        and ch_plv >= 0.50
                        and mean_cov >= 0.25
                        and ch_snr >= -3.5
                    )
                    else 0.0
                )
            else:
                ch_snr = -15.0
                ch_bpm = 0.0

            ch_lag_ms = (
                float(-ch_phase_rad / (2.0 * np.pi * f_hr_hz) * 1000.0)
                if (
                    has_coherent_signal
                    and ch_has_indep_ref
                    and ch_plv >= 0.50
                    and f_hr_hz >= 0.5
                    and ch_snr >= -2.5
                )
                else 0.0
            )
            disp_m = (psd_f >= 0.10) & (psd_f <= BANDS.cardiac_display_hz[1])
            ch_ac_dc = float(self._green_ac_dc_permille(ch_rgb_c[:, :, 1])[0]) if mean_cov >= 0.25 else 0.0

            channel_telemetries.append(
                ChannelTelemetry(
                    channel=ch,
                    timestamps=ch_bands.timestamps,
                    bvp_wave=ch_bands.cardiac,
                    bands=ch_bands,
                    psd_freqs_hz=psd_f[disp_m].astype(np.float32),
                    psd_power=psd_p[disp_m].astype(np.float32),
                    bpm=ch_bpm,
                    perfusion_index=ch_ac_dc,
                    snr_db=ch_snr,
                    phase_lag_ms=ch_lag_ms,
                    plv=ch_plv,
                )
            )

        return AnalyticsSnapshot(
            timestamp=float(ts_c[-1]),
            grid_rows=rows,
            grid_cols=cols,
            buffer_seconds=buf_sec,
            fps=fps,
            target_kind=target_kind,
            target_label=target_label,
            signal_status=coherence_status,
            has_coherent_signal=has_coherent_signal,
            global_bpm=reported_global_bpm,
            respiration_rpm=reported_resp_rpm,
            global_snr_db=global_snr_db,
            global_plv=global_plv,
            skin_coverage_map=skin_coverage_latest.copy(),
            perfusion_map=ac_dc_map_flat.reshape(rows, cols),
            phase_ms_map=phase_ms_flat.reshape(rows, cols),
            snr_db_map=snr_flat.reshape(rows, cols),
            tissue_state_map=tissue_flat.reshape(rows, cols),
            global_timestamps=global_bands.timestamps,
            global_bvp_wave=global_bvp,
            channels=channel_telemetries,
            toolbox=tb,
        )
