"""Thread-safe temporal grid buffer with separate sample-time & arrival-time clocks."""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Optional

import numpy as np

from camilla.domain.models import BANDS, GridFrameSample, TargetKind


class ResampledWindow:
    """Uniformly resampled spatio-temporal window ready for spectral & phase DSP."""

    def __init__(
        self,
        timestamps: np.ndarray,
        rgb_grid: np.ndarray,
        skin_coverage: np.ndarray,
        crops_72_rgb: Optional[np.ndarray],
        target_kind: TargetKind,
        target_label: str,
        zone_tags: dict[tuple[int, int], str],
        effective_fps: float,
        last_arrival_wall: float,
        epoch: int,
        mean_motion_level: float = 0.0,
        max_frame_gap_sec: float = 0.0,
    ) -> None:
        self.timestamps = timestamps
        self.rgb_grid = rgb_grid
        self.skin_coverage = skin_coverage
        self.crops_72_rgb = crops_72_rgb
        self.target_kind = target_kind
        self.target_label = target_label
        self.zone_tags = zone_tags
        self.effective_fps = effective_fps
        self.last_arrival_wall = last_arrival_wall
        self.epoch = epoch
        self.mean_motion_level = mean_motion_level
        self.max_frame_gap_sec = max_frame_gap_sec


class TemporalGridBuffer:
    """Stores recent `GridFrameSample`s and resamples onto an exact `fs` time grid."""

    MAX_GAP_SEC = 1.0

    def __init__(self, max_seconds: float = BANDS.buffer_max_sec, target_fs: float = 30.0) -> None:
        self.max_seconds = max_seconds
        self.target_fs = target_fs
        self._lock = threading.Lock()
        self._samples: deque[GridFrameSample] = deque()
        self._grid_shape: Optional[tuple[int, int]] = None
        self._last_arrival_wall: float = 0.0
        self._epoch: int = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._grid_shape = None
            self._last_arrival_wall = 0.0
            self._epoch += 1

    def push(self, sample: GridFrameSample, arrival_wall: Optional[float] = None) -> None:
        # Reject no-target or all-zero-coverage placeholders before they corrupt DSP
        if sample.target_kind == TargetKind.NONE:
            return
        if sample.skin_coverage.size == 0 or float(np.max(sample.skin_coverage)) <= 0.0:
            return
        if float(np.max(sample.grid_rgb)) <= 0.0:
            return

        now_wall = time.perf_counter() if arrival_wall is None else float(arrival_wall)
        shape = sample.grid_rgb.shape[:2]
        with self._lock:
            if self._grid_shape != shape:
                self._samples.clear()
                self._grid_shape = shape
                self._epoch += 1
            if self._samples:
                gap = sample.timestamp - self._samples[-1].timestamp
                kind_changed = sample.target_kind != self._samples[-1].target_kind
                if gap > self.MAX_GAP_SEC or kind_changed:
                    self._samples.clear()
                    self._epoch += 1
                elif gap <= 0.0:
                    return
            self._samples.append(sample)
            self._last_arrival_wall = now_wall
            cutoff = sample.timestamp - self.max_seconds
            while len(self._samples) > 2 and self._samples[0].timestamp < cutoff:
                self._samples.popleft()

    def get_resampled(self, include_crops: bool = False) -> Optional[ResampledWindow]:
        with self._lock:
            if len(self._samples) < 6:
                return None
            items = list(self._samples)
            last_wall = self._last_arrival_wall
            epoch = self._epoch

        t_raw = np.array([s.timestamp for s in items], dtype=np.float64)
        span = float(t_raw[-1] - t_raw[0])
        if span < 0.25:
            return None

        # Match acquisition quality to the trailing window used for cardiac analysis.
        recent_cutoff = t_raw[-1] - BANDS.cardiac_window_sec
        recent_start = max(0, int(np.searchsorted(t_raw, recent_cutoff, side="left")) - 1)
        t_recent = t_raw[recent_start:]
        recent_span = float(t_recent[-1] - t_recent[0]) if len(t_recent) >= 2 else 0.0
        eff_fps = float(len(t_recent) - 1) / recent_span if recent_span > 0.0 else 0.0
        max_gap = float(np.max(np.diff(t_recent))) if len(t_recent) >= 2 else 0.0
        recent_motion = [s.motion_level for s in items if s.timestamp >= t_raw[-1] - 1.0]
        mean_motion = float(np.mean(recent_motion)) if recent_motion else 0.0

        n_uniform = int(np.floor(span * self.target_fs)) + 1
        if n_uniform < 6:
            return None

        t_uni = t_raw[-1] - np.arange(n_uniform - 1, -1, -1, dtype=np.float64) / self.target_fs
        t_uni = np.clip(t_uni, t_raw[0], t_raw[-1])

        rgb_raw = np.stack([s.grid_rgb for s in items], axis=0)  # (K, R, C, 3)
        idx_hi = np.searchsorted(t_raw, t_uni, side="right")
        idx_hi = np.clip(idx_hi, 1, len(t_raw) - 1)
        idx_lo = idx_hi - 1

        denom = np.maximum(t_raw[idx_hi] - t_raw[idx_lo], 1e-7)
        alpha = ((t_uni - t_raw[idx_lo]) / denom).astype(np.float32)[:, None, None, None]
        rgb_uni = (1.0 - alpha) * rgb_raw[idx_lo] + alpha * rgb_raw[idx_hi]

        recent_cov = np.mean(np.stack([s.skin_coverage for s in items[-6:]], axis=0), axis=0)

        crops_uni: Optional[np.ndarray] = None
        if include_crops and all(s.crop_72_rgb is not None for s in items):
            crops_raw = np.stack([s.crop_72_rgb for s in items], axis=0)  # type: ignore[arg-type]
            nearest = np.where((t_uni - t_raw[idx_lo]) < (t_raw[idx_hi] - t_uni), idx_lo, idx_hi)
            crops_uni = crops_raw[nearest]

        latest = items[-1]
        return ResampledWindow(
            timestamps=t_uni,
            rgb_grid=rgb_uni.astype(np.float32),
            skin_coverage=recent_cov.astype(np.float32),
            crops_72_rgb=crops_uni,
            target_kind=latest.target_kind,
            target_label=latest.target_label,
            zone_tags=latest.zone_tags,
            effective_fps=eff_fps,
            last_arrival_wall=last_wall,
            epoch=epoch,
            mean_motion_level=mean_motion,
            max_frame_gap_sec=max_gap,
        )
