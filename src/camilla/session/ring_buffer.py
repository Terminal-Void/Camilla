"""Thread-safe temporal grid buffer with vectorized uniform resampling."""

from __future__ import annotations

from collections import deque
import threading
from typing import Optional

import numpy as np

from camilla.domain.models import GridFrameSample, TargetKind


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
    ) -> None:
        self.timestamps = timestamps
        self.rgb_grid = rgb_grid
        self.skin_coverage = skin_coverage
        self.crops_72_rgb = crops_72_rgb
        self.target_kind = target_kind
        self.target_label = target_label
        self.zone_tags = zone_tags
        self.effective_fps = effective_fps


class TemporalGridBuffer:
    """Stores recent `GridFrameSample`s and resamples onto an exact `fs` time grid."""

    MAX_GAP_SEC = 1.0

    def __init__(self, max_seconds: float = 12.0, target_fs: float = 30.0) -> None:
        self.max_seconds = max_seconds
        self.target_fs = target_fs
        self._lock = threading.Lock()
        self._samples: deque[GridFrameSample] = deque()
        self._grid_shape: Optional[tuple[int, int]] = None

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._grid_shape = None

    def push(self, sample: GridFrameSample) -> None:
        # Never store 'no target' placeholders (all-zero RGB): they would inject
        # huge steps into the analysis window. A long gap invalidates history.
        if sample.target_kind == TargetKind.NONE:
            return
        shape = sample.grid_rgb.shape[:2]
        with self._lock:
            if self._grid_shape != shape:
                self._samples.clear()
                self._grid_shape = shape
            if self._samples:
                gap = sample.timestamp - self._samples[-1].timestamp
                if gap > self.MAX_GAP_SEC:
                    self._samples.clear()
                elif gap <= 0.0:
                    return
            self._samples.append(sample)
            cutoff = sample.timestamp - self.max_seconds
            while len(self._samples) > 2 and self._samples[0].timestamp < cutoff:
                self._samples.popleft()

    def get_resampled(self, include_crops: bool = False) -> Optional[ResampledWindow]:
        with self._lock:
            if len(self._samples) < 6:
                return None
            items = list(self._samples)

        t_raw = np.array([s.timestamp for s in items], dtype=np.float64)
        span = float(t_raw[-1] - t_raw[0])
        if span < 0.25:
            return None

        eff_fps = float(len(items) - 1) / span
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

        # Smooth latest skin coverage over last 6 frames for stable visual display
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
        )
