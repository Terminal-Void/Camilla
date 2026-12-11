"""Sub-pixel ROI tracking & scale-hysteresis stabilization.

Tracks subject translation smoothly at sub-pixel floating-point precision so
the sampling grid moves continuously with the skin tissue, while locking box
width/height with scale hysteresis to prevent ±1 px integer breathing spikes.
"""

from __future__ import annotations

from typing import Optional
import numpy as np


class BBoxStabilizer:
    """Sub-pixel centroid tracker with scale-hysteresis locking."""

    def __init__(
        self,
        alpha_move: float = 0.18,
        scale_hysteresis: float = 0.065,
    ) -> None:
        self.alpha_move = alpha_move
        self.scale_hysteresis = scale_hysteresis
        self._center: Optional[np.ndarray] = None  # float64 [cx, cy]
        self._locked_wh: Optional[tuple[int, int]] = None
        self._last_motion: float = 0.0

    def reset(self) -> None:
        self._center = None
        self._locked_wh = None
        self._last_motion = 0.0

    @property
    def motion_level(self) -> float:
        return float(self._last_motion)

    @property
    def subpixel_center(self) -> Optional[tuple[float, float]]:
        if self._center is None:
            return None
        return float(self._center[0]), float(self._center[1])

    def update(
        self,
        raw_bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        fh, fw = frame_shape[:2]
        x, y, w, h = raw_bbox
        meas_c = np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float64)

        if self._center is None or self._locked_wh is None:
            self._center = meas_c
            lw = max(32, min(int(round(w)), fw))
            lh = max(32, min(int(round(h)), fh))
            self._locked_wh = (lw, lh)
            self._last_motion = 0.0
        else:
            lw, lh = self._locked_wh
            ref_diag = max(float(np.hypot(lw, lh)), 1.0)
            pos_delta = float(np.linalg.norm(meas_c - self._center))
            norm_shift = pos_delta / ref_diag
            self._last_motion = 0.7 * self._last_motion + 0.3 * norm_shift

            # Calm micro-jitter at rest (alpha_move~0.18), accelerate smoothly on real head turns
            gain = min(0.90, self.alpha_move + 3.0 * norm_shift)
            self._center = (1.0 - gain) * self._center + gain * meas_c

            # Lock integer width/height unless subject distance changes significantly (>6.5%)
            scale_diff = max(abs(w - lw) / max(lw, 1), abs(h - lh) / max(lh, 1))
            if scale_diff > self.scale_hysteresis:
                new_w = int(round(0.75 * lw + 0.25 * w))
                new_h = int(round(0.75 * lh + 0.25 * h))
                self._locked_wh = (
                    max(32, min(new_w, fw)),
                    max(32, min(new_h, fh)),
                )

        bw, bh = self._locked_wh
        half_w, half_h = 0.5 * bw, 0.5 * bh
        cx = float(np.clip(self._center[0], half_w, max(half_w, fw - half_w)))
        cy = float(np.clip(self._center[1], half_h, max(half_h, fh - half_h)))
        self._center[0], self._center[1] = cx, cy

        sx = int(round(np.clip(cx - half_w, 0.0, max(0.0, float(fw - bw)))))
        sy = int(round(np.clip(cy - half_h, 0.0, max(0.0, float(fh - bh)))))
        return sx, sy, bw, bh
