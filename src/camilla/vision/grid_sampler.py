"""Sub-pixel area-integrated spatial grid downsampler."""

from __future__ import annotations

import cv2
import numpy as np

from camilla.domain.models import GridFrameSample, TargetDetection, TargetKind


class SpatialGridSampler:
    """Partitions a TargetDetection ROI into an R x C grid without truncation jitter.

    Uses `cv2.getRectSubPix` for sub-pixel floating-point translation alignment
    followed by `cv2.INTER_AREA` exact fractional-pixel box integration, avoiding
    integer step artifacts (`bh // rows`) when ROI coordinates move slightly.
    """

    def __init__(self, rows: int = 8, cols: int = 8) -> None:
        self.rows = rows
        self.cols = cols

    def set_dimensions(self, rows: int, cols: int) -> None:
        self.rows = max(2, min(24, int(rows)))
        self.cols = max(2, min(24, int(cols)))

    def sample(
        self,
        timestamp: float,
        frame_bgr: np.ndarray,
        detection: TargetDetection,
        motion_level: float = 0.0,
    ) -> GridFrameSample:
        r_cnt, c_cnt = self.rows, self.cols
        if detection.kind == TargetKind.NONE:
            return GridFrameSample(
                timestamp=timestamp,
                grid_rgb=np.zeros((r_cnt, c_cnt, 3), dtype=np.float32),
                skin_coverage=np.zeros((r_cnt, c_cnt), dtype=np.float32),
                motion_level=motion_level,
                target_kind=TargetKind.NONE,
                target_label=detection.label,
                zone_tags={},
                crop_72_rgb=None,
            )

        bx, by, bw, bh = detection.bbox
        # Width maps to columns (c_cnt), height maps to rows (r_cnt).
        # Mark undersized ROIs as TargetKind.NONE so all-zero placeholders never enter DSP.
        if bw < c_cnt or bh < r_cnt or bw <= 0 or bh <= 0:
            return GridFrameSample(
                timestamp=timestamp,
                grid_rgb=np.zeros((r_cnt, c_cnt, 3), dtype=np.float32),
                skin_coverage=np.zeros((r_cnt, c_cnt), dtype=np.float32),
                motion_level=motion_level,
                target_kind=TargetKind.NONE,
                target_label="检测区域过小",
                zone_tags={},
                crop_72_rgb=None,
            )

        if detection.subpixel_center is not None:
            roi_bgr = cv2.getRectSubPix(frame_bgr, (bw, bh), detection.subpixel_center)
        else:
            roi_bgr = frame_bgr[by : by + bh, bx : bx + bw]

        roi_rgb = roi_bgr[:, :, ::-1].astype(np.float32)
        mask_f = detection.skin_mask_roi.astype(np.float32)
        if mask_f.shape != roi_rgb.shape[:2]:
            mask_f = cv2.resize(mask_f, (bw, bh), interpolation=cv2.INTER_NEAREST)

        weighted_rgb = roi_rgb * mask_f[..., None]
        sum_rgb = cv2.resize(weighted_rgb, (c_cnt, r_cnt), interpolation=cv2.INTER_AREA)
        coverage = cv2.resize(mask_f, (c_cnt, r_cnt), interpolation=cv2.INTER_AREA)
        raw_mean = cv2.resize(roi_rgb, (c_cnt, r_cnt), interpolation=cv2.INTER_AREA)

        grid_rgb = np.where(
            coverage[..., None] >= 0.10,
            sum_rgb / np.maximum(coverage[..., None], 1e-4),
            raw_mean,
        ).astype(np.float32)

        return GridFrameSample(
            timestamp=timestamp,
            grid_rgb=grid_rgb,
            skin_coverage=np.clip(coverage, 0.0, 1.0).astype(np.float32),
            motion_level=motion_level,
            target_kind=detection.kind,
            target_label=detection.label,
            zone_tags=dict(detection.zone_tags),
            crop_72_rgb=detection.crop_72_rgb,
        )
