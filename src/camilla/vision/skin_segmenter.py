"""Optical skin tissue segmentation with glare and shadow rejection."""

from __future__ import annotations

import cv2
import numpy as np


class OpticalSkinSegmenter:
    """Dual-space (YCrCb + RGB ratio) skin classifier with subject adaptation.

    1. Rejects saturated specular glare (Y > 242) where hemoglobin absorption
       information is clipped, and dark shadow noise (Y < 24).
    2. Applies broad human skin chrominance bounds in YCrCb + RGB dominance.
    3. Optionally refines chrominance tolerance around the central ROI median
       to suppress background walls while accommodating diverse skin tones.
    """

    def __init__(
        self,
        luma_min: int = 24,
        luma_max: int = 242,
        adaptive_refinement: bool = True,
    ) -> None:
        self.luma_min = luma_min
        self.luma_max = luma_max
        self.adaptive_refinement = adaptive_refinement
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def segment_bgr(self, bgr: np.ndarray, refine_center: bool = False) -> np.ndarray:
        """Return boolean mask (H, W) of valid non-glare skin pixels."""
        if bgr.size == 0:
            return np.zeros(bgr.shape[:2], dtype=bool)

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]

        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)

        # Exposure gate (exclude specular highlight clipping & dark sensor floor)
        valid_luma = (y >= self.luma_min) & (y <= self.luma_max)

        # Dual-space broad human skin chrominance envelope
        ycrcb_skin = (cr >= 131) & (cr <= 182) & (cb >= 75) & (cb <= 132)
        rgb_skin = (r > 55) & (r > b + 8) & (r >= g - 5) & ((r - np.minimum(g, b)) >= 12)

        mask = valid_luma & ycrcb_skin & rgb_skin

        # Subject-specific central chrominance tightening inside a locked ROI
        if self.adaptive_refinement and refine_center and mask.shape[0] >= 24 and mask.shape[1] >= 24:
            h, w = mask.shape
            cy0, cy1 = int(h * 0.22), int(h * 0.78)
            cx0, cx1 = int(w * 0.22), int(w * 0.78)
            core_mask = mask[cy0:cy1, cx0:cx1]
            if int(np.count_nonzero(core_mask)) >= 64:
                med_cr = float(np.median(cr[cy0:cy1, cx0:cx1][core_mask]))
                med_cb = float(np.median(cb[cy0:cy1, cx0:cx1][core_mask]))
                dist_sq = ((cr.astype(np.float32) - med_cr) / 22.0) ** 2 + (
                    (cb.astype(np.float32) - med_cb) / 22.0
                ) ** 2
                mask = mask & (dist_sq <= 1.0)

        mask_u8 = (mask.astype(np.uint8)) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, self._kernel_open)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, self._kernel_close)
        return mask_u8 > 0
