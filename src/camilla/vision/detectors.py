"""Polymorphic physiological subject recognition & temporally stable masking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from camilla.assets_manager import ModelAssetManager
from camilla.domain.models import TargetDetection, TargetKind
from camilla.vision.skin_segmenter import OpticalSkinSegmenter
from camilla.vision.stabilizer import BBoxStabilizer


def _extract_crop_72_rgb(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x, y, w, h = bbox
    cx, cy = x + 0.5 * w, y + 0.5 * h
    side = max(w, h) * 1.12
    x0 = int(max(0, round(cx - 0.5 * side)))
    y0 = int(max(0, round(cy - 0.5 * side)))
    x1 = int(min(fw, round(cx + 0.5 * side)))
    y1 = int(min(fh, round(cy + 0.5 * side)))
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        crop = frame_bgr
    return cv2.cvtColor(cv2.resize(crop, (72, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def _connections_indices(connections) -> list[int]:
    idx_set: set[int] = set()
    for conn in connections:
        idx_set.add(int(conn.start))
        idx_set.add(int(conn.end))
    return sorted(idx_set)


class TargetDetector(ABC):
    """Abstract strategy for detecting and segmenting a physiological target."""

    @abstractmethod
    def detect(
        self,
        frame_bgr: np.ndarray,
        grid_shape: tuple[int, int] = (8, 8),
    ) -> TargetDetection:
        """Detect subject ROI, build temporally stable skin mask, and tag zones."""

    def reset(self) -> None:
        """Reset temporal tracking state."""

    def ensure_initialized(self, allow_download: bool = False) -> None:
        """Re-initialize underlying native models after close() so restart never degrades."""

    def close(self) -> None:
        """Release underlying native detector resources."""


class FaceTargetDetector(TargetDetector):
    """Anatomical face recognizer with smoothed landmarks & flicker-free skin mask.

    Uses eroded 478-point anatomical polygons (excluding eyes, eyebrows, and lips)
    plus an anti-clipping exposure gate, avoiding per-frame YCrCb threshold
    flicker under cool/blue computer monitor lighting.
    """

    def __init__(
        self,
        asset_manager: ModelAssetManager,
        segmenter: OpticalSkinSegmenter,
    ) -> None:
        self._assets = asset_manager
        self._segmenter = segmenter
        self._stabilizer = BBoxStabilizer(alpha_move=0.18, scale_hysteresis=0.065)
        self._smooth_pts: Optional[np.ndarray] = None
        self._landmarker: Optional[mp_vision.FaceLandmarker] = None
        self.ensure_initialized()

        self._oval_idx = _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL)
        self._exclusion_groups = [
            _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE),
            _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE),
            _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW),
            _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW),
            _connections_indices(mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS),
        ]

        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(haar_path)

    def ensure_initialized(self, allow_download: bool = False) -> None:
        if self._landmarker is not None:
            return
        model_path = self._assets.ensure_available("face_landmarker", allow_download=allow_download)
        if model_path is not None:
            try:
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            except Exception:
                self._landmarker = None

    @property
    def motion_level(self) -> float:
        return self._stabilizer.motion_level

    def reset(self) -> None:
        self._stabilizer.reset()
        self._smooth_pts = None

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(
        self,
        frame_bgr: np.ndarray,
        grid_shape: tuple[int, int] = (8, 8),
    ) -> TargetDetection:
        fh, fw = frame_bgr.shape[:2]

        if self._landmarker is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                raw_pts = np.array([[lm.x * fw, lm.y * fh] for lm in lms], dtype=np.float32)

                if self._smooth_pts is None or self._smooth_pts.shape != raw_pts.shape:
                    self._smooth_pts = raw_pts
                else:
                    disp = float(np.mean(np.linalg.norm(raw_pts - self._smooth_pts, axis=1)))
                    # Strong smoothing while sitting still (<2 px jitter), responsive on movement
                    alpha = 0.14 if disp < 2.0 else min(0.85, 0.14 + (disp - 2.0) / 10.0)
                    self._smooth_pts = (1.0 - alpha) * self._smooth_pts + alpha * raw_pts

                pts = self._smooth_pts
                oval_pts = pts[self._oval_idx]
                x0, y0 = np.min(oval_pts, axis=0)
                x1, y1 = np.max(oval_pts, axis=0)
                face_w, face_h = float(x1 - x0), float(y1 - y0)

                raw_bbox = (
                    int(max(0, x0 - 0.03 * face_w)),
                    int(max(0, y0 - 0.08 * face_h)),
                    int(min(fw, x1 + 0.03 * face_w) - max(0, x0 - 0.03 * face_w)),
                    int(min(fh, y1 + 0.02 * face_h) - max(0, y0 - 0.08 * face_h)),
                )
                bbox = self._stabilizer.update(raw_bbox, (fh, fw))
                bx, by, bw, bh = bbox
                sub_center = self._stabilizer.subpixel_center
                if sub_center is not None:
                    origin = np.array([sub_center[0] - 0.5 * bw, sub_center[1] - 0.5 * bh], dtype=np.float32)
                else:
                    origin = np.array([bx, by], dtype=np.float32)

                # Shrink oval 4% inward toward face centroid to stay clear of hairline/background edges
                oval_local = oval_pts - origin
                centroid = np.mean(oval_local, axis=0, keepdims=True)
                eroded_oval = (centroid + 0.95 * (oval_local - centroid)).astype(np.int32)

                anat_mask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.fillConvexPoly(anat_mask, cv2.convexHull(eroded_oval), 255)

                # Carve out dilated eyes, eyebrows, and mouth
                pad_px = max(4, min(bw, bh) // 22)
                dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px, pad_px))
                cutout = np.zeros((bh, bw), dtype=np.uint8)
                for group in self._exclusion_groups:
                    g_pts = (pts[group] - origin).astype(np.int32)
                    if len(g_pts) >= 3:
                        cv2.fillConvexPoly(cutout, cv2.convexHull(g_pts), 255)
                cutout = cv2.dilate(cutout, dilate_k, iterations=1)
                anat_mask[cutout > 0] = 0

                # Gentle anti-clipping luma gate (excludes saturated specular highlights & hair shadows without color flicker)
                roi_gray = cv2.cvtColor(frame_bgr[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2GRAY)
                valid_mask = (anat_mask > 0) & (roi_gray >= 22) & (roi_gray <= 246)

                return TargetDetection(
                    kind=TargetKind.FACE,
                    label="人脸解剖区 (478点随动 / 已剔除眼口伪影)",
                    confidence=0.96,
                    bbox=bbox,
                    skin_mask_roi=valid_mask,
                    subpixel_center=sub_center,
                    landmarks_px=pts,
                    zone_tags=self._label_facial_zones(grid_shape),
                    crop_72_rgb=_extract_crop_72_rgb(frame_bgr, bbox),
                )

        self._smooth_pts = None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
        if len(faces) > 0:
            areas = [int(w) * int(h) for (_, _, w, h) in faces]
            fx, fy, fw_box, fh_box = faces[int(np.argmax(areas))]
            bbox = self._stabilizer.update((int(fx), int(fy), int(fw_box), int(fh_box)), (fh, fw))
            bx, by, bw, bh = bbox
            # Smooth elliptical inner face mask instead of flickering pixel chrominance
            yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
            ell = ((xx - 0.5 * bw) / (0.44 * bw)) ** 2 + ((yy - 0.5 * bh) / (0.46 * bh)) ** 2 <= 1.0
            roi_gray = gray[by : by + bh, bx : bx + bw]
            roi_mask = ell & (roi_gray >= 22) & (roi_gray <= 246)
            return TargetDetection(
                kind=TargetKind.FACE,
                label="人脸区域 (Haar 备用检测 / 未加载 MediaPipe)",
                confidence=0.78,
                bbox=bbox,
                skin_mask_roi=roi_mask,
                subpixel_center=self._stabilizer.subpixel_center,
                zone_tags=self._label_facial_zones(grid_shape),
                crop_72_rgb=_extract_crop_72_rgb(frame_bgr, bbox),
            )

        self._stabilizer.reset()
        return TargetDetection(
            kind=TargetKind.NONE,
            label="未检测到人脸",
            confidence=0.0,
            bbox=(0, 0, fw, fh),
            skin_mask_roi=np.zeros((fh, fw), dtype=bool),
        )

    @staticmethod
    def _label_facial_zones(grid_shape: tuple[int, int]) -> dict[tuple[int, int], str]:
        rows, cols = grid_shape
        tags: dict[tuple[int, int], str] = {}
        for r in range(rows):
            yr = (r + 0.5) / max(rows, 1)
            for c in range(cols):
                xc = (c + 0.5) / max(cols, 1)
                if yr < 0.30:
                    tags[(r, c)] = "额头"
                elif yr < 0.46:
                    tags[(r, c)] = "眉间/眼周"
                elif yr < 0.74:
                    if xc < 0.38:
                        tags[(r, c)] = "画面左颊"
                    elif xc > 0.62:
                        tags[(r, c)] = "画面右颊"
                    else:
                        tags[(r, c)] = "鼻区"
                else:
                    tags[(r, c)] = "口周/下颌"
        return tags


class HandSkinTargetDetector(TargetDetector):
    """Recognizes hand/palm via MediaPipe HandLandmarker or stabilized skin tissue contour."""

    def __init__(
        self,
        asset_manager: ModelAssetManager,
        segmenter: OpticalSkinSegmenter,
    ) -> None:
        self._assets = asset_manager
        self._segmenter = segmenter
        self._stabilizer = BBoxStabilizer(alpha_move=0.42, scale_hysteresis=0.07)
        self._smooth_pts: Optional[np.ndarray] = None
        self._smooth_mask: Optional[np.ndarray] = None
        self._hand_landmarker: Optional[mp_vision.HandLandmarker] = None
        self.ensure_initialized()

    def ensure_initialized(self, allow_download: bool = False) -> None:
        if self._hand_landmarker is not None:
            return
        model_path = self._assets.ensure_available("hand_landmarker", allow_download=allow_download)
        if model_path is not None:
            try:
                opts = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                )
                self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(opts)
            except Exception:
                self._hand_landmarker = None

    @property
    def motion_level(self) -> float:
        return self._stabilizer.motion_level

    def reset(self) -> None:
        self._stabilizer.reset()
        self._smooth_pts = None
        self._smooth_mask = None

    def close(self) -> None:
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None

    def detect(
        self,
        frame_bgr: np.ndarray,
        grid_shape: tuple[int, int] = (8, 8),
    ) -> TargetDetection:
        fh, fw = frame_bgr.shape[:2]

        if self._hand_landmarker is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._hand_landmarker.detect(mp_img)
            if res.hand_landmarks:
                lms = res.hand_landmarks[0]
                raw_pts = np.array([[lm.x * fw, lm.y * fh] for lm in lms], dtype=np.float32)
                if self._smooth_pts is None or self._smooth_pts.shape != raw_pts.shape:
                    self._smooth_pts = raw_pts
                else:
                    self._smooth_pts = 0.55 * self._smooth_pts + 0.45 * raw_pts
                pts = self._smooth_pts

                x0, y0 = np.min(pts, axis=0)
                x1, y1 = np.max(pts, axis=0)
                pad_x = 0.10 * max(40.0, float(x1 - x0))
                pad_y = 0.10 * max(40.0, float(y1 - y0))
                raw_bbox = (
                    int(max(0, x0 - pad_x)),
                    int(max(0, y0 - pad_y)),
                    int(min(fw, x1 + pad_x) - max(0, x0 - pad_x)),
                    int(min(fh, y1 + pad_y) - max(0, y0 - pad_y)),
                )
                bbox = self._stabilizer.update(raw_bbox, (fh, fw))
                bx, by, bw, bh = bbox

                # Combine hand convex hull with temporally smoothed skin segmentation
                # to exclude background gaps between spread fingers without per-frame flicker
                hull_mask = np.zeros((bh, bw), dtype=np.uint8)
                local_pts = (pts - np.array([bx, by], dtype=np.float32)).astype(np.int32)
                cv2.fillConvexPoly(hull_mask, cv2.convexHull(local_pts), 255)
                roi_bgr = frame_bgr[by : by + bh, bx : bx + bw]
                roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
                opt_skin = self._segmenter.segment_bgr(roi_bgr, refine_center=False)
                raw_hand = ((hull_mask > 0) & opt_skin).astype(np.float32)
                if np.count_nonzero(raw_hand) < 0.15 * max(1, np.count_nonzero(hull_mask > 0)):
                    raw_hand = ((hull_mask > 0) & (roi_gray >= 22) & (roi_gray <= 246)).astype(np.float32)
                if self._smooth_mask is None or self._smooth_mask.shape != raw_hand.shape:
                    self._smooth_mask = raw_hand
                else:
                    self._smooth_mask = 0.85 * self._smooth_mask + 0.15 * raw_hand
                skin_mask = self._smooth_mask >= 0.5

                return TargetDetection(
                    kind=TargetKind.HAND_SKIN,
                    label="手部解剖区 (21点手掌/指端微循环锁定)",
                    confidence=0.93,
                    bbox=bbox,
                    skin_mask_roi=skin_mask,
                    subpixel_center=self._stabilizer.subpixel_center,
                    landmarks_px=pts,
                    zone_tags=self._label_hand_zones(pts, bbox, grid_shape),
                    crop_72_rgb=_extract_crop_72_rgb(frame_bgr, bbox),
                )

        self._smooth_pts = None
        full_skin = self._segmenter.segment_bgr(frame_bgr, refine_center=False)
        k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        cleaned = cv2.morphologyEx((full_skin.astype(np.uint8)) * 255, cv2.MORPH_CLOSE, k_large)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

        frame_area = float(fh * fw)
        best_idx = -1
        best_score = 0.0
        for idx in range(1, num_labels):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = float(stats[idx, cv2.CC_STAT_AREA])
            area_ratio = area / frame_area
            fill_ratio = area / max(float(w * h), 1.0)
            if 0.03 <= area_ratio <= 0.86 and fill_ratio >= 0.34:
                cx_norm = abs((x + 0.5 * w) / fw - 0.5)
                cy_norm = abs((y + 0.5 * h) / fh - 0.5)
                center_bonus = max(0.3, 1.0 - 0.8 * np.hypot(cx_norm, cy_norm))
                score = area_ratio * fill_ratio * center_bonus
                if score > best_score:
                    best_score = score
                    best_idx = idx

        if best_idx > 0:
            x = int(stats[best_idx, cv2.CC_STAT_LEFT])
            y = int(stats[best_idx, cv2.CC_STAT_TOP])
            w = int(stats[best_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
            bbox = self._stabilizer.update((x, y, w, h), (fh, fw))
            bx, by, bw, bh = bbox
            raw_roi_mask = (cleaned[by : by + bh, bx : bx + bw] > 0).astype(np.float32)
            # Temporal mask EMA prevents per-frame boundary pixel membership toggling
            if self._smooth_mask is None or self._smooth_mask.shape != raw_roi_mask.shape:
                self._smooth_mask = raw_roi_mask
            else:
                self._smooth_mask = 0.85 * self._smooth_mask + 0.15 * raw_roi_mask

            return TargetDetection(
                kind=TargetKind.HAND_SKIN,
                label="局部皮肤区 (色度轮廓备用分割 / 未检出手部关键点)",
                confidence=float(np.clip(0.55 + best_score * 1.5, 0.55, 0.90)),
                bbox=bbox,
                skin_mask_roi=self._smooth_mask >= 0.5,
                subpixel_center=self._stabilizer.subpixel_center,
                zone_tags=self._label_generic_zones(grid_shape),
                crop_72_rgb=_extract_crop_72_rgb(frame_bgr, bbox),
            )

        self._stabilizer.reset()
        self._smooth_mask = None
        return TargetDetection(
            kind=TargetKind.NONE,
            label="未检测到有效皮肤目标",
            confidence=0.0,
            bbox=(0, 0, fw, fh),
            skin_mask_roi=np.zeros((fh, fw), dtype=bool),
        )

    @staticmethod
    def _label_hand_zones(
        pts: np.ndarray,
        bbox: tuple[int, int, int, int],
        grid_shape: tuple[int, int],
    ) -> dict[tuple[int, int], str]:
        bx, by, bw, bh = bbox
        rows, cols = grid_shape
        palm_center = np.mean(pts[[0, 1, 5, 9, 13, 17]], axis=0)
        tips = pts[[4, 8, 12, 16, 20]]

        tags: dict[tuple[int, int], str] = {}
        for r in range(rows):
            for c in range(cols):
                px = bx + (c + 0.5) * bw / max(cols, 1)
                py = by + (r + 0.5) * bh / max(rows, 1)
                cell_pt = np.array([px, py], dtype=np.float32)
                d_palm = float(np.linalg.norm(cell_pt - palm_center))
                d_tip = float(np.min(np.linalg.norm(tips - cell_pt, axis=1)))
                if d_tip < d_palm * 0.72:
                    tags[(r, c)] = "指端末梢"
                elif d_palm < 0.26 * max(bw, bh):
                    tags[(r, c)] = "掌心"
                else:
                    tags[(r, c)] = "手部皮肤"
        return tags

    @staticmethod
    def _label_generic_zones(grid_shape: tuple[int, int]) -> dict[tuple[int, int], str]:
        rows, cols = grid_shape
        tags: dict[tuple[int, int], str] = {}
        for r in range(rows):
            yr = (r + 0.5) / max(rows, 1)
            for c in range(cols):
                xc = (c + 0.5) / max(cols, 1)
                tags[(r, c)] = "中心区" if (0.25 <= yr <= 0.75 and 0.25 <= xc <= 0.75) else "外周区"
        return tags


class CustomROIDetector(TargetDetector):
    """User-locked normalized viewport rectangle with anti-clipping exposure gate."""

    def __init__(
        self,
        segmenter: OpticalSkinSegmenter,
        norm_rect: tuple[float, float, float, float] = (0.22, 0.14, 0.78, 0.86),
    ) -> None:
        self._segmenter = segmenter
        self.norm_rect = norm_rect

    def detect(
        self,
        frame_bgr: np.ndarray,
        grid_shape: tuple[int, int] = (8, 8),
    ) -> TargetDetection:
        fh, fw = frame_bgr.shape[:2]
        nx0, ny0, nx1, ny1 = self.norm_rect
        x0 = max(0, min(fw, int(round(nx0 * fw))))
        y0 = max(0, min(fh, int(round(ny0 * fh))))
        x1 = max(0, min(fw, int(round(nx1 * fw))))
        y1 = max(0, min(fh, int(round(ny1 * fh))))
        w = x1 - x0
        h = y1 - y0
        if w < 16 or h < 16:
            return TargetDetection(
                kind=TargetKind.NONE,
                label="自定义 ROI 越界或过小",
                confidence=0.0,
                bbox=(0, 0, fw, fh),
                skin_mask_roi=np.zeros((fh, fw), dtype=bool),
            )

        roi = frame_bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Stable exposure gate; explicitly labelled as an unverified observation ROI
        mask = (gray >= 20) & (gray <= 246)

        return TargetDetection(
            kind=TargetKind.CUSTOM_ROI,
            label="手动观测区域 (Custom ROI / 含非皮肤像素)",
            confidence=1.0,
            bbox=(x0, y0, w, h),
            skin_mask_roi=mask,
            subpixel_center=(x0 + 0.5 * w, y0 + 0.5 * h),
            crop_72_rgb=_extract_crop_72_rgb(frame_bgr, (x0, y0, w, h)),
        )


class AutoSubjectRecognizer(TargetDetector):
    """Intelligent multi-modal subject router with temporal hysteresis."""

    def __init__(
        self,
        face_detector: FaceTargetDetector,
        hand_detector: HandSkinTargetDetector,
    ) -> None:
        self.face_detector = face_detector
        self.hand_detector = hand_detector
        self._active_kind: TargetKind = TargetKind.NONE
        self._hold_frames: int = 0
        self._last_valid: Optional[TargetDetection] = None

    @property
    def motion_level(self) -> float:
        if self._active_kind == TargetKind.FACE:
            return self.face_detector.motion_level
        if self._active_kind == TargetKind.HAND_SKIN:
            return self.hand_detector.motion_level
        return 0.0

    def reset(self) -> None:
        self.face_detector.reset()
        self.hand_detector.reset()
        self._active_kind = TargetKind.NONE
        self._hold_frames = 0
        self._last_valid = None

    def ensure_initialized(self, allow_download: bool = False) -> None:
        self.face_detector.ensure_initialized(allow_download=allow_download)
        self.hand_detector.ensure_initialized(allow_download=allow_download)

    def close(self) -> None:
        self.face_detector.close()
        self.hand_detector.close()

    def detect(
        self,
        frame_bgr: np.ndarray,
        grid_shape: tuple[int, int] = (8, 8),
    ) -> TargetDetection:
        face_res = self.face_detector.detect(frame_bgr, grid_shape=grid_shape)
        if face_res.kind == TargetKind.FACE:
            self._active_kind = TargetKind.FACE
            self._hold_frames = 8
            self._last_valid = face_res
            return face_res

        hand_res = self.hand_detector.detect(frame_bgr, grid_shape=grid_shape)
        if hand_res.kind == TargetKind.HAND_SKIN:
            self._active_kind = TargetKind.HAND_SKIN
            self._hold_frames = 6
            self._last_valid = hand_res
            return hand_res

        if self._hold_frames > 0 and self._last_valid is not None:
            self._hold_frames -= 1
            fh, fw = frame_bgr.shape[:2]
            bx, by, bw, bh = self._last_valid.bbox
            if bx + bw <= fw and by + bh <= fh:
                return TargetDetection(
                    kind=self._last_valid.kind,
                    label=f"{self._last_valid.label} [惯性保持]",
                    confidence=self._last_valid.confidence * 0.85,
                    bbox=self._last_valid.bbox,
                    skin_mask_roi=self._last_valid.skin_mask_roi,
                    subpixel_center=self._last_valid.subpixel_center,
                    zone_tags=self._last_valid.zone_tags,
                    crop_72_rgb=_extract_crop_72_rgb(frame_bgr, self._last_valid.bbox),
                )

        self._active_kind = TargetKind.NONE
        self._last_valid = None
        return hand_res
