"""Frame acquisition abstractions, camera discovery, and concrete frame sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraDeviceInfo:
    """Metadata for a selectable hardware or virtual camera index."""

    index: int
    name: str

    @property
    def display_label(self) -> str:
        return f"#{self.index}: {self.name}"


def discover_cameras(max_probe: int = 4) -> list[CameraDeviceInfo]:
    """Discover available camera devices without intrusive hardware stalls."""
    system = platform.system()
    devices: list[CameraDeviceInfo] = []

    if system == "Darwin":
        # system_profiler avoids waking Continuity Camera; note its listing order is
        # informational and may differ from AVFoundation's runtime capture index order.
        try:
            out = subprocess.check_output(
                ["system_profiler", "SPCameraDataType", "-json"],
                stderr=subprocess.DEVNULL,
                timeout=2.5,
            )
            items = json.loads(out).get("SPCameraDataType", [])
            for idx, item in enumerate(items):
                raw_name = str(item.get("_name") or f"Camera {idx}").strip()
                devices.append(CameraDeviceInfo(index=idx, name=f"索引{idx} ({raw_name}*)"))
        except Exception:
            pass
        if not devices:
            devices = [CameraDeviceInfo(index=i, name=f"摄像头索引 {i}") for i in range(2)]
        return devices

    if system == "Linux":
        v4l_root = Path("/sys/class/video4linux")
        if v4l_root.is_dir():
            for node in sorted(v4l_root.glob("video*")):
                suffix = node.name.replace("video", "")
                if suffix.isdigit():
                    idx = int(suffix)
                    name_file = node / "name"
                    name = name_file.read_text(encoding="utf-8").strip() if name_file.is_file() else f"Video {idx}"
                    devices.append(CameraDeviceInfo(index=idx, name=name))
        if devices:
            return devices

    # Windows or generic fallback: probe indices quickly
    for idx in range(max_probe):
        backend = cv2.CAP_DSHOW if system == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if cap is not None and cap.isOpened():
            devices.append(CameraDeviceInfo(index=idx, name=f"Camera {idx}"))
            cap.release()
    if not devices:
        devices.append(CameraDeviceInfo(index=0, name="默认摄像头"))
    return devices


class FrameSource(ABC):
    """Abstract base class for any real-time or simulated BGR frame stream."""

    @abstractmethod
    def open(self) -> bool:
        """Initialize underlying hardware or synthetic stream."""

    @abstractmethod
    def read(self) -> Optional[tuple[float, np.ndarray]]:
        """Read next frame as (monotonic_timestamp_sec, frame_bgr_uint8)."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying device or file handles."""

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Whether the source is currently open and readable."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable source summary."""


class WebcamFrameSource(FrameSource):
    """Cross-platform hardware webcam source via OpenCV VideoCapture."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        mirror: bool = True,
        crop_aspect_4_3: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.mirror = mirror
        self.crop_aspect_4_3 = crop_aspect_4_3
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self.close()
        system = platform.system()
        backends = [cv2.CAP_ANY]
        if system == "Darwin":
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        elif system == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif system == "Linux":
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
                ok, _ = cap.read()
                if ok:
                    self._cap = cap
                    return True
                cap.release()
        return False

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        ts = time.perf_counter()
        if self.crop_aspect_4_3:
            fh, fw = frame.shape[:2]
            target_w = int(round(fh * 4.0 / 3.0))
            if fw > target_w + 8:
                x0 = (fw - target_w) // 2
                frame = frame[:, x0 : x0 + target_w]
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return ts, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def description(self) -> str:
        return f"摄像头 #{self.camera_index} ({self.width}x{self.height})"


class VideoFileFrameSource(FrameSource):
    """Deterministic video file playback source paced at native FPS."""

    def __init__(self, path: str | Path, loop: bool = True) -> None:
        self.path = Path(path)
        self.loop = loop
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 30.0
        self._last_read: float = 0.0
        self._sim_time: float = 0.0

    def open(self) -> bool:
        self.close()
        if not self.path.is_file():
            return False
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            return False
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and 5.0 <= fps <= 120.0 else 30.0
        self._cap = cap
        self._last_read = time.perf_counter()
        self._sim_time = self._last_read
        return True

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        if self._cap is None:
            return None
        dt = 1.0 / self._fps
        now = time.perf_counter()
        wait = dt - (now - self._last_read)
        if wait > 0.001:
            time.sleep(wait)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
        self._last_read = time.perf_counter()
        self._sim_time += dt
        return self._sim_time, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def description(self) -> str:
        return f"视频回放: {self.path.name} ({self._fps:.1f} FPS)"


class PhysiologicalPhantomSource(FrameSource):
    """Biophysical digital skin phantom for calibration, testing, and headless demos."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        heart_rate_bpm: float = 72.0,
        respiration_rpm: float = 15.0,
        mayer_hz: float = 0.10,
        realtime_pacing: bool = True,
        pulse_gain: float = 1.0,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.pulse_gain = pulse_gain
        self.heart_rate_bpm = heart_rate_bpm
        self.respiration_rpm = respiration_rpm
        self.mayer_hz = mayer_hz
        self.realtime_pacing = realtime_pacing

        self._opened = False
        self._frame_idx = 0
        self._start_wall = 0.0
        self._rng = np.random.default_rng(42)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = width * 0.50, height * 0.50
        rx, ry = width * 0.24, height * 0.36

        norm_dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        skin_mask = norm_dist2 <= 1.0

        left_eye = ((xx - (cx - rx * 0.38)) / (rx * 0.18)) ** 2 + ((yy - (cy - ry * 0.18)) / (ry * 0.08)) ** 2 <= 1.0
        right_eye = ((xx - (cx + rx * 0.38)) / (rx * 0.18)) ** 2 + ((yy - (cy - ry * 0.18)) / (ry * 0.08)) ** 2 <= 1.0
        mouth = ((xx - cx) / (rx * 0.30)) ** 2 + ((yy - (cy + ry * 0.48)) / (ry * 0.09)) ** 2 <= 1.0
        hair_cap = (yy < cy - ry * 0.72) & skin_mask

        self._perfused_mask = skin_mask & (~left_eye) & (~right_eye) & (~mouth) & (~hair_cap)

        forehead = np.exp(-(((xx - cx) / (rx * 0.55)) ** 2 + ((yy - (cy - ry * 0.46)) / (ry * 0.22)) ** 2))
        l_cheek = np.exp(-(((xx - (cx - rx * 0.45)) / (rx * 0.28)) ** 2 + ((yy - (cy + ry * 0.12)) / (ry * 0.22)) ** 2))
        r_cheek = np.exp(-(((xx - (cx + rx * 0.45)) / (rx * 0.28)) ** 2 + ((yy - (cy + ry * 0.12)) / (ry * 0.22)) ** 2))
        nose_tip = np.exp(-(((xx - cx) / (rx * 0.18)) ** 2 + ((yy - (cy + ry * 0.10)) / (ry * 0.18)) ** 2))

        amp = (0.35 + 0.85 * forehead + 0.75 * (l_cheek + r_cheek) + 0.45 * nose_tip) * self._perfused_mask
        self._amp_map = amp.astype(np.float32)

        radial = np.sqrt(np.clip(norm_dist2, 0.0, 1.5))
        vertical_grad = np.clip((yy - (cy - ry * 0.5)) / (1.5 * ry), 0.0, 1.0)
        self._phase_lag_rad = (0.22 * vertical_grad + 0.16 * radial + 0.18 * nose_tip).astype(np.float32)
        self._mayer_map = ((0.3 + 0.9 * nose_tip + 0.4 * radial) * self._perfused_mask).astype(np.float32)

        base = np.zeros((height, width, 3), dtype=np.float32)
        base[:, :] = (36.0, 32.0, 28.0)
        shade = np.clip(1.04 - 0.18 * norm_dist2, 0.75, 1.05)[..., None]
        skin_bgr = np.array([142.0, 166.0, 208.0], dtype=np.float32) * shade
        base = np.where(skin_mask[..., None], skin_bgr, base)
        base = np.where(hair_cap[..., None], np.array([35.0, 40.0, 48.0], dtype=np.float32), base)
        base = np.where((left_eye | right_eye)[..., None], np.array([62.0, 65.0, 72.0], dtype=np.float32), base)
        base = np.where(mouth[..., None], np.array([105.0, 108.0, 168.0], dtype=np.float32), base)
        self._base_bgr = base

    def open(self) -> bool:
        self._opened = True
        self._frame_idx = 0
        self._start_wall = time.perf_counter()
        return True

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        if not self._opened:
            return None

        t_rel = self._frame_idx / self.fps
        if self.realtime_pacing:
            target_wall = self._start_wall + t_rel
            now = time.perf_counter()
            if target_wall - now > 0.001:
                time.sleep(target_wall - now)
            ts = time.perf_counter()
        else:
            ts = t_rel

        f_hr = self.heart_rate_bpm / 60.0
        f_resp = self.respiration_rpm / 60.0
        rsa_phase_mod = 0.10 * np.sin(2.0 * np.pi * f_resp * t_rel)

        omega_t = 2.0 * np.pi * f_hr * t_rel + rsa_phase_mod - self._phase_lag_rad
        bvp = np.sin(omega_t) + 0.32 * np.sin(2.0 * omega_t + 0.45)

        resp_wave = np.sin(2.0 * np.pi * f_resp * t_rel)
        mayer_wave = np.sin(2.0 * np.pi * self.mayer_hz * t_rel)

        blood_vol = self.pulse_gain * (
            1.85 * self._amp_map * bvp
            + 0.55 * self._amp_map * resp_wave
            + 0.70 * self._mayer_map * mayer_wave
        )

        frame = self._base_bgr.copy()
        frame[:, :, 0] -= 0.42 * blood_vol
        frame[:, :, 1] -= 1.05 * blood_vol
        frame[:, :, 2] -= 0.18 * blood_vol

        noise = self._rng.normal(0.0, 0.25, size=frame.shape).astype(np.float32)
        frame = np.clip(frame + noise, 0.0, 255.0).astype(np.uint8)

        self._frame_idx += 1
        return ts, frame

    def close(self) -> None:
        self._opened = False

    @property
    def is_opened(self) -> bool:
        return self._opened

    @property
    def description(self) -> str:
        return f"数字皮肤体模 (HR={self.heart_rate_bpm:.0f} BPM)"
