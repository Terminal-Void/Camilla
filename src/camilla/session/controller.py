"""Application controller coordinating capture, vision, analytics, and UI state."""

from __future__ import annotations

from pathlib import Path
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from camilla.analytics.processor import SpatialPhysiologyAnalyzer
from camilla.assets_manager import ModelAssetManager
from camilla.domain.models import (
    BANDS,
    CHANNEL_PALETTE_RGBA,
    AnalyticsSnapshot,
    DetectorMode,
    ExtractorKind,
    GridCell,
    HeatmapLayer,
    MonitoringChannel,
    SourceMode,
    TargetDetection,
    TargetKind,
    TissueState,
)
from camilla.rppg.extractors import CHROMExtractor, POSExtractor, SpatialPulseExtractor
from camilla.rppg.toolbox_adapter import ToolboxNeuralEngine
from camilla.session.exporter import CSVSessionExporter
from camilla.session.ring_buffer import TemporalGridBuffer
from camilla.session.stream_tracker import CausalWaveformStreamer, ScrollingTraceBundle
from camilla.sources.sources import (
    CameraDeviceInfo,
    FrameSource,
    PhysiologicalPhantomSource,
    WebcamFrameSource,
    discover_cameras,
)
from camilla.vision.detectors import (
    AutoSubjectRecognizer,
    CustomROIDetector,
    FaceTargetDetector,
    HandSkinTargetDetector,
    TargetDetector,
)
from camilla.vision.grid_sampler import SpatialGridSampler
from camilla.vision.skin_segmenter import OpticalSkinSegmenter

log = logging.getLogger("camilla")


def _colormap_value(norm_v: float, diverging: bool = False) -> tuple[int, int, int]:
    """Return crisp RGB color tuple for [0, 1] scalar (diverging blue-white-red or viridis-like)."""
    v = float(np.clip(norm_v, 0.0, 1.0))
    if diverging:
        # Blue (-lag / lead) -> Neutral Teal -> Warm Coral (+lag / delayed)
        if v < 0.5:
            t = v * 2.0
            r = int(45 + 175 * t)
            g = int(145 + 85 * t)
            b = int(255 - 35 * t)
        else:
            t = (v - 0.5) * 2.0
            r = int(220 + 35 * t)
            g = int(230 - 145 * t)
            b = int(220 - 150 * t)
        return r, g, b

    # Perfusion / Quality sequential ramp: Deep Blue -> Teal -> Emerald -> Warm Gold -> Coral
    if v < 0.33:
        t = v / 0.33
        return int(25 + 15 * t), int(80 + 115 * t), int(150 + 55 * t)
    if v < 0.66:
        t = (v - 0.33) / 0.33
        return int(40 + 175 * t), int(195 + 30 * t), int(205 - 125 * t)
    t = (v - 0.66) / 0.34
    return int(215 + 40 * t), int(225 - 130 * t), int(80 - 20 * t)


class WorkbenchController:
    """Thread-safe facade managing background video/DSP threads and user interactions."""

    FRAME_W = 640
    FRAME_H = 480

    def __init__(self, initial_source: SourceMode = SourceMode.WEBCAM) -> None:
        self._assets = ModelAssetManager()
        self._segmenter = OpticalSkinSegmenter()

        self._face_det = FaceTargetDetector(self._assets, self._segmenter)
        self._hand_det = HandSkinTargetDetector(self._assets, self._segmenter)
        self._custom_det = CustomROIDetector(self._segmenter)
        self._auto_det = AutoSubjectRecognizer(self._face_det, self._hand_det)

        self._extractors: dict[ExtractorKind, SpatialPulseExtractor] = {
            ExtractorKind.POS: POSExtractor(),
            ExtractorKind.CHROM: CHROMExtractor(),
        }
        self._toolbox = ToolboxNeuralEngine(self._assets)
        self._sampler = SpatialGridSampler(rows=8, cols=8)
        self._buffer = TemporalGridBuffer(max_seconds=BANDS.buffer_max_sec, target_fs=30.0)
        self._streamer = CausalWaveformStreamer(fs=30.0, history_sec=BANDS.buffer_max_sec)
        self._analyzer = SpatialPhysiologyAnalyzer(fs=30.0)
        self._exporter = CSVSessionExporter()

        self._cameras: list[CameraDeviceInfo] = discover_cameras()
        self._camera_index: int = self._cameras[0].index if self._cameras else 0

        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._pipeline_gen: int = 0
        self._last_analytics_gen: int = -1
        self._last_buf_epoch: int = -1
        self._last_target_kind: TargetKind = TargetKind.NONE
        self._source_mode = initial_source
        self._detector_mode = DetectorMode.AUTO
        self._extractor_kind = ExtractorKind.POS
        self._heatmap_layer = HeatmapLayer.PERFUSION
        self._heatmap_opacity = 0.42
        self._merge_selection_mode = False

        self._source: Optional[FrameSource] = None
        self._pending_source: Optional[tuple[SourceMode, int]] = None
        self._pending_grid: Optional[int] = None
        self._reset_requested = False
        self._source_message = ""
        self._latest_rgba = np.zeros((self.FRAME_H, self.FRAME_W, 4), dtype=np.float32)
        self._latest_rgba[:, :, 3] = 1.0
        self._latest_frame_wh: tuple[int, int] = (self.FRAME_W, self.FRAME_H)
        self._latest_bbox: tuple[int, int, int, int] = (0, 0, self.FRAME_W, self.FRAME_H)
        self._latest_zone_tags: dict[tuple[int, int], str] = {}
        self._latest_snapshot: Optional[AnalyticsSnapshot] = None

        self._channels: list[MonitoringChannel] = []
        self._seed_default_channels(8, 8)

        self._stop_event: Optional[threading.Event] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._analytics_thread: Optional[threading.Thread] = None

    def _seed_default_channels(self, rows: int, cols: int) -> None:
        # Place CH-1 on forehead core (row ~15-20%, above eyebrows) and CH-2 on cheek core
        r_forehead = max(0, min(rows - 1, max(1, rows // 6) if rows >= 6 else 0))
        c_mid = max(0, min(cols - 1, cols // 2))
        r_cheek = max(0, min(rows - 1, int(round(rows * 0.56))))
        c_left = max(0, min(cols - 1, int(round(cols * 0.28))))
        self._channels = [
            MonitoringChannel(
                channel_id="CH-1",
                name="",
                color_rgba=CHANNEL_PALETTE_RGBA[0],
                cells=frozenset({GridCell(r_forehead, c_mid)}),
            ),
            MonitoringChannel(
                channel_id="CH-2",
                name="",
                color_rgba=CHANNEL_PALETTE_RGBA[1],
                cells=frozenset({GridCell(r_cheek, c_left)}),
            ),
        ]

    # ---- Lifecycle ----

    def _workers_alive(self) -> bool:
        cap_alive = self._capture_thread is not None and self._capture_thread.is_alive()
        ana_alive = self._analytics_thread is not None and self._analytics_thread.is_alive()
        return cap_alive or ana_alive

    def start(self, allow_model_download: bool = True) -> bool:
        """Start background capture and analytics workers.

        Refuses to launch a second set of workers if a previous stop() timed out
        and an older worker is still blocked.
        """
        with self._lifecycle_lock:
            if self._workers_alive():
                if self._stop_event is not None and not self._stop_event.is_set():
                    return True
                log.warning("Previous worker threads have not exited yet; refusing concurrent restart")
                return False

            self._auto_det.ensure_initialized(allow_download=allow_model_download)
            self._request_source(self._source_mode, self._camera_index)
            self._apply_pending_requests()  # open synchronously once at launch

            stop_event = threading.Event()
            self._stop_event = stop_event
            self._capture_thread = threading.Thread(
                target=self._capture_loop, args=(stop_event,), daemon=True, name="camilla-capture"
            )
            self._analytics_thread = threading.Thread(
                target=self._analytics_loop, args=(stop_event,), daemon=True, name="camilla-analytics"
            )
            self._capture_thread.start()
            self._analytics_thread.start()
            return True

    def stop(self, timeout: float = 3.0) -> bool:
        """Signal workers to stop and release native handles only once they exit."""
        with self._lifecycle_lock:
            if self._stop_event is not None:
                self._stop_event.set()
            if self._capture_thread is not None:
                self._capture_thread.join(timeout=timeout)
            if self._analytics_thread is not None:
                self._analytics_thread.join(timeout=timeout)

            if not self._workers_alive():
                self._stop_event = None
                self._capture_thread = None
                self._analytics_thread = None
                if self._source is not None:
                    self._source.close()
                    self._source = None
                self._auto_det.close()
                self._custom_det_close()
                return True

            log.warning("Worker thread still running after stop() timeout; deferring cleanup")
            return False

    def _custom_det_close(self) -> None:
        close = getattr(self._custom_det, "close", None)
        if callable(close):
            close()

    # ---- Requests executed ONLY on the capture thread (no cross-thread races) ----

    def _request_source(self, mode: SourceMode, camera_index: int) -> None:
        with self._state_lock:
            self._pending_source = (mode, int(camera_index))

    def _request_reset(self) -> None:
        with self._state_lock:
            self._reset_requested = True

    def _apply_pending_requests(self) -> None:
        with self._state_lock:
            pending_src = self._pending_source
            self._pending_source = None
            pending_grid = self._pending_grid
            self._pending_grid = None
            do_reset = self._reset_requested
            self._reset_requested = False

        if pending_src is not None:
            mode, cam_idx = pending_src
            if self._source is not None:
                self._source.close()
                self._source = None
            src, actual_mode, msg = self._create_source(mode, cam_idx)
            self._source = src
            with self._state_lock:
                self._source_mode = actual_mode
                self._camera_index = cam_idx
                self._source_message = msg
            do_reset = True

        if pending_grid is not None:
            self._sampler.set_dimensions(pending_grid, pending_grid)
            with self._state_lock:
                self._seed_default_channels(pending_grid, pending_grid)
                self._latest_snapshot = None
            do_reset = True

        if do_reset:
            self._auto_det.reset()
            self._face_det.reset()
            self._hand_det.reset()
            self._buffer.clear()
            self._streamer.clear()
            self._toolbox.clear_result()
            # Increment pipeline generation; analytics thread observes gen change and
            # resets its own analyzer state without concurrent mutation or stale writeback.
            with self._state_lock:
                self._pipeline_gen += 1
                self._latest_snapshot = None

    def _create_source(self, mode: SourceMode, camera_index: int) -> tuple[FrameSource, SourceMode, str]:
        if mode == SourceMode.WEBCAM:
            # Request 1280x720 and center-crop to 960x720 (4:3). When the camera
            # negotiates this mode, each grid cell receives up to 2.25x more pixel samples
            # than at 640x480. Pixel count alone does not establish an optical SNR gain.
            cam = WebcamFrameSource(
                camera_index=camera_index,
                width=1280,
                height=720,
                target_fps=30,
            )
            if cam.open():
                return cam, SourceMode.WEBCAM, ""
            msg = f"摄像头 #{camera_index} 无法打开 (权限或被占用)，已回退到数字体模"
        else:
            msg = ""
        phantom = PhysiologicalPhantomSource(width=self.FRAME_W, height=self.FRAME_H, fps=30.0)
        phantom.open()
        return phantom, SourceMode.PHANTOM, msg

    # ---- Camera & Configuration Mutators ----

    def list_cameras(self, refresh: bool = False) -> list[CameraDeviceInfo]:
        if refresh:
            self._cameras = discover_cameras()
        return list(self._cameras)

    @property
    def camera_index(self) -> int:
        return self._camera_index

    def select_camera(self, camera_index: int) -> None:
        self._request_source(SourceMode.WEBCAM, camera_index)

    def set_source_mode(self, mode: SourceMode) -> None:
        self._request_source(mode, self._camera_index)

    @property
    def source_mode(self) -> SourceMode:
        return self._source_mode

    @property
    def source_pending(self) -> bool:
        with self._state_lock:
            return self._pending_source is not None

    @property
    def source_message(self) -> str:
        return self._source_message

    def set_detector_mode(self, mode: DetectorMode) -> None:
        with self._state_lock:
            self._detector_mode = mode
        self._request_reset()

    def set_extractor_kind(self, kind: ExtractorKind) -> None:
        with self._state_lock:
            self._extractor_kind = kind
        self._request_reset()

    def set_toolbox_enabled(self, enabled: bool) -> None:
        self._toolbox.set_enabled(enabled, async_load=True)

    def set_heatmap_layer(self, layer: HeatmapLayer) -> None:
        with self._state_lock:
            self._heatmap_layer = layer

    def set_heatmap_opacity(self, opacity: float) -> None:
        with self._state_lock:
            self._heatmap_opacity = float(np.clip(opacity, 0.0, 0.85))

    def set_merge_selection_mode(self, merge: bool) -> None:
        with self._state_lock:
            self._merge_selection_mode = merge

    def set_grid_size(self, size: int) -> None:
        s = max(4, min(16, int(size)))
        with self._state_lock:
            self._pending_grid = s

    # ---- Interactive Grid Selection ----

    def handle_canvas_click(self, px_x: float, px_y: float) -> None:
        with self._state_lock:
            fw, fh = self._latest_frame_wh
            fx = px_x * (fw / float(self.FRAME_W))
            fy = px_y * (fh / float(self.FRAME_H))
            bx, by, bw, bh = self._latest_bbox
            rows, cols = self._sampler.rows, self._sampler.cols
            if not (bx <= fx < bx + bw and by <= fy < by + bh):
                return
            col = int((fx - bx) * cols / max(bw, 1))
            row = int((fy - by) * rows / max(bh, 1))
            col = max(0, min(cols - 1, col))
            row = max(0, min(rows - 1, row))
            cell = GridCell(row=row, col=col)
            zone_name = self._latest_zone_tags.get((row, col), "")

            if self._merge_selection_mode and self._channels:
                # Toggle cell inside the last active partition group
                last = self._channels[-1]
                updated_cells = set(last.cells)
                if cell in updated_cells and len(updated_cells) > 1:
                    updated_cells.remove(cell)
                else:
                    updated_cells.add(cell)
                self._channels[-1] = MonitoringChannel(
                    channel_id=last.channel_id,
                    name=last.name or zone_name,
                    color_rgba=last.color_rgba,
                    cells=frozenset(updated_cells),
                )
                return

            # Normal click: toggle single-cell channel or add up to 4 clean channels
            for idx, ch in enumerate(self._channels):
                if cell in ch.cells and len(ch.cells) == 1:
                    self._channels.pop(idx)
                    self._renumber_channels()
                    return

            if len(self._channels) >= len(CHANNEL_PALETTE_RGBA):
                self._channels.pop(0)

            next_idx = len(self._channels)
            self._channels.append(
                MonitoringChannel(
                    channel_id=f"CH-{next_idx + 1}",
                    name=zone_name,
                    color_rgba=CHANNEL_PALETTE_RGBA[next_idx % len(CHANNEL_PALETTE_RGBA)],
                    cells=frozenset({cell}),
                )
            )
            self._renumber_channels()

    def _renumber_channels(self) -> None:
        rebuilt: list[MonitoringChannel] = []
        for idx, ch in enumerate(self._channels):
            rebuilt.append(
                MonitoringChannel(
                    channel_id=f"CH-{idx + 1}",
                    name=ch.name,
                    color_rgba=CHANNEL_PALETTE_RGBA[idx % len(CHANNEL_PALETTE_RGBA)],
                    cells=ch.cells,
                )
            )
        self._channels = rebuilt

    def clear_channels(self) -> None:
        with self._state_lock:
            self._channels.clear()

    def export_current_csv(self) -> Optional[tuple[Path, Path]]:
        snap = self.get_snapshot()
        if snap is None or len(snap.global_timestamps) == 0:
            return None
        return self._exporter.export(snap)

    # ---- Readout Accessors for UI ----

    def get_frame_rgba(self) -> np.ndarray:
        with self._state_lock:
            return self._latest_rgba.copy()

    def get_snapshot(self) -> Optional[AnalyticsSnapshot]:
        with self._state_lock:
            return self._latest_snapshot

    def get_scrolling_traces(
        self,
        focus_channel_idx: int = 0,
        bvp_window_sec: float = 8.0,
        band_window_sec: float = 10.0,
    ) -> tuple[list[MonitoringChannel], Optional[ScrollingTraceBundle]]:
        with self._state_lock:
            channels = list(self._channels)
        bundle = self._streamer.get_scrolling_traces(
            channels=channels,
            focus_channel_idx=focus_channel_idx,
            now_ts=time.perf_counter(),
            bvp_window_sec=bvp_window_sec,
            band_window_sec=band_window_sec,
        )
        return channels, bundle

    # ---- Background Threads ----

    def _active_detector(self) -> TargetDetector:
        mode = self._detector_mode
        if mode == DetectorMode.FACE:
            return self._face_det
        if mode == DetectorMode.HAND_SKIN:
            return self._hand_det
        if mode == DetectorMode.CUSTOM_ROI:
            return self._custom_det
        return self._auto_det

    def _capture_loop(self, stop_event: threading.Event) -> None:
        try:
            while not stop_event.is_set():
                try:
                    self._capture_step()
                except Exception:  # keep the pipeline alive; one bad frame must not freeze the UI
                    log.exception("capture step failed")
                    stop_event.wait(0.05)
        finally:
            # Only close self._source if this generation is still the active owner
            if self._stop_event is stop_event and self._source is not None:
                self._source.close()
                self._source = None

    def _capture_step(self) -> None:
        self._apply_pending_requests()
        src = self._source
        if src is None or not src.is_opened:
            time.sleep(0.03)
            return
        item = src.read()
        if item is None:
            time.sleep(0.01)
            return

        ts, frame_bgr = item
        fh, fw = frame_bgr.shape[:2]

        with self._state_lock:
            det_strategy = self._active_detector()
            rows, cols = self._sampler.rows, self._sampler.cols
            layer = self._heatmap_layer
            opacity = self._heatmap_opacity
            ext_kind = self._extractor_kind
            snap = self._latest_snapshot
            channels = list(self._channels)

        detection = det_strategy.detect(frame_bgr, grid_shape=(rows, cols))
        motion = getattr(det_strategy, "motion_level", 0.0)
        sample = self._sampler.sample(ts, frame_bgr, detection, motion_level=motion)
        self._buffer.push(sample)
        self._streamer.push(sample, ext_kind)

        rgba_float = self._compose_overlay(frame_bgr, detection, rows, cols, layer, opacity, snap, channels)
        with self._state_lock:
            self._latest_rgba = rgba_float
            self._latest_frame_wh = (fw, fh)
            self._latest_bbox = detection.bbox
            self._latest_zone_tags = dict(detection.zone_tags)

    def _analytics_loop(self, stop_event: threading.Event) -> None:
        tick_counter = 0
        while not stop_event.wait(0.10):  # 10 Hz analytics refresh, wakes immediately on stop
            try:
                self._analytics_step(tick_counter)
            except Exception:
                log.exception("analytics step failed")
            tick_counter += 1

    STALE_AFTER_SEC = 1.0

    def _analytics_step(self, tick_counter: int) -> None:
        with self._state_lock:
            gen = self._pipeline_gen
            extractor = self._extractors[self._extractor_kind]
            channels = list(self._channels)
            rows, cols = self._sampler.rows, self._sampler.cols

        if gen != self._last_analytics_gen:
            self._analyzer.reset_tracker()
            self._last_analytics_gen = gen
            self._last_buf_epoch = -1
            self._last_target_kind = TargetKind.NONE

        tb_enabled = self._toolbox.state.enabled
        win = self._buffer.get_resampled(include_crops=tb_enabled)
        if win is None or (time.perf_counter() - win.last_arrival_wall) > self.STALE_AFTER_SEC:
            # Subject lost or no fresh arrivals: reset HR tracker and clear stale display
            self._analyzer.reset_tracker()
            self._last_target_kind = TargetKind.NONE
            with self._state_lock:
                if self._pipeline_gen == gen:
                    self._latest_snapshot = None
            return

        if win.epoch != self._last_buf_epoch or (
            self._last_target_kind != TargetKind.NONE and win.target_kind != self._last_target_kind
        ):
            self._analyzer.reset_tracker()
        self._last_buf_epoch = win.epoch
        self._last_target_kind = win.target_kind

        # Run TS-CAN every 3rd analytics tick (~3.3 Hz) when enabled
        tb_state = self._toolbox.state
        if tb_enabled and win.crops_72_rgb is not None and (tick_counter % 3 == 0):
            tb_state = self._toolbox.infer(
                win.timestamps,
                win.crops_72_rgb,
                (rows, cols),
                fs=30.0,
                target_kind=win.target_kind,
            )

        # Sync channel anatomical zone names if initially empty
        named_channels: list[MonitoringChannel] = []
        for ch in channels:
            if not ch.name and len(ch.cells) == 1:
                c0 = next(iter(ch.cells))
                z_tag = win.zone_tags.get((c0.row, c0.col), "")
                if z_tag:
                    ch = MonitoringChannel(ch.channel_id, z_tag, ch.color_rgba, ch.cells)
            named_channels.append(ch)

        snapshot = self._analyzer.analyze(
            timestamps=win.timestamps,
            rgb_grid_seq=win.rgb_grid,
            skin_coverage_latest=win.skin_coverage,
            target_kind=win.target_kind,
            target_label=win.target_label,
            fps=win.effective_fps,
            extractor=extractor,
            selected_channels=named_channels,
            toolbox_state=tb_state,
            mean_motion_level=win.mean_motion_level,
            max_frame_gap_sec=win.max_frame_gap_sec,
        )
        # Discard snapshot if pipeline generation or buffer epoch changed mid-analysis
        with self._state_lock:
            if self._pipeline_gen == gen and self._buffer.epoch == win.epoch:
                self._latest_snapshot = snapshot

    def _compose_overlay(
        self,
        frame_bgr: np.ndarray,
        detection: TargetDetection,
        rows: int,
        cols: int,
        layer: HeatmapLayer,
        opacity: float,
        snap: Optional[AnalyticsSnapshot],
        channels: list[MonitoringChannel],
    ) -> np.ndarray:
        canvas = frame_bgr.copy()

        if detection.kind != TargetKind.NONE:
            bx, by, bw, bh = detection.bbox
            cell_w = bw / max(cols, 1)
            cell_h = bh / max(rows, 1)

            # Render spatial heatmap overlay inside valid skin grid cells
            if snap is not None and snap.grid_rows == rows and snap.grid_cols == cols and opacity > 0.01:
                overlay = canvas.copy()
                p_max = max(float(np.percentile(snap.perfusion_map, 95)), 0.8)
                for r in range(rows):
                    y0 = int(round(by + r * cell_h))
                    y1 = int(round(by + (r + 1) * cell_h))
                    for c in range(cols):
                        cov = float(snap.skin_coverage_map[r, c])
                        if cov < 0.22:
                            continue
                        x0 = int(round(bx + c * cell_w))
                        x1 = int(round(bx + (c + 1) * cell_w))

                        if layer == HeatmapLayer.PERFUSION:
                            norm_v = float(snap.perfusion_map[r, c]) / p_max
                            rgb_c = _colormap_value(norm_v, diverging=False)
                        elif layer == HeatmapLayer.PHASE_LAG:
                            # Map [-80 ms, +80 ms] onto diverging colormap
                            norm_v = (float(snap.phase_ms_map[r, c]) + 80.0) / 160.0
                            rgb_c = _colormap_value(norm_v, diverging=True)
                        else:
                            att = snap.toolbox.attention_grid
                            if snap.toolbox.enabled and att is not None and att.shape == (rows, cols):
                                norm_v = float(att[r, c])
                            else:
                                norm_v = (float(snap.snr_db_map[r, c]) + 4.0) / 14.0
                            rgb_c = _colormap_value(norm_v, diverging=False)

                        bgr_c = (rgb_c[2], rgb_c[1], rgb_c[0])
                        cv2.rectangle(overlay, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), bgr_c, -1)

                cell_alpha = float(np.clip(opacity, 0.0, 0.85))
                cv2.addWeighted(overlay, cell_alpha, canvas, 1.0 - cell_alpha, 0.0, dst=canvas)

            # Draw clean subtle grid lines & outer ROI frame
            grid_color = (150, 165, 175)
            for r in range(1, rows):
                gy = int(round(by + r * cell_h))
                cv2.line(canvas, (bx, gy), (bx + bw, gy), grid_color, 1, cv2.LINE_AA)
            for c in range(1, cols):
                gx = int(round(bx + c * cell_w))
                cv2.line(canvas, (gx, by), (gx, by + bh), grid_color, 1, cv2.LINE_AA)

            box_color = (110, 230, 175) if (snap and snap.has_coherent_signal) else (120, 195, 240)
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), box_color, 2, cv2.LINE_AA)

            # Highlight user-selected MonitoringChannels with crisp colored borders & ID tags
            for ch in channels:
                r_c, g_c, b_c, _ = ch.color_rgba
                bgr_ch = (b_c, g_c, r_c)
                sorted_cells = sorted(ch.cells)
                for idx, cell in enumerate(sorted_cells):
                    if 0 <= cell.row < rows and 0 <= cell.col < cols:
                        x0 = int(round(bx + cell.col * cell_w))
                        y0 = int(round(by + cell.row * cell_h))
                        x1 = int(round(bx + (cell.col + 1) * cell_w))
                        y1 = int(round(by + (cell.row + 1) * cell_h))
                        cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), bgr_ch, 2, cv2.LINE_AA)
                        if idx == 0:
                            tag = ch.channel_id.replace("CH-", "#")
                            cv2.putText(
                                canvas,
                                tag,
                                (x0 + 4, y0 + 15),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.44,
                                bgr_ch,
                                1,
                                cv2.LINE_AA,
                            )

        # Resize overlaid canvas to fixed UI texture size and convert BGR -> RGBA float32
        if canvas.shape[1] != self.FRAME_W or canvas.shape[0] != self.FRAME_H:
            canvas = cv2.resize(canvas, (self.FRAME_W, self.FRAME_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        alpha_ch = np.ones((self.FRAME_H, self.FRAME_W, 1), dtype=np.float32)
        return np.concatenate([rgb, alpha_ch], axis=-1)
