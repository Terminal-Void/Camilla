"""Regression tests for bugs found during hands-on review."""

from __future__ import annotations

import numpy as np

from camilla.analytics.processor import SpatialPhysiologyAnalyzer
from camilla.domain import (
    CHANNEL_PALETTE_RGBA,
    GridCell,
    GridFrameSample,
    MonitoringChannel,
    SourceMode,
    TargetKind,
)
from camilla.rppg import POSExtractor
from camilla.session import TemporalGridBuffer, WorkbenchController


def _sample(ts: float, kind: TargetKind, g: float) -> GridFrameSample:
    rgb = np.full((4, 4, 3), [180.0, g, 130.0], dtype=np.float32)
    cov = np.ones((4, 4), dtype=np.float32)
    if kind == TargetKind.NONE:
        rgb[:] = 0.0
        cov[:] = 0.0
    return GridFrameSample(ts, rgb, cov, 0.0, kind, "t")


def test_buffer_ignores_no_target_samples() -> None:
    """A detector dropout must not inject all-zero RGB frames into the analysis window."""
    buf = TemporalGridBuffer(max_seconds=12.0, target_fs=30.0)
    for i in range(90):
        buf.push(_sample(i / 30.0, TargetKind.FACE, 150.0))
    for i in range(90, 96):  # 6 lost frames
        buf.push(_sample(i / 30.0, TargetKind.NONE, 0.0))
    for i in range(96, 150):
        buf.push(_sample(i / 30.0, TargetKind.FACE, 150.0))

    win = buf.get_resampled()
    assert win is not None
    assert float(win.rgb_grid.min()) > 100.0  # no zero-injected frames


def test_long_gap_discards_stale_history() -> None:
    buf = TemporalGridBuffer(max_seconds=12.0, target_fs=30.0)
    for i in range(60):
        buf.push(_sample(i / 30.0, TargetKind.FACE, 150.0))
    buf.push(_sample(10.0, TargetKind.FACE, 150.0))  # 8 s later -> old history is invalid
    assert buf.get_resampled() is None  # only a single fresh sample remains


def test_channel_bpm_never_reports_double_or_half_rate() -> None:
    """One noisy cell with strong 0.5x sway must not report ~half (or double) the heart rate."""
    fs, secs, hr = 30.0, 10.0, 105.0
    t = np.arange(int(fs * secs)) / fs
    rng = np.random.default_rng(3)
    rows = cols = 8
    rgb = np.empty((len(t), rows, cols, 3), dtype=np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 180.0, 140.0, 120.0
    pulse = np.sin(2 * np.pi * (hr / 60.0) * t + 0.3 * np.sin(2 * np.pi * 0.25 * t))
    rgb[..., 1] -= (0.5 * pulse)[:, None, None]
    rgb += rng.normal(0, 0.12, rgb.shape).astype(np.float32)
    # Noisy cell (3,3): sway at hr/2 that is 2x stronger than its own pulse
    sway = np.sin(2 * np.pi * (hr / 120.0) * t)
    rgb[:, 3, 3, :] += (1.0 * sway)[:, None] * np.array([1.0, 1.0, 1.0], dtype=np.float32)

    cov = np.ones((rows, cols), dtype=np.float32)
    ch = [MonitoringChannel("CH-1", "", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(3, 3)}))]
    snap = SpatialPhysiologyAnalyzer(30.0).analyze(
        t, rgb, cov, TargetKind.FACE, "face", 30.0, POSExtractor(), ch
    )
    assert abs(snap.global_bpm - hr) < 3.0
    bpm = snap.channels[0].bpm
    assert bpm == 0.0 or abs(bpm - hr) < 6.0, f"channel reported {bpm}"


def test_camera_switch_failure_falls_back_safely() -> None:
    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    ctrl.select_camera(99)  # non-existent device
    assert ctrl.source_pending is True
    ctrl._apply_pending_requests()  # executed on the capture thread in the real app
    assert ctrl.source_pending is False
    assert ctrl.source_mode == SourceMode.PHANTOM
    assert "99" in ctrl.source_message


def test_short_window_does_not_report_unreliable_heart_rate() -> None:
    """With only ~3 s of data the frequency resolution is ~20 BPM: must show warm-up, not a number."""
    fs = 30.0
    t = np.arange(int(3.0 * fs)) / fs
    rgb = np.empty((len(t), 6, 6, 3), dtype=np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 180.0, 140.0, 120.0
    rgb[..., 1] -= (0.5 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    snap = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb, np.ones((6, 6), dtype=np.float32), TargetKind.FACE, "face", fs, POSExtractor(), []
    )
    assert snap.global_bpm == 0.0
    assert snap.is_living_skin is False
    assert "预热" in snap.liveness_status


def test_non_realtime_timestamps_do_not_trigger_false_staleness() -> None:
    """Sampling timestamps starting at 0.0 must stay fresh based on arrival wall clock."""
    import time

    buf = TemporalGridBuffer(max_seconds=24.0, target_fs=30.0)
    for i in range(60):
        buf.push(_sample(i / 30.0, TargetKind.FACE, 150.0))
    win = buf.get_resampled()
    assert win is not None
    assert float(win.timestamps[-1]) < 5.0
    assert (time.perf_counter() - win.last_arrival_wall) < 1.0


def test_grid_sampler_non_square_bounds_and_zero_rejection() -> None:
    """8 rows x 4 cols on a 4x8 px box must sample cleanly; undersized box must return NONE."""
    from camilla.domain import TargetDetection
    from camilla.vision import SpatialGridSampler

    frame = np.full((32, 32, 3), 140, dtype=np.uint8)
    sampler = SpatialGridSampler(rows=8, cols=4)

    # Exact valid non-square box: width=4 (cols), height=8 (rows)
    det_ok = TargetDetection(
        kind=TargetKind.FACE,
        label="ok",
        confidence=1.0,
        bbox=(4, 4, 4, 8),
        skin_mask_roi=np.ones((8, 4), dtype=bool),
    )
    sample_ok = sampler.sample(1.0, frame, det_ok)
    assert sample_ok.target_kind == TargetKind.FACE
    assert float(np.mean(sample_ok.grid_rgb)) > 100.0

    # Undersized box: width=3 < cols=4 -> must return TargetKind.NONE and be rejected by buffer
    det_small = TargetDetection(
        kind=TargetKind.FACE,
        label="small",
        confidence=1.0,
        bbox=(4, 4, 3, 8),
        skin_mask_roi=np.ones((8, 3), dtype=bool),
    )
    sample_small = sampler.sample(1.0, frame, det_small)
    assert sample_small.target_kind == TargetKind.NONE

    buf = TemporalGridBuffer()
    buf.push(sample_small)
    assert buf.get_resampled() is None


def test_custom_roi_out_of_bounds_never_crashes() -> None:
    from camilla.vision import CustomROIDetector, OpticalSkinSegmenter

    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    det = CustomROIDetector(OpticalSkinSegmenter(), norm_rect=(1.2, 1.2, 1.5, 1.5))
    res = det.detect(frame, (8, 8))
    assert res.kind == TargetKind.NONE


def test_consecutive_csv_exports_never_overwrite(tmp_path) -> None:
    from camilla.session import CSVSessionExporter

    fs = 30.0
    t = np.arange(300) / fs
    rgb = np.full((len(t), 4, 4, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb[..., 1] -= (1.0 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    snap = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb, np.ones((4, 4), dtype=np.float32), TargetKind.FACE, "face", fs, POSExtractor(), []
    )
    exporter = CSVSessionExporter(output_dir=tmp_path)
    w1, g1 = exporter.export(snap)
    w2, g2 = exporter.export(snap)
    assert len({w1, g1, w2, g2}) == 4
    assert all(p.is_file() for p in (w1, g1, w2, g2))


def test_quality_gates_reject_subnoise_motion_low_fps_and_enforce_mayer_window() -> None:
    fs = 30.0
    t = np.arange(300) / fs  # 10 s
    cov = np.ones((4, 4), dtype=np.float32)

    # 1. Sub-noise amplitude (< 0.25 ‰ AC/DC) must NOT pass coherence gate
    rgb_tiny = np.full((len(t), 4, 4, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb_tiny[..., 1] -= (0.004 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    snap_tiny = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_tiny, cov, TargetKind.FACE, "face", fs, POSExtractor(), []
    )
    assert snap_tiny.is_living_skin is False

    # 2. Normal amplitude (1.2 gray levels ~ 12 ‰) fails under low FPS, motion, or frame drops,
    #    and must WITHHOLD global & channel heart rate readouts when quality fails.
    rgb_ok = np.full((len(t), 4, 4, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb_ok[..., 1] -= (1.2 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    ch = [MonitoringChannel("CH-1", "", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(0, 0)}))]

    snap_low_fps = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_ok, cov, TargetKind.FACE, "face", 8.0, POSExtractor(), ch
    )
    assert snap_low_fps.is_living_skin is False
    assert snap_low_fps.global_bpm == 0.0 and snap_low_fps.channels[0].bpm == 0.0

    snap_motion = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_ok, cov, TargetKind.FACE, "face", 30.0, POSExtractor(), ch, mean_motion_level=0.08
    )
    assert snap_motion.is_living_skin is False
    assert snap_motion.global_bpm == 0.0 and snap_motion.channels[0].bpm == 0.0

    snap_drop = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_ok, cov, TargetKind.FACE, "face", 30.0, POSExtractor(), ch, max_frame_gap_sec=0.40
    )
    assert snap_drop.is_living_skin is False
    assert snap_drop.global_bpm == 0.0 and snap_drop.channels[0].bpm == 0.0

    assert snap_tiny.global_bpm == 0.0

    # 3. Exploratory low-freq band must be invalid at 10 s and valid at 21 s (>= 20 s)
    analyzer = SpatialPhysiologyAnalyzer(fs)
    b10 = analyzer.filters.decompose_bands(t, np.sin(2 * np.pi * 1.2 * t))
    assert b10.mayer_valid is False
    assert float(np.max(np.abs(b10.mayer))) == 0.0

    t21 = np.arange(630) / fs
    b21 = analyzer.filters.decompose_bands(t21, np.sin(2 * np.pi * 1.2 * t21), np.sin(2 * np.pi * 0.1 * t21))
    assert b21.mayer_valid is True
    assert float(np.std(b21.mayer)) > 0.1


def test_stop_and_restart_preserves_mediapipe_landmarker() -> None:
    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    had_face_mp = ctrl._face_det._landmarker is not None
    ctrl.start()
    ctrl.stop()
    assert ctrl._face_det._landmarker is None
    ctrl.start()
    assert (ctrl._face_det._landmarker is not None) == had_face_mp
    ctrl.stop()


def test_tscan_window_gate_and_immutable_state() -> None:
    from camilla.assets_manager import ModelAssetManager
    from camilla.rppg import ToolboxNeuralEngine

    eng = ToolboxNeuralEngine(ModelAssetManager())
    before_ref = eng.state
    eng.set_enabled(True, async_load=False)
    # Previous snapshot object must NOT have been mutated in place
    assert before_ref.enabled is False
    assert eng.state.enabled is True and eng.state.is_ready is True

    # 3 s clip (90 frames < 180) must withhold BPM ("预热中")
    crops_short = np.random.default_rng(1).integers(90, 175, size=(90, 72, 72, 3), dtype=np.uint8)
    st_short = eng.infer(np.arange(90, dtype=np.float32) / 30.0, crops_short, (8, 8), fs=30.0)
    assert st_short.bpm == 0.0
    assert "预热" in st_short.status_text

    # 6 s clip (180 frames) reports BPM; non-face domain includes domain note
    crops_long = np.random.default_rng(2).integers(90, 175, size=(180, 72, 72, 3), dtype=np.uint8)
    st_long = eng.infer(
        np.arange(180, dtype=np.float32) / 30.0,
        crops_long,
        (8, 8),
        fs=30.0,
        target_kind=TargetKind.HAND_SKIN,
    )
    assert st_long.bpm > 0.0
    assert "非人脸" in st_long.status_text


def test_blocked_capture_thread_prevents_concurrent_restart() -> None:
    """If stop() times out on a blocked source, start() must refuse spawning a duplicate thread."""
    import threading
    from camilla.sources import FrameSource

    unblock = threading.Event()
    entered_read = threading.Event()

    class BlockingSource(FrameSource):
        def open(self) -> bool:
            return True

        def read(self):
            entered_read.set()
            unblock.wait(timeout=2.0)
            return None

        def close(self) -> None:
            pass

        @property
        def is_opened(self) -> bool:
            return True

        @property
        def description(self) -> str:
            return "blocking"

    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    assert ctrl.start(allow_model_download=False) is True
    ctrl._source = BlockingSource()
    assert entered_read.wait(timeout=1.0)

    # Stop times out while read() is blocked -> must refuse duplicate start()
    assert ctrl.stop(timeout=0.05) is False
    assert ctrl.start(allow_model_download=False) is False

    # Unblock old worker -> cleanup succeeds -> subsequent start() works cleanly
    unblock.set()
    assert ctrl.stop(timeout=2.0) is True
    assert ctrl.start(allow_model_download=False) is True
    assert ctrl.stop(timeout=2.0) is True


def test_target_kind_switch_clears_buffer_and_streamer() -> None:
    """Switching from FACE to HAND_SKIN must clear previous target frames immediately."""
    from camilla.domain import ExtractorKind
    from camilla.session import CausalWaveformStreamer

    buf = TemporalGridBuffer(max_seconds=25.0, target_fs=30.0)
    streamer = CausalWaveformStreamer(fs=30.0)

    for i in range(180):
        s = _sample(i / 30.0, TargetKind.FACE, 150.0)
        buf.push(s)
        streamer.push(s, ExtractorKind.POS)

    epoch_face = buf.epoch
    assert buf.get_resampled() is not None

    # First HAND_SKIN frame must wipe the 6 s of FACE frames & increment epoch
    s_hand = _sample(180 / 30.0, TargetKind.HAND_SKIN, 150.0)
    buf.push(s_hand)
    streamer.push(s_hand, ExtractorKind.POS)
    assert buf.epoch > epoch_face
    assert buf.get_resampled() is None  # only 1 fresh hand frame exists


def test_grid_resize_with_old_tscan_attention_does_not_crash() -> None:
    """Rendering QUALITY layer after 8x8 -> 12x12 switch must never raise IndexError."""
    from camilla.domain import HeatmapLayer, TargetDetection, ToolboxState

    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    fs = 30.0
    t = np.arange(300) / fs
    rgb = np.full((len(t), 12, 12, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb[..., 1] -= (1.0 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]

    # Inject a mismatched 8x8 attention grid into a 12x12 snapshot
    stale_tb = ToolboxState(
        enabled=True,
        is_ready=True,
        attention_grid=np.ones((8, 8), dtype=np.float32) * 0.5,
    )
    snap = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb, np.ones((12, 12), dtype=np.float32), TargetKind.FACE, "face", fs, POSExtractor(), [], stale_tb
    )
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    det = TargetDetection(TargetKind.FACE, "face", 1.0, (40, 40, 240, 240), np.ones((240, 240), dtype=bool))

    rgba = ctrl._compose_overlay(frame, det, 12, 12, HeatmapLayer.QUALITY, 0.5, snap, [])
    assert rgba.shape == (480, 640, 4)

    # Grid reset must also clear ToolboxNeuralEngine cached attention_grid
    ctrl._toolbox._state = stale_tb
    ctrl.set_grid_size(12)
    ctrl._apply_pending_requests()
    assert ctrl._toolbox.state.attention_grid is None


def test_single_cell_loo_plv_does_not_self_reference() -> None:
    """When only 1 grid cell has valid coverage, LOO-PLV must be 0.0 (never self-referenced 1.0)."""
    fs = 30.0
    t = np.arange(300) / fs
    rgb = np.full((len(t), 4, 4, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb[:, 1, 1, 1] -= 1.2 * np.sin(2 * np.pi * 1.2 * t)
    cov = np.zeros((4, 4), dtype=np.float32)
    cov[1, 1] = 1.0  # Single valid cell occupies 100% of weight

    ch = [MonitoringChannel("CH-1", "", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(1, 1)}))]
    snap = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb, cov, TargetKind.FACE, "face", fs, POSExtractor(), ch
    )
    assert snap.is_living_skin is False
    assert snap.global_plv == 0.0
    assert snap.channels[0].plv == 0.0


def test_ac_dc_consistent_across_coverage_and_toolbox_truly_immutable() -> None:
    """Map AC/DC and channel AC/DC must match regardless of coverage; ToolboxState must be frozen."""
    from dataclasses import FrozenInstanceError
    import pytest
    from camilla.domain import ToolboxState

    fs = 30.0
    t = np.arange(300) / fs
    rgb = np.full((len(t), 4, 4, 3), [180.0, 140.0, 120.0], dtype=np.float32)
    rgb[..., 1] -= (1.2 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    cov = np.full((4, 4), 0.5, dtype=np.float32)  # 50% coverage

    ch = [MonitoringChannel("CH-1", "", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(0, 0)}))]
    snap = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb, cov, TargetKind.FACE, "face", fs, POSExtractor(), ch
    )
    assert abs(float(snap.perfusion_map[0, 0]) - snap.channels[0].perfusion_index) < 1e-3

    # Verify ToolboxState immutability (frozen dataclass + read-only arrays)
    tb = ToolboxState(enabled=True, bvp_wave=np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(FrozenInstanceError):
        tb.bpm = 99.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        tb.bvp_wave[0] = 99.0


def test_realtime_streamer_respects_resp_and_lowfreq_warmup_windows() -> None:
    """Realtime streamer must withhold respiratory (<12s) and low-freq (<20s) curves during warm-up."""
    from camilla.domain import ExtractorKind
    from camilla.session import CausalWaveformStreamer

    streamer = CausalWaveformStreamer(fs=30.0)
    ch = [MonitoringChannel("CH-1", "", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(0, 0)}))]

    def push_range(start_i: int, end_i: int) -> None:
        for i in range(start_i, end_i):
            ts = i / 30.0
            g = 140.0 - 1.5 * np.sin(2 * np.pi * 1.2 * ts) - 0.8 * np.sin(2 * np.pi * 0.25 * ts)
            streamer.push(_sample(ts, TargetKind.FACE, g), ExtractorKind.POS)

    push_range(0, 120)  # 4 s
    b4 = streamer.get_scrolling_traces(ch, 0, now_ts=120 / 30.0)
    assert b4 is not None and b4.resp_ready is False and b4.mayer_ready is False
    assert b4.focus_bands is not None and len(b4.focus_bands[2]) == 0 and len(b4.focus_bands[3]) == 0

    push_range(120, 400)  # 13.3 s
    b13 = streamer.get_scrolling_traces(ch, 0, now_ts=400 / 30.0)
    assert b13 is not None and b13.resp_ready is True and b13.mayer_ready is False
    assert b13.focus_bands is not None and len(b13.focus_bands[2]) > 0 and len(b13.focus_bands[3]) == 0

    push_range(400, 640)  # 21.3 s
    b21 = streamer.get_scrolling_traces(ch, 0, now_ts=640 / 30.0)
    assert b21 is not None and b21.resp_ready is True and b21.mayer_ready is True
    assert b21.focus_bands is not None and len(b21.focus_bands[3]) > 0


def test_dim_evening_weak_pulse_locks_while_pure_noise_is_rejected() -> None:
    """Coherent whole-face pooling + narrowband LOO-PLV must lock weak dim-light pulses
    while strictly rejecting pure uncorrelated sensor noise."""
    rng = np.random.default_rng(11)
    fs = 30.0
    t = np.arange(360) / fs  # 12 s
    f0 = 72.0 / 60.0
    cov = np.ones((8, 8), dtype=np.float32)

    # 1. Tough dim-evening pulse (0.25 gray level G pulse buried in 0.45 gray level cell noise)
    bvp = np.sin(2.0 * np.pi * f0 * t) + 0.25 * np.sin(4.0 * np.pi * f0 * t + 0.5)
    rgb_dim = np.zeros((len(t), 8, 8, 3), dtype=np.float32)
    rgb_dim[..., 0] = 155.0 - 0.05 * bvp[:, None, None] + rng.normal(0, 0.40, (len(t), 8, 8))
    rgb_dim[..., 1] = 115.0 - 0.25 * bvp[:, None, None] + rng.normal(0, 0.40, (len(t), 8, 8))
    rgb_dim[..., 2] = 60.0 - 0.10 * bvp[:, None, None] + rng.normal(0, 0.55, (len(t), 8, 8))

    snap_dim = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_dim, cov, TargetKind.FACE, "face", fs, POSExtractor(), []
    )
    assert snap_dim.is_living_skin is True
    assert snap_dim.global_snr_db > 5.0
    assert snap_dim.global_plv > 0.70
    assert abs(snap_dim.global_bpm - 72.0) < 2.0

    # 2. Pure uncorrelated sensor noise (static photo / empty skin-colored surface) must be rejected
    rgb_noise = np.zeros((len(t), 8, 8, 3), dtype=np.float32)
    rgb_noise[..., 0] = 155.0 + rng.normal(0, 0.50, (len(t), 8, 8))
    rgb_noise[..., 1] = 115.0 + rng.normal(0, 0.50, (len(t), 8, 8))
    rgb_noise[..., 2] = 60.0 + rng.normal(0, 0.65, (len(t), 8, 8))

    snap_noise = SpatialPhysiologyAnalyzer(fs).analyze(
        t, rgb_noise, cov, TargetKind.FACE, "face", fs, POSExtractor(), []
    )
    assert snap_noise.is_living_skin is False
    assert snap_noise.global_bpm == 0.0
    assert snap_noise.global_snr_db < -1.0
    assert snap_noise.global_plv < 0.48
