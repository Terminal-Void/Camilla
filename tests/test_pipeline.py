"""End-to-end unit & integration tests for Camilla's OOP pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from camilla.analytics.processor import SpatialPhysiologyAnalyzer, _fundamental_from_psd
from camilla.assets_manager import ModelAssetManager
from camilla.domain import (
    CHANNEL_PALETTE_RGBA,
    ExtractorKind,
    GridCell,
    GridFrameSample,
    MonitoringChannel,
    SourceMode,
    TargetKind,
)
from camilla.rppg import CHROMExtractor, POSExtractor, ToolboxNeuralEngine
from camilla.session import (
    CSVSessionExporter,
    CausalWaveformStreamer,
    TemporalGridBuffer,
    WorkbenchController,
)
from camilla.sources import PhysiologicalPhantomSource, discover_cameras
from camilla.vision import (
    AutoSubjectRecognizer,
    FaceTargetDetector,
    HandSkinTargetDetector,
    OpticalSkinSegmenter,
    SpatialGridSampler,
)


def test_target_recognition_distinguishes_skin_from_empty_background() -> None:
    assets = ModelAssetManager()
    seg = OpticalSkinSegmenter()
    recognizer = AutoSubjectRecognizer(
        FaceTargetDetector(assets, seg),
        HandSkinTargetDetector(assets, seg),
    )

    # 1. Empty dark room frame -> must report TargetKind.NONE
    empty_bgr = np.full((480, 640, 3), 30, dtype=np.uint8)
    det_empty = recognizer.detect(empty_bgr, grid_shape=(8, 8))
    assert det_empty.kind == TargetKind.NONE

    # 2. Biophysical skin phantom -> must detect valid skin ROI
    phantom = PhysiologicalPhantomSource(realtime_pacing=False)
    phantom.open()
    _, frame_bgr = phantom.read()  # type: ignore[misc]
    det_skin = recognizer.detect(frame_bgr, grid_shape=(8, 8))
    assert det_skin.kind in (TargetKind.FACE, TargetKind.HAND_SKIN)
    assert np.count_nonzero(det_skin.skin_mask_roi) > 1000
    assert det_skin.crop_72_rgb is not None and det_skin.crop_72_rgb.shape == (72, 72, 3)

    recognizer.close()
    phantom.close()


def test_pos_chrom_hr_phase_lag_and_liveness_accuracy() -> None:
    target_bpm = 75.0
    target_rpm = 15.0
    phantom = PhysiologicalPhantomSource(
        fps=30.0,
        heart_rate_bpm=target_bpm,
        respiration_rpm=target_rpm,
        realtime_pacing=False,
    )
    phantom.open()

    assets = ModelAssetManager()
    seg = OpticalSkinSegmenter()
    recognizer = AutoSubjectRecognizer(
        FaceTargetDetector(assets, seg),
        HandSkinTargetDetector(assets, seg),
    )
    sampler = SpatialGridSampler(rows=8, cols=8)
    buf = TemporalGridBuffer(max_seconds=16.0, target_fs=30.0)
    analyzer = SpatialPhysiologyAnalyzer(fs=30.0)

    # Feed 14 seconds (420 frames @ 30 Hz): enough for HR (>=8 s) and respiration (>=12 s)
    for _ in range(420):
        ts, frame = phantom.read()  # type: ignore[misc]
        det = recognizer.detect(frame, grid_shape=(8, 8))
        buf.push(sampler.sample(ts, frame, det))

    win = buf.get_resampled(include_crops=True)
    assert win is not None

    # Compare upper forehead cell (R2C5 -> index (1, 4)) vs lower peripheral cell (R7C5 -> index (6, 4))
    channels = [
        MonitoringChannel("CH-1", "上部核心", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(1, 4)})),
        MonitoringChannel("CH-2", "下部外周", CHANNEL_PALETTE_RGBA[1], frozenset({GridCell(6, 4)})),
    ]

    for extractor in (POSExtractor(), CHROMExtractor()):
        snap = analyzer.analyze(
            timestamps=win.timestamps,
            rgb_grid_seq=win.rgb_grid,
            skin_coverage_latest=win.skin_coverage,
            target_kind=win.target_kind,
            target_label=win.target_label,
            fps=win.effective_fps,
            extractor=extractor,
            selected_channels=channels,
        )
        assert snap.is_living_skin is True
        assert abs(snap.global_bpm - target_bpm) <= 2.5
        assert abs(snap.respiration_rpm - target_rpm) <= 3.0
        assert snap.global_plv > 0.75
        assert len(snap.channels) == 2
        # Lower zone has simulated phase delay relative to upper forehead zone
        assert snap.channels[1].phase_lag_ms > snap.channels[0].phase_lag_ms + 5.0

    recognizer.close()
    phantom.close()


def test_rppg_toolbox_tscan_strict_inference() -> None:
    eng = ToolboxNeuralEngine(ModelAssetManager())
    eng.set_enabled(True, async_load=False)
    assert eng.state.is_ready is True

    ts = np.arange(90, dtype=np.float32) / 30.0
    crops = np.random.default_rng(7).integers(90, 175, size=(90, 72, 72, 3), dtype=np.uint8)
    state = eng.infer(ts, crops, grid_shape=(8, 8), fs=30.0)

    assert len(state.bvp_wave) == 90
    assert state.attention_grid is not None
    assert state.attention_grid.shape == (8, 8)
    assert 0.0 <= float(np.min(state.attention_grid)) <= float(np.max(state.attention_grid)) <= 1.0001


def test_controller_selection_and_csv_export(tmp_path: Path) -> None:
    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    ctrl._latest_bbox = (100, 60, 400, 360)
    ctrl.clear_channels()

    # Single-cell click inside ROI
    ctrl.handle_canvas_click(150.0, 100.0)
    assert len(ctrl._channels) == 1
    first_cells = ctrl._channels[0].cells
    assert len(first_cells) == 1

    # Merge-mode click adds a second grid cell into CH-1
    ctrl.set_merge_selection_mode(True)
    ctrl.handle_canvas_click(260.0, 180.0)
    assert len(ctrl._channels) == 1
    assert len(ctrl._channels[0].cells) == 2

    # Verify CSV exporter writes non-empty files
    phantom = PhysiologicalPhantomSource(realtime_pacing=False)
    phantom.open()
    sampler = SpatialGridSampler(rows=8, cols=8)
    seg = OpticalSkinSegmenter()
    det_engine = HandSkinTargetDetector(ModelAssetManager(), seg)
    buf = TemporalGridBuffer()
    for _ in range(270):  # 9 s: above the 8 s minimum analysis window
        ts, frame = phantom.read()  # type: ignore[misc]
        det = det_engine.detect(frame, (8, 8))
        buf.push(sampler.sample(ts, frame, det))
    win = buf.get_resampled()
    assert win is not None

    snap = SpatialPhysiologyAnalyzer().analyze(
        timestamps=win.timestamps,
        rgb_grid_seq=win.rgb_grid,
        skin_coverage_latest=win.skin_coverage,
        target_kind=win.target_kind,
        target_label=win.target_label,
        fps=win.effective_fps,
        extractor=POSExtractor(),
        selected_channels=ctrl._channels,
    )
    exporter = CSVSessionExporter(output_dir=tmp_path)
    wave_csv, grid_csv = exporter.export(snap)
    assert wave_csv.is_file() and wave_csv.stat().st_size > 200
    assert grid_csv.is_file() and grid_csv.stat().st_size > 200
    det_engine.close()
    phantom.close()


def test_harmonic_comb_prevents_58_vs_116_bpm_doubling() -> None:
    """Ensure a 58 BPM signal with a dominant 116 BPM dicrotic 2nd harmonic resolves to ~58 BPM."""
    fs = 30.0
    t = np.arange(0, 10.0, 1.0 / fs)
    f0 = 58.0 / 60.0  # 0.9667 Hz (58 BPM), 2nd harmonic = 116 BPM
    # Make 2nd harmonic amplitude 1.35x larger than fundamental!
    sig = 0.75 * np.sin(2 * np.pi * f0 * t) + 1.02 * np.sin(2 * np.pi * (2.0 * f0) * t + 0.4)
    win = np.hanning(len(sig))
    nfft = 2048
    psd = np.abs(np.fft.rfft(sig * win, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    est_f0, _ = _fundamental_from_psd(freqs, psd)
    est_bpm = est_f0 * 60.0
    assert abs(est_bpm - 58.0) < 1.5


def test_causal_streamer_rigid_translation_and_camera_discovery() -> None:
    """Verify emitted waveform points never mutate retroactively as new frames arrive."""
    cams = discover_cameras()
    assert len(cams) >= 1

    streamer = CausalWaveformStreamer(fs=30.0)
    ch = [MonitoringChannel("CH-1", "测试", CHANNEL_PALETTE_RGBA[0], frozenset({GridCell(0, 0)}))]

    for i in range(60):
        ts = i / 30.0
        g_val = 150.0 - 2.0 * np.sin(2.0 * np.pi * 1.2 * ts)
        rgb = np.full((4, 4, 3), [180.0, g_val, 130.0], dtype=np.float32)
        cov = np.ones((4, 4), dtype=np.float32)
        streamer.push(
            GridFrameSample(ts, rgb, cov, 0.0, TargetKind.FACE, "face"),
            ExtractorKind.POS,
        )

    snap_before = streamer.get_scrolling_traces(ch, 0, now_ts=60 / 30.0)
    assert snap_before is not None
    y_history_before = snap_before.channel_traces["CH-1"][1].copy()

    # Push 20 more future frames; historical Y values must remain bit-for-bit identical!
    for i in range(60, 80):
        ts = i / 30.0
        g_val = 150.0 - 2.0 * np.sin(2.0 * np.pi * 1.2 * ts)
        rgb = np.full((4, 4, 3), [180.0, g_val, 130.0], dtype=np.float32)
        cov = np.ones((4, 4), dtype=np.float32)
        streamer.push(
            GridFrameSample(ts, rgb, cov, 0.0, TargetKind.FACE, "face"),
            ExtractorKind.POS,
        )

    snap_after = streamer.get_scrolling_traces(ch, 0, now_ts=80 / 30.0)
    assert snap_after is not None
    y_history_after = snap_after.channel_traces["CH-1"][1][: len(y_history_before)]
    assert np.allclose(y_history_before, y_history_after, atol=1e-7)

