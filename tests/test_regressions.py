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
