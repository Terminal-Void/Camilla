"""Core domain models, enums, and value objects for Camilla.

Kept intentionally focused and minimal: pure data structures forming the
contract across acquisition, target recognition, rPPG extraction, spatial
analytics, and the DearPyGui monitor UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class PhysiologicalBands:
    """Single source of truth for frequency bands, windows, and heuristic gates.

    Note: Quality gates below are engineering heuristics (not clinically
    calibrated bounds); `max_motion_level` measures stabilized ROI box shift
    and does not capture localized facial expressions or ambient light flicker.
    """

    # Cardiac harmonic-preserving passband (0.70-5.20 Hz) keeps 2nd harmonic intact
    # across the entire HR search range [0.75, 2.50] Hz (45-150 BPM).
    # Standard rPPG in-band SNR & clean waveform display use [0.70, 3.20] Hz so
    # 3.2-5.5 Hz camera shot noise does not swamp SNR or visual traces.
    cardiac_filter_hz: tuple[float, float] = (0.70, 5.20)
    cardiac_display_hz: tuple[float, float] = (0.70, 3.20)
    hr_search_hz: tuple[float, float] = (0.75, 2.50)
    respiratory_hz: tuple[float, float] = (0.15, 0.45)
    mayer_hz: tuple[float, float] = (0.05, 0.15)
    noise_band_hz: tuple[float, float] = (0.65, 3.20)

    # Window durations:
    # - Cardiac HR/SNR/PLV slice trailing 10 s (sharp HR resolution without 25 s HRV smearing)
    # - Full 25 s buffer serves respiratory and exploratory low-frequency trends
    cardiac_window_sec: float = 10.0
    min_hr_sec: float = 8.0
    min_resp_sec: float = 20.0
    min_mayer_sec: float = 20.0
    buffer_max_sec: float = 25.0

    # Heuristic signal-quality thresholds
    min_effective_fps: float = 12.0
    max_frame_gap_sec: float = 0.25
    min_resp_band_std: float = 1.0
    max_motion_level: float = 0.045
    min_ac_dc_permille: float = 0.25
    max_ac_dc_permille: float = 80.0


BANDS = PhysiologicalBands()


class SourceMode(str, Enum):
    """Input video stream mode."""

    WEBCAM = "webcam"
    PHANTOM = "phantom"


class DetectorMode(str, Enum):
    """Subject recognition strategy."""

    AUTO = "auto"
    FACE = "face"
    HAND_SKIN = "hand_skin"
    CUSTOM_ROI = "custom_roi"


class TargetKind(str, Enum):
    """Recognized subject category."""

    NONE = "none"
    FACE = "face"
    HAND_SKIN = "hand_skin"
    CUSTOM_ROI = "custom_roi"


class TissueState(IntEnum):
    """Per-cell skin coverage and coherent cardiac-band signal classification."""

    NON_SKIN = 0       # Background, hair, clothing, glare
    LOW_SIGNAL = 1     # Skin color present, weak or noisy pulsatility
    COHERENT_SIGNAL = 2  # Coherent signal in the cardiac frequency band


class ExtractorKind(str, Enum):
    """Physical per-cell rPPG extraction algorithm."""

    POS = "pos"
    CHROM = "chrom"


class HeatmapLayer(str, Enum):
    """Three core spatial microcirculation overlay layers."""

    PERFUSION = "perfusion"   # Green-channel AC/DC relative modulation (‰)
    PHASE_LAG = "phase_lag"   # Relative optical phase offset (ms)
    QUALITY = "quality"       # Signal SNR / TS-CAN relative attention weight


CHANNEL_PALETTE_RGBA: tuple[tuple[int, int, int, int], ...] = (
    (0, 230, 180, 255),    # CH-1: Medical Mint
    (255, 98, 112, 255),   # CH-2: Coral Red
    (82, 184, 255, 255),   # CH-3: Monitor Blue
    (255, 198, 68, 255),   # CH-4: Amber
)


@dataclass(frozen=True, order=True)
class GridCell:
    """Immutable 2D grid coordinate."""

    row: int
    col: int

    @property
    def code(self) -> str:
        return f"R{self.row + 1}C{self.col + 1}"


@dataclass(frozen=True)
class MonitoringChannel:
    """User-selected monitoring partition (single cell or multi-cell region)."""

    channel_id: str
    name: str
    color_rgba: tuple[int, int, int, int]
    cells: frozenset[GridCell]

    @property
    def label(self) -> str:
        if len(self.cells) == 1:
            cell = next(iter(self.cells))
            suffix = f" {self.name}" if self.name else ""
            return f"{self.channel_id} ({cell.code}{suffix})"
        suffix = f" {self.name}" if self.name else ""
        return f"{self.channel_id} ({len(self.cells)}格分区{suffix})"


@dataclass
class TargetDetection:
    """Output of the vision target & optical skin recognition pipeline."""

    kind: TargetKind
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    skin_mask_roi: np.ndarray
    subpixel_center: Optional[tuple[float, float]] = None
    landmarks_px: Optional[np.ndarray] = None
    zone_tags: dict[tuple[int, int], str] = field(default_factory=dict)
    crop_72_rgb: Optional[np.ndarray] = None


@dataclass
class GridFrameSample:
    """Spatially downsampled per-frame RGB & skin coverage tensor."""

    timestamp: float
    grid_rgb: np.ndarray       # (rows, cols, 3) float32
    skin_coverage: np.ndarray  # (rows, cols) float32 in [0, 1]
    motion_level: float
    target_kind: TargetKind
    target_label: str
    zone_tags: dict[tuple[int, int], str] = field(default_factory=dict)
    crop_72_rgb: Optional[np.ndarray] = None


@dataclass
class BandSignals:
    """Three-band physiological rhythm decomposition."""

    timestamps: np.ndarray
    cardiac: np.ndarray      # 0.70 - 3.20 Hz (Displayed cardiac waveform)
    respiratory: np.ndarray  # 0.15 - 0.45 Hz (Respiratory modulation, valid >= 20s)
    mayer: np.ndarray        # 0.05 - 0.15 Hz (Exploratory low-freq trend, valid >= 20s)
    resp_valid: bool = False
    mayer_valid: bool = False


@dataclass
class ChannelTelemetry:
    """Real-time signal & perfusion metrics for one selected partition."""

    channel: MonitoringChannel
    timestamps: np.ndarray
    bvp_wave: np.ndarray
    bands: BandSignals
    psd_freqs_hz: np.ndarray
    psd_power: np.ndarray
    bpm: float
    perfusion_index: float   # AC/DC ‰
    snr_db: float
    phase_lag_ms: float      # Relative to global reference pulse
    plv: float               # Phase Locking Value [0, 1]


def _readonly_array(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    copy = np.array(arr, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class ToolboxState:
    """Immutable snapshot of optional rPPG-Toolbox TS-CAN deep neural reference."""

    enabled: bool = False
    is_ready: bool = False
    device_name: str = "CPU"
    status_text: str = "未启用"
    timestamps: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bvp_wave: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bpm: float = 0.0
    attention_grid: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamps", _readonly_array(self.timestamps))
        object.__setattr__(self, "bvp_wave", _readonly_array(self.bvp_wave))
        object.__setattr__(self, "attention_grid", _readonly_array(self.attention_grid))


@dataclass
class AnalyticsSnapshot:
    """Complete frame-synchronized telemetry snapshot consumed by UI & exporter."""

    timestamp: float
    grid_rows: int
    grid_cols: int
    buffer_seconds: float
    fps: float
    target_kind: TargetKind
    target_label: str
    signal_status: str
    has_coherent_signal: bool

    # Global vital signs
    global_bpm: float
    respiration_rpm: float
    global_snr_db: float
    global_plv: float

    # 2D Spatial Grid Maps (grid_rows, grid_cols)
    skin_coverage_map: np.ndarray
    perfusion_map: np.ndarray
    phase_ms_map: np.ndarray
    snr_db_map: np.ndarray
    tissue_state_map: np.ndarray

    # Global reference pulse
    global_timestamps: np.ndarray
    global_bvp_wave: np.ndarray

    # User-selected partition channels
    channels: list[ChannelTelemetry] = field(default_factory=list)

    # Optional rPPG-Toolbox TS-CAN deep learning reference
    toolbox: ToolboxState = field(default_factory=ToolboxState)
