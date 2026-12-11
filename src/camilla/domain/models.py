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
    """Per-cell optical + hemodynamic liveness classification."""

    NON_SKIN = 0       # Background, hair, clothing, glare
    LOW_SIGNAL = 1     # Skin color present, weak or noisy pulsatility
    PERFUSED = 2       # Living perfused skin with coherent cardiac pulse


class ExtractorKind(str, Enum):
    """Physical per-cell rPPG extraction algorithm."""

    POS = "pos"
    CHROM = "chrom"


class HeatmapLayer(str, Enum):
    """Three core spatial microcirculation overlay layers."""

    PERFUSION = "perfusion"   # Local Perfusion Index (AC/DC ‰)
    PHASE_LAG = "phase_lag"   # Relative pulse arrival lag (ms)
    QUALITY = "quality"       # Signal SNR / TS-CAN skin attention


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
    cardiac: np.ndarray      # 0.70 - 3.00 Hz (Heart pulsation)
    respiratory: np.ndarray  # 0.15 - 0.45 Hz (Respiratory modulation)
    mayer: np.ndarray        # 0.05 - 0.15 Hz (Low-freq vasomotor Mayer wave)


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


@dataclass
class ToolboxState:
    """Optional rPPG-Toolbox TS-CAN deep neural reference state."""

    enabled: bool = False
    is_ready: bool = False
    device_name: str = "CPU"
    status_text: str = "未启用"
    timestamps: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bvp_wave: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bpm: float = 0.0
    attention_grid: Optional[np.ndarray] = None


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
    liveness_status: str
    is_living_skin: bool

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
