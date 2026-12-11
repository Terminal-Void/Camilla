"""Centralized asset & pretrained model repository for Camilla.

Resolves MediaPipe vision task bundles and rPPG-Toolbox pretrained PyTorch
checkpoints from project `assets/models/` or `~/.cache/camilla/models/`,
downloading missing weights atomically on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Optional
import urllib.request


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and upstream URL for a downloadable model artifact."""

    filename: str
    url: str
    min_bytes: int = 10_000


KNOWN_MODELS: dict[str, ModelSpec] = {
    "face_landmarker": ModelSpec(
        filename="face_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        min_bytes=1_000_000,
    ),
    "hand_landmarker": ModelSpec(
        filename="hand_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        min_bytes=1_000_000,
    ),
    "tscan_ubfc": ModelSpec(
        filename="UBFC-rPPG_TSCAN.pth",
        url="https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/main/final_model_release/UBFC-rPPG_TSCAN.pth",
        min_bytes=1_000_000,
    ),
    "tscan_pure": ModelSpec(
        filename="PURE_TSCAN.pth",
        url="https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/main/final_model_release/PURE_TSCAN.pth",
        min_bytes=1_000_000,
    ),
    "physnet_ubfc": ModelSpec(
        filename="UBFC-rPPG_PhysNet_DiffNormalized.pth",
        url="https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/main/final_model_release/UBFC-rPPG_PhysNet_DiffNormalized.pth",
        min_bytes=1_000_000,
    ),
}


class ModelAssetManager:
    """Locates and optionally downloads pretrained vision/rPPG model artifacts."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        if project_root is None:
            project_root = Path(__file__).resolve().parents[2]
        self.project_models_dir = project_root / "assets" / "models"
        self.user_cache_dir = Path.home() / ".cache" / "camilla" / "models"

    def find_local(self, key: str) -> Optional[Path]:
        """Return existing valid path if present locally without network I/O."""
        spec = KNOWN_MODELS[key]
        for directory in (self.project_models_dir, self.user_cache_dir):
            candidate = directory / spec.filename
            if candidate.is_file() and candidate.stat().st_size >= spec.min_bytes:
                return candidate
        return None

    def ensure_available(self, key: str, allow_download: bool = True, timeout: float = 30.0) -> Optional[Path]:
        """Locate artifact locally or download it atomically into cache."""
        existing = self.find_local(key)
        if existing is not None or not allow_download:
            return existing

        spec = KNOWN_MODELS[key]
        target_dir = self.project_models_dir if self.project_models_dir.exists() else self.user_cache_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        destination = target_dir / spec.filename

        try:
            req = urllib.request.Request(
                spec.url,
                headers={"User-Agent": "Camilla-Biomedical-Workbench/0.1"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with tempfile.NamedTemporaryFile(dir=target_dir, delete=False) as tmp:
                    shutil.copyfileobj(resp, tmp)
                    tmp_path = Path(tmp.name)
            if tmp_path.stat().st_size < spec.min_bytes:
                tmp_path.unlink(missing_ok=True)
                return None
            tmp_path.replace(destination)
            return destination
        except Exception:
            return None
