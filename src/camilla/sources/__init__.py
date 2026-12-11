"""Sources package exports."""

from camilla.sources.sources import (
    CameraDeviceInfo,
    FrameSource,
    PhysiologicalPhantomSource,
    VideoFileFrameSource,
    WebcamFrameSource,
    discover_cameras,
)

__all__ = [
    "CameraDeviceInfo",
    "FrameSource",
    "PhysiologicalPhantomSource",
    "VideoFileFrameSource",
    "WebcamFrameSource",
    "discover_cameras",
]
