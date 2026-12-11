"""Vision recognition and spatial grid sampling package."""

from camilla.vision.detectors import (
    AutoSubjectRecognizer,
    CustomROIDetector,
    FaceTargetDetector,
    HandSkinTargetDetector,
    TargetDetector,
)
from camilla.vision.grid_sampler import SpatialGridSampler
from camilla.vision.skin_segmenter import OpticalSkinSegmenter
from camilla.vision.stabilizer import BBoxStabilizer

__all__ = [
    "AutoSubjectRecognizer",
    "BBoxStabilizer",
    "CustomROIDetector",
    "FaceTargetDetector",
    "HandSkinTargetDetector",
    "OpticalSkinSegmenter",
    "SpatialGridSampler",
    "TargetDetector",
]
