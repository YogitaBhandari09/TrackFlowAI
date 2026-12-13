"""TrackFlowAI: classical computer-vision conveyor monitoring system."""

from trackflow.belt import BeltReading, BeltSpeedEstimator
from trackflow.calibration import Scale, format_speed, save_calibration, scale_from_file
from trackflow.config import Config, Geometry
from trackflow.counting import LineCounter
from trackflow.detection import Detection, DetectionResult, detect_objects
from trackflow.speed import SpeedSeries
from trackflow.tracking import Track, Tracker
from trackflow.video_io import VideoError, VideoMetadata, VideoSource, VideoWriter, inspect_video

__version__ = "0.2.0"

__all__ = [
    "BeltReading",
    "BeltSpeedEstimator",
    "Config",
    "Detection",
    "DetectionResult",
    "Geometry",
    "LineCounter",
    "Scale",
    "SpeedSeries",
    "Track",
    "Tracker",
    "VideoError",
    "VideoMetadata",
    "VideoSource",
    "VideoWriter",
    "detect_objects",
    "format_speed",
    "inspect_video",
    "save_calibration",
    "scale_from_file",
]
