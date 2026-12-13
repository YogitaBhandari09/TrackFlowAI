"""Open, inspect, read, and write video streams cleanly with accurate timestamps."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoError(RuntimeError):
    """The video file or camera could not be opened or written."""


@dataclass(frozen=True)
class VideoMetadata:
    """Validated metadata extracted from a video file."""

    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def inspect_video(path: str | Path) -> tuple[VideoMetadata, np.ndarray]:
    """Validate that a video file is readable and return `(VideoMetadata, first_frame)`."""
    video_path = Path(path)
    if not video_path.is_file():
        raise VideoError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoError(f"Could not open video file: {video_path.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps if fps > 1.0 else 30.0
        frame_count = int(max(0, round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT)))))

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoError(f"Video file contains no readable frames: {video_path.name}")

        height, width = first_frame.shape[:2]
        duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
        metadata = VideoMetadata(
            filename=video_path.name,
            width=int(width),
            height=int(height),
            fps=float(fps),
            frame_count=int(frame_count),
            duration_sec=float(duration_sec),
        )
        return metadata, first_frame
    finally:
        cap.release()


class VideoSource:
    """Context-managed video file or live camera reader."""

    def __init__(self, path: str | Path | None = None, camera_index: int | None = None) -> None:
        if (path is None) == (camera_index is None):
            raise ValueError("Provide a video file or a camera index, not both")
        self.path = None if path is None else Path(path)
        self.camera_index = camera_index
        self.is_camera = camera_index is not None
        self._cap: cv2.VideoCapture | None = None
        self.frame_index = -1
        self._last_msec = -1.0
        self._start_wall: float | None = None

        if self.path is not None:
            if not self.path.is_file():
                raise VideoError(f"Video file not found: {self.path}")
            capture = cv2.VideoCapture(str(self.path))
        else:
            capture = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(int(camera_index))
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            target = self.path if self.path is not None else f"camera {camera_index}"
            raise VideoError(f"Could not open {target}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 1.0 else 30.0
        self.frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(max(0, round(float(capture.get(cv2.CAP_PROP_FRAME_COUNT)))))
        self._cap = capture

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._cap is None:
            raise VideoError("Video source is closed")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        self.frame_index += 1

        if self.is_camera:
            now = time.perf_counter()
            if self._start_wall is None:
                self._start_wall = now
            timestamp = now - self._start_wall
        else:
            msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            if msec > self._last_msec + 0.1:
                self._last_msec = msec
                timestamp = msec / 1000.0
            else:
                timestamp = self.frame_index / self.fps
        return True, frame, timestamp

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class VideoWriter:
    """Context-managed MP4 video writer with optional browser-friendly H.264 output."""

    def __init__(
        self,
        path: str | Path,
        fps: float,
        size: tuple[int, int],
        browser_friendly: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        w, h = int(size[0]), int(size[1])
        if browser_friendly:
            w = max(2, w & ~1)
            h = max(2, h & ~1)
        self.size = (w, h)
        self.codec_used = "mp4v"
        self._writer: cv2.VideoWriter | None = None

        if browser_friendly:
            msmf = cv2.VideoWriter(
                str(self.path),
                cv2.CAP_MSMF,
                cv2.VideoWriter_fourcc(*"H264"),
                float(fps),
                self.size,
            )
            if msmf.isOpened():
                self._writer = msmf
                self.codec_used = "H264/MSMF"
            else:
                msmf.release()

        if self._writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.path), fourcc, float(fps), self.size)
            if not writer.isOpened():
                writer.release()
                raise VideoError(f"Could not create video: {self.path}")
            self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise VideoError("Video writer is closed")
        height, width = frame.shape[:2]
        if (width, height) != self.size:
            frame = cv2.resize(frame, self.size)
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
