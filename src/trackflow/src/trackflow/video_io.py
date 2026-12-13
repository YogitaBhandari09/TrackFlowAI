"""Open, read, and write video without leaking the capture if something fails."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoError(RuntimeError):
    """The video file or camera could not be used."""


class VideoSource:
    def __init__(self, path: str | Path | None = None, camera_index: int | None = None) -> None:
        if (path is None) == (camera_index is None):
            raise ValueError("Provide a video file or a camera index, not both")
        self.path = None if path is None else Path(path)
        self.camera_index = camera_index
        self._cap: cv2.VideoCapture | None = None
        self.frame_index = -1
        self._last_msec = -1.0

        if self.path is not None:
            if not self.path.is_file():
                raise VideoError(f"Video file not found: {self.path}")
            capture = cv2.VideoCapture(str(self.path))
        else:
            capture = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            target = self.path if self.path is not None else f"camera {camera_index}"
            raise VideoError(f"Could not open {target}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 1.0 else 30.0
        self._cap = capture

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._cap is None:
            raise VideoError("Video source is closed")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        self.frame_index += 1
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
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.path), fourcc, float(fps), size)
        if not self._writer.isOpened():
            raise VideoError(f"Could not create video: {self.path}")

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
