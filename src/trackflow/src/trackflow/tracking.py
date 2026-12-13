"""Keep an identity on each object while it crosses the frame.

Matching uses a constant-velocity Kalman filter. The state is

    [x, y, vx, vy]

with position in pixels and velocity in pixels per second. The prediction is

    x <- x + vx * dt
    P <- F P F^T + Q

and the correction pulls the state toward the measured centroid. The fixed
gate is the maximum distance, in pixels, between a detection and a prediction.
A track can miss detections for a few frames and keep its ID; the filter
coasts with the last velocity during that gap.

Speed shown to the user is not the Kalman velocity. It is computed from the
measured centroids and timestamps in `SpeedSeries`. The filter only answers
"where should this ID be in the next frame?"
"""

from __future__ import annotations

from collections import deque

import numpy as np

from trackflow.detection import Detection
from trackflow.speed import SpeedSeries


class ConstantVelocityFilter:
    def __init__(self, x: float, y: float) -> None:
        self.state = np.array([x, y, 0.0, 0.0], dtype=float)
        # Velocity starts unknown. A tight prior here would treat a real
        # 4 px jump at 30 fps (120 px/s) as noise and predict badly.
        self.covariance = np.diag([4.0, 4.0, 1.0e6, 1.0e6])
        self._measurement_noise = np.diag([1.0, 1.0])
        self._measurement = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        transition = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        process = _process_noise(dt, acceleration_variance=400.0)
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process

    def correct(self, x: float, y: float) -> None:
        measurement = np.array([x, y], dtype=float)
        innovation = measurement - self._measurement @ self.state
        innovation_cov = self._measurement @ self.covariance @ self._measurement.T + self._measurement_noise
        try:
            gain = self.covariance @ self._measurement.T @ np.linalg.inv(innovation_cov)
        except np.linalg.LinAlgError:
            return
        self.state = self.state + gain @ innovation
        identity = np.eye(4)
        updated = (identity - gain @ self._measurement) @ self.covariance
        self.covariance = 0.5 * (updated + updated.T)

    @property
    def x(self) -> float:
        return float(self.state[0])

    @property
    def y(self) -> float:
        return float(self.state[1])


def _process_noise(dt: float, acceleration_variance: float) -> np.ndarray:
    """Discrete white-noise acceleration model, applied independently to x and y."""
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    q = acceleration_variance
    block_x = q * np.array(
        [
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    block_y = q * np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ]
    )
    return block_x + block_y


class Track:
    def __init__(self, object_id: int, detection: Detection, timestamp: float, alpha: float) -> None:
        self.object_id = int(object_id)
        self.filter = ConstantVelocityFilter(detection.centroid_x, detection.centroid_y)
        self.centroid_x = float(detection.centroid_x)
        self.centroid_y = float(detection.centroid_y)
        self.pred_x = self.centroid_x
        self.pred_y = self.centroid_y
        self.bbox = detection.bbox
        self.hits = 1
        self.missed = 0
        self.measured = True
        self.fully_visible = True
        self.counted = False
        self.speed = SpeedSeries(alpha)
        self.trail: deque[tuple[int, int]] = deque(maxlen=24)
        self._last_t = timestamp

    def predict(self, dt: float) -> None:
        self.filter.predict(dt)
        self.pred_x = self.filter.x
        self.pred_y = self.filter.y
        self.measured = False

    def correct(self, detection: Detection, timestamp: float, fully_visible: bool) -> None:
        self.filter.correct(detection.centroid_x, detection.centroid_y)
        self.centroid_x = float(detection.centroid_x)
        self.centroid_y = float(detection.centroid_y)
        self.pred_x = self.filter.x
        self.pred_y = self.filter.y
        self.bbox = detection.bbox
        self.fully_visible = fully_visible
        self.measured = True
        self.hits += 1
        self.missed = 0
        if fully_visible:
            self.speed.update(timestamp, self.centroid_x)
            self.trail.append((int(round(self.centroid_x)), int(round(self.centroid_y))))
        self._last_t = timestamp


class Tracker:
    def __init__(self, gate_px: float, max_missed: int, alpha: float = 0.35) -> None:
        if gate_px <= 0:
            raise ValueError("gate must be positive")
        self.gate_px = float(gate_px)
        self.max_missed = int(max_missed)
        self.alpha = alpha
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_timestamp: float | None = None

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame_size: tuple[int, int],
    ) -> list[Track]:
        dt = 0.0 if self._last_timestamp is None else max(0.0, timestamp - self._last_timestamp)
        self._last_timestamp = timestamp
        for track in self.tracks:
            track.predict(dt)

        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self.tracks):
            for det_index, detection in enumerate(detections):
                distance = float(
                    np.hypot(detection.centroid_x - track.pred_x, detection.centroid_y - track.pred_y)
                )
                if distance <= self.gate_px:
                    pairs.append((distance, track_index, det_index))
        pairs.sort()

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        width, height = frame_size
        for _distance, track_index, det_index in pairs:
            if track_index in used_tracks or det_index in used_dets:
                continue
            used_tracks.add(track_index)
            used_dets.add(det_index)
            detection = detections[det_index]
            self.tracks[track_index].correct(
                detection,
                timestamp,
                _fully_visible(detection.bbox, width, height),
            )

        for det_index, detection in enumerate(detections):
            if det_index in used_dets:
                continue
            track = Track(self._next_id, detection, timestamp, self.alpha)
            track.fully_visible = _fully_visible(detection.bbox, width, height)
            if track.fully_visible:
                track.speed.update(timestamp, track.centroid_x)
                track.trail.append((int(round(track.centroid_x)), int(round(track.centroid_y))))
            self._next_id += 1
            self.tracks.append(track)

        alive: list[Track] = []
        for track in self.tracks:
            if not track.measured:
                track.missed += 1
                track.centroid_x = track.pred_x
                track.centroid_y = track.pred_y
            if track.missed <= self.max_missed:
                alive.append(track)
        self.tracks = alive
        return list(self.tracks)


def _fully_visible(bbox: tuple[int, int, int, int], width: int, height: int, pad: int = 2) -> bool:
    x, y, w, h = bbox
    return x > pad and y > pad and (x + w) < (width - pad) and (y + h) < (height - pad)
