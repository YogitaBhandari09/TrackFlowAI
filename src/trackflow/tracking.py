"""Multi-object tracking with Kalman prediction and Hungarian assignment.

Each track runs a 4-state constant-velocity Kalman filter:

    state = [x, y, vx, vy]^T

with position in pixels and velocity in pixels/second. Optimal global
association uses the Hungarian (Kuhn-Munkres) algorithm within a Euclidean
gating radius so passing or closely spaced objects do not suffer from greedy
stealing.

Confirmed tracks (`hits >= min_hits`) coast across temporary detection gaps up
to `max_missed` frames while preserving persistent IDs. Speed is measured only
from actual detections in `SpeedSeries`, never from Kalman coasting.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from trackflow.detection import Detection
from trackflow.speed import SpeedSeries


class ConstantVelocityFilter:
    """4-state linear Kalman filter [x, y, vx, vy] for 2D centroid tracking."""

    def __init__(self, x: float, y: float) -> None:
        self.state = np.array([x, y, 0.0, 0.0], dtype=float)
        # Velocity starts unknown; wide variance lets the first real motion step
        # initialize velocity rather than pulling toward zero.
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
        innovation_cov = (
            self._measurement @ self.covariance @ self._measurement.T + self._measurement_noise
        )
        try:
            gain = self.covariance @ self._measurement.T @ np.linalg.inv(innovation_cov)
        except np.linalg.LinAlgError:
            return
        self.state = self.state + gain @ innovation
        identity = np.eye(4)
        updated = (identity - gain @ self._measurement) @ self.covariance
        self.covariance = 0.5 * (updated + updated.T)

    def dampen_velocity(self, factor: float = 0.90) -> None:
        """Gently decay velocity during extended coasting."""
        self.state[2] *= factor
        self.state[3] *= factor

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
    """State of a single tracked conveyor object."""

    def __init__(
        self,
        object_id: int,
        detection: Detection,
        timestamp: float,
        alpha: float,
        min_hits: int = 2,
        speed_axis: str = "horizontal",
    ) -> None:
        self.object_id = int(object_id)
        self.filter = ConstantVelocityFilter(detection.centroid_x, detection.centroid_y)
        self.centroid_x = float(detection.centroid_x)
        self.centroid_y = float(detection.centroid_y)
        self.pred_x = self.centroid_x
        self.pred_y = self.centroid_y
        self.bbox = detection.bbox
        self.hits = 1
        self.min_hits = int(min_hits)
        self.missed = 0
        self.measured = True
        self.fully_visible = True
        self.counted = False
        self.speed = SpeedSeries(alpha, axis=speed_axis)
        self.trail: deque[tuple[int, int]] = deque(maxlen=24)
        self._last_t = timestamp

    @property
    def confirmed(self) -> bool:
        return self.hits >= self.min_hits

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
            self.speed.update(timestamp, self.centroid_x, self.centroid_y)
            self.trail.append((int(round(self.centroid_x)), int(round(self.centroid_y))))
        self._last_t = timestamp


class Tracker:
    """Multi-object tracker using Kalman prediction + Hungarian association."""

    def __init__(
        self,
        gate_px: float,
        max_missed: int,
        alpha: float = 0.35,
        min_hits: int = 2,
        speed_axis: str = "horizontal",
    ) -> None:
        if gate_px <= 0:
            raise ValueError("gate must be positive")
        if max_missed < 0:
            raise ValueError("max_missed cannot be negative")
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        self.gate_px = float(gate_px)
        self.max_missed = int(max_missed)
        self.alpha = float(alpha)
        self.min_hits = int(min_hits)
        self.speed_axis = speed_axis
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_timestamp: float | None = None

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame_size: tuple[int, int],
        roi_bounds: tuple[int, int, int, int] | None = None,
    ) -> list[Track]:
        """Predict existing tracks, associate detections, and maintain track lifecycles."""
        dt = 0.0 if self._last_timestamp is None else max(0.0, timestamp - self._last_timestamp)
        self._last_timestamp = timestamp
        for track in self.tracks:
            track.predict(dt)

        n_tracks = len(self.tracks)
        n_dets = len(detections)
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        width, height = frame_size

        if n_tracks > 0 and n_dets > 0:
            invalid_cost = self.gate_px * 100.0 + 1e6
            cost = np.full((n_tracks, n_dets), invalid_cost, dtype=float)
            distances = np.empty((n_tracks, n_dets), dtype=float)

            for ti, track in enumerate(self.tracks):
                _, _, tw, th = track.bbox
                vx = float(track.filter.state[2])
                vy = float(track.filter.state[3])
                vmag = float(np.hypot(vx, vy))
                for di, det in enumerate(detections):
                    dist = float(np.hypot(det.centroid_x - track.pred_x, det.centroid_y - track.pred_y))
                    # Prevent coasting tracks from snapping backward onto upstream objects.
                    if track.missed > 0 and track.confirmed and vmag > 35.0:
                        back_proj = (
                            (det.centroid_x - track.centroid_x) * (vx / vmag)
                            + (det.centroid_y - track.centroid_y) * (vy / vmag)
                        )
                        if back_proj < -0.35 * self.gate_px:
                            distances[ti, di] = invalid_cost
                            continue
                    distances[ti, di] = dist
                    if dist <= self.gate_px:
                        _, _, dw, dh = det.bbox
                        size_penalty = 0.10 * (abs(dw - tw) + abs(dh - th))
                        cost[ti, di] = dist + size_penalty

            row_ind, col_ind = _hungarian(cost)
            for ti, di in zip(row_ind, col_ind):
                if distances[ti, di] <= self.gate_px:
                    used_tracks.add(ti)
                    used_dets.add(di)
                    det = detections[di]
                    self.tracks[ti].correct(
                        det,
                        timestamp,
                        _fully_visible(det.bbox, width, height),
                    )

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = Track(
                self._next_id,
                det,
                timestamp,
                self.alpha,
                min_hits=self.min_hits,
                speed_axis=self.speed_axis,
            )
            track.fully_visible = _fully_visible(det.bbox, width, height)
            if track.fully_visible:
                track.speed.update(timestamp, track.centroid_x, track.centroid_y)
                track.trail.append((int(round(track.centroid_x)), int(round(track.centroid_y))))
            self._next_id += 1
            self.tracks.append(track)

        alive: list[Track] = []
        for track in self.tracks:
            if not track.measured:
                track.missed += 1
                if not track.confirmed:
                    # Drop unconfirmed 1-frame noise immediately instead of coasting.
                    continue
                if roi_bounds is not None:
                    rx1, ry1, rx2, ry2 = roi_bounds
                    if not (rx1 <= track.pred_x <= rx2 and ry1 <= track.pred_y <= ry2):
                        continue
                    bx, by, bw, bh = track.bbox
                    at_exit_border = (
                        bx <= rx1 + 4 or by <= ry1 + 4 or (bx + bw) >= rx2 - 4 or (by + bh) >= ry2 - 4
                    )
                    if at_exit_border and track.missed >= 2:
                        continue
                track.filter.dampen_velocity(0.92)
                bx, by, bw, bh = track.bbox
                dx = track.pred_x - track.centroid_x
                dy = track.pred_y - track.centroid_y
                track.centroid_x = track.pred_x
                track.centroid_y = track.pred_y
                track.bbox = (int(round(bx + dx)), int(round(by + dy)), bw, bh)
            if track.missed <= self.max_missed:
                alive.append(track)
        self.tracks = alive
        return list(self.tracks)


def _hungarian(cost_matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact Jonker-Volgenant / Hungarian O(N^3) linear sum assignment without SciPy."""
    n_rows, n_cols = cost_matrix.shape
    transposed = False
    mat = cost_matrix
    if n_rows > n_cols:
        mat = cost_matrix.T
        n_rows, n_cols = mat.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=float)
    v = np.zeros(n_cols + 1, dtype=float)
    p = np.zeros(n_cols + 1, dtype=int)
    way = np.zeros(n_cols + 1, dtype=int)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=float)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_vals = mat[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_vals[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind: list[int] = []
    col_ind: list[int] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            if transposed:
                row_ind.append(j - 1)
                col_ind.append(p[j] - 1)
            else:
                row_ind.append(p[j] - 1)
                col_ind.append(j - 1)
    return row_ind, col_ind


def _fully_visible(bbox: tuple[int, int, int, int], width: int, height: int, pad: int = 2) -> bool:
    x, y, w, h = bbox
    return x > pad and y > pad and (x + w) < (width - pad) and (y + h) < (height - pad)
