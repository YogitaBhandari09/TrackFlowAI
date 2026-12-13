"""End-to-end monitoring pipeline combining detection, tracking, counting, and belt speed."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from trackflow.belt import BeltReading, BeltSpeedEstimator
from trackflow.calibration import Scale, scale_from_file
from trackflow.config import Config, Geometry
from trackflow.counting import LineCounter
from trackflow.detection import Detection, compute_roi_foreground_mask, detect_objects, prepare_frame
from trackflow.tracking import Track, Tracker


@dataclass
class FrameReport:
    """Structured telemetry produced for one video frame."""

    frame_index: int
    timestamp: float
    total_count: int
    reverse_events: int
    counted_ids_this_frame: list[int]
    tracks: list[Track]
    detections: list[Detection]
    mask: np.ndarray
    belt: BeltReading
    processing_fps: float
    frame_size: tuple[int, int]
    active_track_count: int = 0
    candidate_crossings: int = 0
    rejected_crossings: int = 0
    pending_crossings: int = 0


@dataclass
class MonitorSummary:
    """Aggregate summary of a completed monitoring run."""

    frames_processed: int
    total_count: int
    reverse_events: int
    avg_processing_fps: float
    unique_tracks_seen: int
    avg_belt_speed_px_s: float | None
    belt_status_counts: dict[str, int] = field(default_factory=dict)
    pixels_per_meter: float | None = None
    total_detections: int = 0
    unique_track_ids_seen: int = 0
    active_tracks: int = 0
    peak_active_tracks: int = 0
    candidate_crossings: int = 0
    rejected_crossings: int = 0
    pending_crossings: int = 0
    tracks_without_crossing: int = 0
    crossing_rejection_reasons: dict[str, int] = field(default_factory=dict)


def resolve_scale(config: Config) -> Scale | None:
    """Resolve optional spatial calibration from Config."""
    if config.pixels_per_meter is not None:
        return Scale(config.pixels_per_meter)
    if config.reference_px is not None and config.reference_cm is not None:
        return Scale.from_reference(config.reference_px, config.reference_cm)
    if config.calibration_file is not None:
        return scale_from_file(config.calibration_file)
    return None


class MonitorPipeline:
    """Stateful conveyor monitoring pipeline."""

    def __init__(self, config: Config | None = None, scale: Scale | None = None) -> None:
        self.config = config or Config()
        self.scale = scale if scale is not None else resolve_scale(self.config)
        self.geometry: Geometry | None = None
        self.tracker: Tracker | None = None
        self.counter: LineCounter | None = None
        self.belt_estimator: BeltSpeedEstimator | None = None

        self._frame_index = 0
        self._total_proc_sec = 0.0
        self._ema_proc_fps = 0.0
        self._seen_track_ids: set[int] = set()
        self._active_track_ids: set[int] = set()
        self._total_detections = 0
        self._peak_active_tracks = 0
        self._belt_speeds: list[float] = []
        self._belt_status_counts: dict[str, int] = {}

    def process_frame(self, frame: np.ndarray, timestamp: float) -> tuple[np.ndarray, FrameReport]:
        """Process one BGR frame at `timestamp` seconds and return `(image, FrameReport)`."""
        t_start = time.perf_counter()
        image = prepare_frame(frame)
        if self.config.max_width is not None and image.shape[1] > self.config.max_width:
            scale_ratio = self.config.max_width / float(image.shape[1])
            new_h = max(32, int(round(image.shape[0] * scale_ratio)))
            image = cv2.resize(image, (self.config.max_width, new_h), interpolation=cv2.INTER_AREA)

        height, width = image.shape[:2]
        if self.geometry is None or (self.geometry.width, self.geometry.height) != (width, height):
            self._init_components(width, height)

        assert self.geometry is not None
        assert self.tracker is not None
        assert self.counter is not None
        assert self.belt_estimator is not None

        det_result = detect_objects(image, self.geometry)
        self._total_detections += len(det_result.detections)
        tracks = self.tracker.update(
            det_result.detections,
            timestamp,
            (width, height),
            roi_bounds=self.geometry.belt,
        )
        current_track_ids = {track.object_id for track in tracks}
        for object_id in self._active_track_ids - current_track_ids:
            self.counter.reject_pending(object_id, "track_lost_before_confirmation")
        self._active_track_ids = current_track_ids

        counted_now: list[int] = []
        is_vert = self.geometry.is_vertical
        active_track_count = sum(track.confirmed for track in tracks)
        self._peak_active_tracks = max(self._peak_active_tracks, active_track_count)
        for track in tracks:
            if track.confirmed:
                self._seen_track_ids.add(track.object_id)
            pos = track.centroid_y if is_vert else track.centroid_x
            event = self.counter.update(
                track.object_id,
                pos,
                confirmed=track.confirmed,
            )
            track.counted = self.counter.is_counted(track.object_id)
            if event == "counted":
                counted_now.append(track.object_id)

        belt_fg = det_result.mask
        if self.geometry.belt_roi != self.geometry.belt:
            belt_fg = det_result.mask.copy()
            rx1, ry1, rx2, ry2 = self.geometry.belt_roi
            belt_fg[ry1:ry2, rx1:rx2] = compute_roi_foreground_mask(
                image,
                self.geometry.belt_roi,
                median_kernel=self.geometry.stripe_median_kernel,
            )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        belt_reading = self.belt_estimator.update(
            gray,
            timestamp,
            self.geometry,
            foreground=belt_fg,
        )
        self._belt_status_counts[belt_reading.status] = (
            self._belt_status_counts.get(belt_reading.status, 0) + 1
        )
        if belt_reading.speed_px_per_sec is not None:
            self._belt_speeds.append(belt_reading.speed_px_per_sec)

        elapsed = max(1e-6, time.perf_counter() - t_start)
        self._total_proc_sec += elapsed
        inst_fps = 1.0 / elapsed
        self._ema_proc_fps = inst_fps if self._ema_proc_fps == 0.0 else 0.2 * inst_fps + 0.8 * self._ema_proc_fps

        report = FrameReport(
            frame_index=self._frame_index,
            timestamp=float(timestamp),
            total_count=self.counter.total,
            reverse_events=self.counter.reverse_events,
            counted_ids_this_frame=counted_now,
            tracks=tracks,
            detections=det_result.detections,
            mask=det_result.mask,
            belt=belt_reading,
            processing_fps=self._ema_proc_fps,
            frame_size=(width, height),
            active_track_count=active_track_count,
            candidate_crossings=self.counter.candidate_crossings,
            rejected_crossings=self.counter.rejected_crossings,
            pending_crossings=self.counter.pending_crossings,
        )
        self._frame_index += 1
        return image, report

    def summary(self) -> MonitorSummary:
        avg_fps = self._frame_index / self._total_proc_sec if self._total_proc_sec > 0 else 0.0
        avg_belt = float(np.mean(self._belt_speeds)) if self._belt_speeds else None
        return MonitorSummary(
            frames_processed=self._frame_index,
            total_count=self.counter.total if self.counter is not None else 0,
            reverse_events=self.counter.reverse_events if self.counter is not None else 0,
            avg_processing_fps=avg_fps,
            unique_tracks_seen=len(self._seen_track_ids),
            avg_belt_speed_px_s=avg_belt,
            belt_status_counts=dict(self._belt_status_counts),
            pixels_per_meter=None if self.scale is None else self.scale.pixels_per_meter,
            total_detections=self._total_detections,
            unique_track_ids_seen=(
                self.counter.unique_track_ids_seen if self.counter is not None else 0
            ),
            active_tracks=(
                sum(track.confirmed for track in self.tracker.tracks)
                if self.tracker is not None
                else 0
            ),
            peak_active_tracks=self._peak_active_tracks,
            candidate_crossings=(
                self.counter.candidate_crossings if self.counter is not None else 0
            ),
            rejected_crossings=(
                self.counter.rejected_crossings if self.counter is not None else 0
            ),
            pending_crossings=(
                self.counter.pending_crossings if self.counter is not None else 0
            ),
            tracks_without_crossing=(
                self.counter.tracks_without_crossing if self.counter is not None else 0
            ),
            crossing_rejection_reasons=(
                dict(self.counter.rejection_reasons) if self.counter is not None else {}
            ),
        )

    def _init_components(self, width: int, height: int) -> None:
        self.geometry = self.config.resolve(width, height)
        self.tracker = Tracker(
            gate_px=self.geometry.match_gate_px,
            max_missed=self.config.max_missed_frames,
            alpha=self.config.speed_alpha,
            min_hits=self.config.min_track_hits,
            speed_axis="vertical" if self.geometry.is_vertical else "horizontal",
        )
        self.counter = LineCounter(
            line_x=self.geometry.counting_line_pos,
            margin=self.geometry.count_margin_px,
            direction=self.geometry.direction,
        )
        self.belt_estimator = BeltSpeedEstimator(
            stop_shift_px=self.geometry.stop_shift_px,
            stop_confirm_frames=self.config.stop_confirm_frames,
            alpha=self.config.speed_alpha,
            texture_std_min=self.config.belt_texture_std_min,
            response_min=self.config.belt_response_min,
        )
