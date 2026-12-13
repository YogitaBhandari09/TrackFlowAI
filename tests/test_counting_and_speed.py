"""Tests for counting hysteresis, reverse movement, occlusion near line, and speed."""

from __future__ import annotations

import math

from trackflow.counting import LineCounter
from trackflow.detection import Detection
from trackflow.speed import SpeedSeries
from trackflow.tracking import Tracker


def test_line_counter_counts_once_and_ignores_flicker() -> None:
    counter = LineCounter(line_x=500.0, margin=12.0, direction="left_to_right")

    # Jitter back and forth across 500 without committing past 512
    for x in (490.0, 504.0, 496.0, 508.0, 498.0, 511.0):
        assert counter.update(1, x) is None
    assert counter.total == 0

    # Commit past margin -> counted once
    assert counter.update(1, 515.0) == "counted"
    assert counter.total == 1
    assert counter.is_counted(1)

    # Further movement never double-counts
    assert counter.update(1, 560.0) is None
    assert counter.total == 1


def test_line_counter_reverse_crossing_does_not_recount() -> None:
    counter = LineCounter(line_x=500.0, margin=10.0, direction="left_to_right")
    assert counter.update(7, 480.0) is None
    assert counter.update(7, 520.0) == "counted"
    assert counter.total == 1

    # Reverse back upstream past margin
    assert counter.update(7, 485.0) == "reversed"
    assert counter.reverse_events == 1
    assert counter.total == 1

    # Cross forward again -> still counted only once
    assert counter.update(7, 525.0) is None
    assert counter.total == 1


def test_temporary_detection_loss_near_counting_line() -> None:
    tracker = Tracker(gate_px=60.0, max_missed=8, alpha=0.5, min_hits=2)
    counter = LineCounter(line_x=500.0, margin=12.0, direction="left_to_right")

    for step in range(12):
        t = step * 0.1
        x = 430.0 + step * 15.0  # crosses 500 at step 5 (x=505) and 520 at step 6
        # Drop detections right at the line (steps 4, 5, 6)
        dets = [] if 4 <= step <= 6 else [Detection(x, 200.0, (int(x - 20), 180, 40, 40), 1600.0)]
        tracks = tracker.update(dets, t, (800, 450))
        for tr in tracks:
            counter.update(tr.object_id, tr.centroid_x, confirmed=tr.confirmed)

    assert counter.total == 1
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].object_id == 1


def test_speed_series_uses_timestamps_and_handles_missed_frames() -> None:
    series = SpeedSeries(alpha=0.5)
    # 120 px/s with irregular timestamps and a missed interval
    series.update(0.0, 100.0)
    series.update(0.05, 106.0)   # 120 px/s
    series.update(0.20, 124.0)   # 150 ms gap -> 18 px / 0.15s = 120 px/s
    series.update(0.24, 128.8)   # 40 ms -> 4.8 px / 0.04s = 120 px/s

    assert series.smoothed_px_s is not None
    assert series.average_px_s is not None
    assert math.isclose(series.smoothed_px_s, 120.0, rel_tol=1e-6)
    assert math.isclose(series.average_px_s, 120.0, rel_tol=1e-6)
    assert series.direction == "right"
