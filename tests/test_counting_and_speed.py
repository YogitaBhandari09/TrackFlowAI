"""Tests for counting hysteresis, reverse movement, occlusion near line, and speed."""

from __future__ import annotations

import math

import pytest

from trackflow.counting import LineCounter
from trackflow.detection import Detection
from trackflow.speed import SpeedSeries
from trackflow.tracking import Tracker


def test_line_counter_counts_once_and_ignores_flicker() -> None:
    counter = LineCounter(line_x=500.0, margin=12.0, direction="left_to_right")

    # Jitter back and forth across 500 without committing past 512
    expected_events = (None, None, "rejected", None, "rejected", None)
    for x, expected_event in zip(
        (490.0, 504.0, 496.0, 508.0, 498.0, 511.0),
        expected_events,
    ):
        assert counter.update(1, x) == expected_event
    assert counter.total == 0
    assert counter.rejected_crossings == 2

    # Commit past margin -> counted once
    assert counter.update(1, 515.0) == "counted"
    assert counter.total == 1
    assert counter.is_counted(1)

    # Further movement never double-counts
    assert counter.update(1, 560.0) is None
    assert counter.total == 1


@pytest.mark.parametrize(
    ("direction", "positions"),
    [
        ("left_to_right", (90.0, 102.0, 106.0)),
        ("right_to_left", (110.0, 98.0, 94.0)),
        ("top_to_bottom", (90.0, 102.0, 106.0)),
        ("bottom_to_top", (110.0, 98.0, 94.0)),
    ],
)
def test_line_counter_counts_in_all_conveyor_directions(
    direction: str,
    positions: tuple[float, float, float],
) -> None:
    counter = LineCounter(line_x=100.0, margin=5.0, direction=direction)
    assert counter.update(1, positions[0]) is None
    assert counter.update(1, positions[1]) is None
    assert counter.update(1, positions[2]) == "counted"
    assert counter.total == 1


@pytest.mark.parametrize(
    ("direction", "positions"),
    [
        ("left_to_right", (95.0, 101.0, 102.0)),
        ("right_to_left", (105.0, 99.0, 98.0)),
        ("top_to_bottom", (95.0, 101.0, 102.0)),
        ("bottom_to_top", (105.0, 99.0, 98.0)),
    ],
)
def test_confirmed_crossing_needs_two_downstream_observations_when_margin_is_not_reached(
    direction: str,
    positions: tuple[float, float, float],
) -> None:
    counter = LineCounter(line_x=100.0, margin=12.0, direction=direction)
    assert counter.update(1, positions[0]) is None
    assert counter.update(1, positions[1]) is None
    assert counter.total == 0
    assert counter.update(1, positions[2]) == "counted"
    assert counter.total == 1
    assert counter.candidate_crossings == 1
    assert counter.rejected_crossings == 0


def test_line_counter_reports_rejected_and_track_lost_crossing_candidates() -> None:
    counter = LineCounter(line_x=100.0, margin=12.0, direction="left_to_right")
    counter.update(1, 90.0)
    assert counter.update(1, 101.0) is None
    assert counter.update(1, 99.0) == "rejected"

    counter.update(2, 90.0)
    assert counter.update(2, 101.0) is None
    assert counter.reject_pending(2, "track_lost_before_confirmation")

    assert counter.candidate_crossings == 2
    assert counter.rejected_crossings == 2
    assert counter.pending_crossings == 0
    assert counter.rejection_reasons == {
        "retreated_before_confirmation": 1,
        "track_lost_before_confirmation": 1,
    }


@pytest.mark.parametrize(
    ("direction", "upstream", "downstream"),
    [
        ("left_to_right", 480.0, 520.0),
        ("right_to_left", 520.0, 480.0),
        ("top_to_bottom", 480.0, 520.0),
        ("bottom_to_top", 520.0, 480.0),
    ],
)
def test_line_counter_reverse_crossing_does_not_recount(
    direction: str,
    upstream: float,
    downstream: float,
) -> None:
    counter = LineCounter(line_x=500.0, margin=10.0, direction=direction)
    assert counter.update(7, upstream) is None
    assert counter.update(7, downstream) == "counted"
    assert counter.total == 1

    # Reverse back upstream past margin
    assert counter.update(7, upstream) == "reversed"
    assert counter.reverse_events == 1
    assert counter.total == 1

    # Cross forward again -> still counted only once
    assert counter.update(7, downstream) is None
    assert counter.total == 1


@pytest.mark.parametrize(
    ("direction", "vertical"),
    [
        ("left_to_right", False),
        ("right_to_left", False),
        ("top_to_bottom", True),
        ("bottom_to_top", True),
    ],
)
def test_temporary_detection_loss_near_counting_line(
    direction: str,
    vertical: bool,
) -> None:
    positive = direction in ("left_to_right", "top_to_bottom")
    line_position = 220.0 if vertical else 500.0
    positions = [line_position - 70.0 + step * 15.0 for step in range(12)]
    if not positive:
        positions = [2.0 * line_position - position for position in positions]
    axis = 1 if vertical else 0
    tracker = Tracker(
        gate_px=60.0,
        max_missed=8,
        alpha=0.5,
        min_hits=2,
        speed_axis="vertical" if vertical else "horizontal",
    )
    counter = LineCounter(line_x=line_position, margin=12.0, direction=direction)

    for step, position in enumerate(positions):
        t = step * 0.1
        x, y = (200.0, position) if vertical else (position, 200.0)
        dets = []
        if not 4 <= step <= 6:
            bbox = (180, int(y - 20), 40, 40) if vertical else (int(x - 20), 180, 40, 40)
            dets = [Detection(x, y, bbox, 1600.0)]
        tracks = tracker.update(dets, t, (800, 450))
        for tr in tracks:
            counter.update(
                tr.object_id,
                tr.centroid_y if axis else tr.centroid_x,
                confirmed=tr.confirmed,
            )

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
