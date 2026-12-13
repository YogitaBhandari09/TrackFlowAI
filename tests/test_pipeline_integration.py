"""End-to-end integration test on the multi-scenario synthetic conveyor video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trackflow.config import Config
from trackflow.detection import Detection
from trackflow.pipeline import MonitorPipeline
from trackflow.synthetic import generate_demo_video
from trackflow.video_io import VideoSource


def test_full_multi_scenario_synthetic_pipeline(tmp_path: Path) -> None:
    video_path = tmp_path / "sim.mp4"
    gt_path = tmp_path / "sim_gt.json"
    gt = generate_demo_video(output_path=video_path, gt_path=gt_path)

    cfg = Config(reference_px=100.0, reference_cm=10.0)
    pipeline = MonitorPipeline(cfg)

    belt_errors: list[float] = []
    seen_statuses: set[str] = set()

    with VideoSource(path=video_path) as source:
        while True:
            ok, frame, ts = source.read()
            if not ok or frame is None:
                break
            _, report = pipeline.process_frame(frame, ts)
            seen_statuses.add(report.belt.status)
            if report.belt.speed_px_per_sec is not None and report.frame_index > 5:
                gt_belt = gt["frames"][report.frame_index]["belt_speed_px_s"]
                belt_errors.append(abs(report.belt.speed_px_per_sec - gt_belt))

    summary = pipeline.summary()
    assert summary.frames_processed == gt["total_frames"]
    assert summary.total_count == gt["expected_total_count"]
    assert summary.reverse_events == 0
    assert summary.pixels_per_meter == 1000.0
    assert {"moving", "slowing", "stopped"}.issubset(seen_statuses)
    assert float(np.mean(belt_errors)) < 8.0


@pytest.mark.parametrize(
    ("direction", "vertical"),
    [
        ("left_to_right", False),
        ("right_to_left", False),
        ("top_to_bottom", True),
        ("bottom_to_top", True),
    ],
)
def test_pipeline_counts_each_tracked_id_once_across_dropout_and_reverse(
    direction: str,
    vertical: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trackflow.pipeline as pipeline_module
    from trackflow.detection import DetectionResult

    line = 225.0 if vertical else 400.0
    positive = direction in ("left_to_right", "top_to_bottom")
    path = [line - 70.0 + step * 15.0 for step in range(8)]
    if not positive:
        path = [2.0 * line - position for position in path]
    detections = [
        None if 4 <= index <= 6 else position
        for index, position in enumerate(path)
    ]
    detections += list(reversed(path))
    detections += path
    sequence = iter(detections)

    def fake_detect_objects(frame: np.ndarray, _geometry: object) -> DetectionResult:
        position = next(sequence)
        if position is None:
            found: list[Detection] = []
        else:
            x, y = (200.0, position) if vertical else (position, 200.0)
            bbox = (180, int(y - 20), 40, 40) if vertical else (int(x - 20), 180, 40, 40)
            found = [Detection(x, y, bbox, 1600.0)]
        return DetectionResult(found, np.zeros(frame.shape[:2], dtype=np.uint8))

    monkeypatch.setattr(pipeline_module, "detect_objects", fake_detect_objects)
    pipeline = MonitorPipeline(
        Config(
            direction=direction,
            line_ratio=0.5,
            belt_ratio=(0.05, 0.1, 0.95, 0.9),
            min_track_hits=2,
        )
    )
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    for frame_index in range(len(detections)):
        pipeline.process_frame(frame, frame_index / 10.0)

    summary = pipeline.summary()
    assert summary.total_count == 1
    assert summary.unique_tracks_seen == 1
    assert len(pipeline.tracker.tracks) == 1
    assert pipeline.tracker.tracks[0].object_id == 1
    assert pipeline.counter.is_counted(1)
