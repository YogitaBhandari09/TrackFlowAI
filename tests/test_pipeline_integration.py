"""End-to-end integration test on the multi-scenario synthetic conveyor video."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trackflow.config import Config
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
