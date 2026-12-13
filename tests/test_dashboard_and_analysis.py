"""Tests for video metadata inspection, dashboard backend analysis, and ground-truth comparison."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from trackflow.analysis import compare_with_ground_truth, render_roi_preview, run_video_analysis
from trackflow.calibration import Scale
from trackflow.config import Config
from trackflow.synthetic import generate_demo_video
from trackflow.video_io import VideoError, VideoWriter, inspect_video


def test_inspect_video_valid_and_invalid(tmp_path: Path) -> None:
    clip = tmp_path / "sample.mp4"
    with VideoWriter(clip, fps=25.0, size=(320, 240)) as writer:
        for i in range(10):
            writer.write(np.full((240, 320, 3), i * 15, dtype=np.uint8))

    meta, first = inspect_video(clip)
    assert meta.filename == "sample.mp4"
    assert meta.width == 320
    assert meta.height == 240
    assert abs(meta.fps - 25.0) < 0.5
    assert meta.frame_count == 10
    assert abs(meta.duration_sec - 0.4) < 0.05
    assert first.shape == (240, 320, 3)

    corrupt = tmp_path / "corrupt.avi"
    corrupt.write_bytes(b"not a real video")
    with pytest.raises(VideoError):
        inspect_video(corrupt)


def test_render_roi_preview_preserves_shape() -> None:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    preview = render_roi_preview(frame, Config())
    assert preview.shape == (450, 800, 3)
    assert int(preview.sum()) > 0


def test_render_roi_preview_shows_vertical_line_and_separate_speed_roi() -> None:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    config = Config(
        direction="top_to_bottom",
        line_ratio=0.25,
        belt_ratio=(0.1, 0.1, 0.9, 0.9),
        belt_roi_ratio=(0.2, 0.2, 0.8, 0.8),
    )

    preview = render_roi_preview(frame, config)

    assert tuple(preview[112, 400]) == (0, 230, 255)
    assert tuple(preview[200, 80]) == (45, 190, 220)
    assert tuple(preview[150, 160]) == (110, 235, 160)


def test_run_video_analysis_end_to_end_with_ground_truth(tmp_path: Path) -> None:
    sim_mp4 = tmp_path / "conveyor_simulation.mp4"
    sim_gt = tmp_path / "conveyor_simulation_gt.json"
    generate_demo_video(output_path=sim_mp4, gt_path=sim_gt)

    out_mp4 = tmp_path / "annotated.mp4"
    out_json = tmp_path / "report.json"
    progress_calls: list[tuple[int, int]] = []

    cfg = Config(reference_px=100.0, reference_cm=10.0)
    result = run_video_analysis(
        video_path=sim_mp4,
        config=cfg,
        output_video_path=out_mp4,
        output_json_path=out_json,
        scale=Scale.from_reference(100.0, 10.0),
        progress_callback=lambda cur, tot, _rep: progress_calls.append((cur, tot)),
    )

    assert out_mp4.is_file() and out_mp4.stat().st_size > 10000
    assert out_json.is_file()
    assert len(progress_calls) == result.summary.frames_processed == 570
    assert result.summary.total_count == 9
    assert len(result.objects) == 9
    assert all(obj.counted for obj in result.objects)
    assert all(obj.avg_speed_px_s is not None and obj.max_speed_px_s is not None for obj in result.objects)
    assert len(result.timeseries) == 570
    assert len(result.object_speed_series) > 0

    # Verify annotated MP4 is readable back with OpenCV
    out_meta, _ = inspect_video(out_mp4)
    assert out_meta.frame_count == 570

    # Verify JSON report schema
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["summary"]["total_unique_objects_counted"] == 9
    assert loaded["summary"]["confirmed_crossings"] == 9
    assert loaded["summary"]["total_detections"] > 0
    assert loaded["summary"]["unique_track_ids_seen"] >= loaded["summary"]["unique_tracks_seen"]
    assert loaded["calibration"]["pixels_per_meter"] == 1000.0
    configuration = loaded["configuration"]
    assert configuration["detection_roi_bounds"] == configuration["belt_bounds"]
    assert configuration["belt_speed_roi_bounds"] == configuration["belt_roi_bounds"]
    assert configuration["counting_line_axis"] == "horizontal"
    assert configuration["counting_line_position"] == configuration["counting_line_x"]

    # Verify ground-truth comparison helper
    cmp_stats = compare_with_ground_truth(result, sim_gt)
    assert cmp_stats["count_exact_match"] is True
    assert cmp_stats["belt_mae_px_s"] is not None and cmp_stats["belt_mae_px_s"] < 8.0


def test_run_video_analysis_uses_independent_roi_and_vertical_line(tmp_path: Path) -> None:
    input_video = tmp_path / "short.mp4"
    with VideoWriter(input_video, fps=30.0, size=(320, 240)) as writer:
        for frame_num in range(3):
            frame = np.full((240, 320, 3), 24 + frame_num, dtype=np.uint8)
            writer.write(frame)

    config = Config(
        direction="bottom_to_top",
        line_ratio=0.75,
        belt_ratio=(0.1, 0.1, 0.9, 0.9),
        belt_roi_ratio=(0.2, 0.2, 0.8, 0.8),
    )
    report_path = tmp_path / "short.json"

    run_video_analysis(
        video_path=input_video,
        config=config,
        output_video_path=tmp_path / "short_annotated.mp4",
        output_json_path=report_path,
    )

    configuration = json.loads(report_path.read_text(encoding="utf-8"))["configuration"]
    assert configuration["direction"] == "bottom_to_top"
    assert configuration["counting_line_axis"] == "vertical"
    assert configuration["counting_line_position"] == 180
    assert configuration["detection_roi_bounds"] == [32, 24, 288, 216]
    assert configuration["belt_speed_roi_bounds"] == [64, 48, 256, 192]


def test_dashboard_module_imports_cleanly() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("dashboard", Path("dashboard.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def test_dashboard_direction_and_separate_roi_controls() -> None:
    from streamlit.testing.v1 import AppTest

    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(str(dashboard_path)).run()
    assert not app.exception

    direction = next(widget for widget in app.selectbox if widget.label == "Conveyor travel direction")
    assert len(direction.options) == 4
    direction.set_value("bottom_to_top").run()
    assert not app.exception
    assert any(
        widget.label == "Counting line position along travel direction (%)"
        for widget in app.slider
    )
    assert any(widget.label == "Advanced Settings" for widget in app.expander)
    processing_mode = next(widget for widget in app.selectbox if widget.label == "Processing mode")
    assert processing_mode.value == "Balanced (800 px)"
    assert "Quick (640 px)" in processing_mode.options
    assert not any(widget.label.startswith("Left %") for widget in app.slider)

    roi_toggle = next(
        widget
        for widget in app.checkbox
        if widget.label == "Use a separate belt-speed measurement ROI"
    )
    roi_toggle.check().run()
    assert not app.exception
    assert roi_toggle.value


def test_drawable_canvas_renders_in_streamlit_app(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    script = tmp_path / "roi_canvas_app.py"
    script.write_text(
        "\n".join(
            [
                "import numpy as np",
                "from dashboard import _draw_roi_selector",
                "_draw_roi_selector(",
                "    np.zeros((240, 320, 3), dtype=np.uint8),",
                "    label='object-detection ROI',",
                "    key='test_detection_roi',",
                "    direction='left_to_right',",
                "    line_ratio=0.8125,",
                "    default_ratio=(0.05, 0.266, 0.95, 0.756),",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    app = AppTest.from_file(str(script)).run()
    assert not app.exception, [str(error.value) for error in app.exception]


def test_canvas_roi_selection_normalizes_scaled_rectangles() -> None:
    import importlib.util

    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    spec = importlib.util.spec_from_file_location("dashboard_roi_test", dashboard_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    selected = module._roi_ratio_from_canvas(
        {
            "objects": [
                {
                    "type": "rect",
                    "left": 100,
                    "top": 50,
                    "width": 200,
                    "height": 100,
                    "scaleX": 0.5,
                    "scaleY": 2.0,
                    "originX": "left",
                    "originY": "top",
                }
            ]
        },
        canvas_width=800,
        canvas_height=400,
        default_ratio=(0.0, 0.0, 1.0, 1.0),
    )
    assert selected == (0.125, 0.125, 0.25, 0.625)

    default = (0.05, 0.1, 0.95, 0.9)
    assert module._roi_ratio_from_canvas(None, 800, 400, default) == default
