"""Tests for independent belt-speed estimation and video I/O error handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from trackflow.belt import BeltSpeedEstimator
from trackflow.config import Config
from trackflow.video_io import VideoError, VideoSource


def _make_textured_gray(
    belt_offset: float,
    static_offset: float = 0.0,
    textured_belt: bool = True,
    textured_static: bool = False,
) -> np.ndarray:
    gray = np.full((450, 800), 30, dtype=np.uint8)
    if textured_static:
        for sx in range(0, 800, 40):
            px = int(round((sx + static_offset) % 800))
            if px < 797:
                gray[10:90, px : px + 3] = 140

    belt = np.full((220, 720), 80, dtype=np.uint8)
    if textured_belt:
        for bx in range(0, 720, 45):
            px = int(round((bx + belt_offset) % 720))
            if px < 718:
                belt[:, px : px + 2] = 150
    gray[120:340, 40:760] = belt
    return gray


def test_belt_moving_slowing_and_stopped_states() -> None:
    geom = Config().resolve(800, 450)
    est = BeltSpeedEstimator(
        stop_shift_px=geom.stop_shift_px,
        stop_confirm_frames=3,
        alpha=0.5,
        texture_std_min=2.0,
        response_min=0.08,
    )

    offset = 0.0
    dt = 1.0 / 30.0
    readings = []
    # 15 frames steady at 150 px/s, 10 frames slowing 150->0, 8 frames stopped (0)
    for f in range(33):
        if f < 15:
            speed = 150.0
        elif f < 25:
            speed = 150.0 * (1.0 - (f - 15) / 10.0)
        else:
            speed = 0.0
        offset += speed * dt
        gray = _make_textured_gray(offset)
        readings.append(est.update(gray, f * dt, geom))

    assert readings[0].status == "warming_up"
    assert readings[14].status == "moving"
    assert readings[14].speed_px_per_sec is not None
    assert abs(readings[14].speed_px_per_sec - 150.0) < 8.0

    assert any(r.status == "slowing" for r in readings[16:28])
    assert readings[-1].status == "stopped"
    assert readings[-1].speed_px_per_sec == 0.0


def test_belt_stationary_reports_stopped_zero() -> None:
    geom = Config().resolve(800, 450)
    est = BeltSpeedEstimator(stop_shift_px=0.35, stop_confirm_frames=3)
    gray = _make_textured_gray(12.0)

    readings = [est.update(gray, i / 30.0, geom) for i in range(6)]
    assert readings[-1].status == "stopped"
    assert readings[-1].speed_px_per_sec == 0.0


def test_low_texture_belt_reports_unavailable_honestly() -> None:
    geom = Config().resolve(800, 450)
    est = BeltSpeedEstimator(texture_std_min=2.0)
    flat = _make_textured_gray(0.0, textured_belt=False)

    est.update(flat, 0.0, geom)
    reading = est.update(flat, 1.0 / 30.0, geom)
    assert reading.status == "unavailable"
    assert reading.speed_px_per_sec is None
    assert reading.reason == "low_texture"


def test_belt_speed_independent_of_object_speed_and_camera_shake() -> None:
    geom = Config().resolve(800, 450)
    est = BeltSpeedEstimator(alpha=0.6, texture_std_min=2.0, response_min=0.08)

    dt = 1.0 / 30.0
    # Belt moves +4 px/f (120 px/s), camera shakes +2 px/f (appears as +2 static shift),
    # while a masked object sits at a completely different velocity (+9 px/f).
    for f in range(10):
        cam_shift = f * 2.0
        belt_in_frame = f * 4.0 + cam_shift
        gray = _make_textured_gray(belt_in_frame, static_offset=cam_shift, textured_static=True)
        fg = np.zeros_like(gray)
        ox = 120 + f * 9
        cv2.rectangle(gray, (ox, 190), (ox + 60, 240), 220, -1)
        cv2.rectangle(fg, (ox, 190), (ox + 60, 240), 255, -1)
        reading = est.update(gray, f * dt, geom, foreground=fg)

    assert reading.status == "moving"
    assert reading.speed_px_per_sec is not None
    assert abs(reading.speed_px_per_sec - 120.0) < 10.0


def test_invalid_video_input_raises_video_error(tmp_path: Path) -> None:
    with pytest.raises(VideoError):
        VideoSource(path=tmp_path / "does_not_exist.mp4")

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid mp4 stream")
    with pytest.raises(VideoError):
        VideoSource(path=corrupt)

    with pytest.raises(ValueError):
        VideoSource()
