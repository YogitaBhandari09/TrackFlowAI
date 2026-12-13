"""Tests for classical detection, touching object separation, lighting, and tracking."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from trackflow.config import Config
from trackflow.detection import Detection, detect_objects
from trackflow.tracking import Tracker


def _textured_belt_frame(
    belt_offset: float = 0.0,
    ambient_gain: float = 1.0,
    shadow: bool = False,
) -> np.ndarray:
    frame = np.full((450, 800, 3), 24, dtype=np.uint8)
    belt = np.full((220, 720, 3), 84, dtype=np.float32)
    for stripe in range(0, 720, 45):
        sx = int(round((stripe + belt_offset) % 720))
        if sx < 718:
            belt[:, sx : sx + 2, :] = 136.0
    if shadow:
        xs = np.arange(720, dtype=np.float32)[None, :]
        band = 1.0 - 0.30 * np.exp(-0.5 * ((xs - 320.0) / 55.0) ** 2)
        belt *= band[:, :, None]
    belt *= ambient_gain
    frame[120:340, 40:760] = np.clip(belt, 0, 255).astype(np.uint8)
    return frame


def test_detect_multiple_sizes_and_achromatic_under_shadow() -> None:
    geom = Config().resolve(800, 450)
    frame = _textured_belt_frame(belt_offset=10.0, ambient_gain=0.80, shadow=True)
    # Small coloured box, large light-grey box, dark charcoal box in shadow
    cv2.rectangle(frame, (110, 145), (144, 173), (30, 180, 40), -1)
    cv2.rectangle(frame, (295, 265), (349, 305), (18, 18, 20), -1)
    cv2.rectangle(frame, (480, 195), (554, 245), (190, 190, 190), -1)

    res = detect_objects(frame, geom)
    assert len(res.detections) == 3
    xs = [d.centroid_x for d in res.detections]
    assert xs[0] < xs[1] < xs[2]


def test_split_touching_objects_of_different_sizes() -> None:
    geom = Config().resolve(800, 450)
    frame = _textured_belt_frame()
    # Two touching circular objects of different radii
    cv2.circle(frame, (260, 220), 28, (220, 110, 30), -1)
    cv2.circle(frame, (305, 220), 19, (30, 150, 230), -1)

    res = detect_objects(frame, geom)
    assert len(res.detections) == 2
    assert abs(res.detections[0].centroid_x - 260) < 6
    assert abs(res.detections[1].centroid_x - 305) < 6


def test_invalid_frames_raise_value_error() -> None:
    geom = Config().resolve(800, 450)
    with pytest.raises(ValueError):
        detect_objects(np.empty((0, 0, 3), dtype=np.uint8), geom)
    with pytest.raises(ValueError):
        detect_objects(np.zeros((200, 200, 3), dtype=np.uint8), geom)


def test_tracker_persistent_ids_and_temporary_occlusion() -> None:
    tracker = Tracker(gate_px=60.0, max_missed=6, alpha=0.5, min_hits=2)
    frame_size = (800, 450)

    # Two objects moving in parallel; obj A disappears for 4 frames then returns
    for step in range(15):
        t = step * 0.1
        dets = [Detection(100.0 + step * 15.0, 280.0, (80 + step * 15, 260, 40, 40), 1600.0)]
        if not (5 <= step <= 8):
            dets.append(
                Detection(120.0 + step * 12.0, 160.0, (100 + step * 12, 140, 40, 40), 1600.0)
            )
        tracks = tracker.update(dets, t, frame_size)

    assert len(tracks) == 2
    ids = sorted(tr.object_id for tr in tracks)
    assert ids == [1, 2]
    assert all(tr.confirmed for tr in tracks)
