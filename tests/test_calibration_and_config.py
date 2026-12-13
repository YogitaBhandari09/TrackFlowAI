"""Tests for calibration, unit formatting, and configuration validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from trackflow.calibration import Scale, format_speed, save_calibration, scale_from_file
from trackflow.config import Config


def test_scale_from_reference_and_conversions() -> None:
    scale = Scale.from_reference(reference_px=100.0, reference_cm=10.0)
    assert math.isclose(scale.pixels_per_meter, 1000.0)
    assert math.isclose(scale.pixels_per_cm, 10.0)
    assert math.isclose(scale.to_meters_per_second(150.0), 0.15)
    assert math.isclose(scale.to_cm_per_second(150.0), 15.0)


def test_format_speed_never_invents_physical_units_without_scale() -> None:
    assert format_speed(120.0, None) == "120.0 px/s"
    assert format_speed(120.0, None, signed=120.0) == "120.0 px/s ->"
    assert format_speed(120.0, None, signed=-120.0) == "120.0 px/s <-"
    assert format_speed(None, Scale(1000.0)) == "unavailable"

    calibrated = format_speed(150.0, Scale(1000.0), signed=150.0)
    assert "0.150 m/s" in calibrated
    assert "15.0 cm/s" in calibrated


def test_calibration_file_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "calib.json"
    scale = Scale.from_reference(reference_px=200.0, reference_cm=25.0)
    save_calibration(path, scale, reference_px=200.0, reference_cm=25.0, notes="bench test")
    loaded = scale_from_file(path)
    assert math.isclose(loaded.pixels_per_meter, scale.pixels_per_meter, rel_tol=1e-4)

    ref_only = tmp_path / "ref_only.json"
    ref_only.write_text(json.dumps({"reference_px": 150, "reference_cm": 30}), encoding="utf-8")
    assert math.isclose(scale_from_file(ref_only).pixels_per_meter, 500.0)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        scale_from_file(bad)


def test_config_validation_and_geometry_scaling() -> None:
    with pytest.raises(ValueError):
        Config(direction="up")
    with pytest.raises(ValueError):
        Config(min_area=500, max_area=400)
    with pytest.raises(ValueError):
        Config(stripe_median_kernel=9)
    with pytest.raises(ValueError):
        Config(reference_px=100.0)  # missing reference_cm
    with pytest.raises(ValueError):
        Config().resolve(16, 16)

    geom = Config().resolve(1600, 900)
    assert geom.counting_line_x == 1300
    assert math.isclose(geom.min_area, 350.0 * 4.0)
    assert math.isclose(geom.match_gate_px, 160.0)
    assert geom.stripe_median_kernel == 7

    quick_geom = Config(stripe_median_kernel=5).resolve(800, 450)
    assert quick_geom.stripe_median_kernel == 5


@pytest.mark.parametrize(
    ("direction", "expected_position"),
    [
        ("left_to_right", 650),
        ("right_to_left", 150),
        ("top_to_bottom", 285),
        ("bottom_to_top", 175),
    ],
)
def test_default_counting_line_is_inside_detection_roi_for_each_direction(
    direction: str,
    expected_position: int,
) -> None:
    geometry = Config(direction=direction).resolve(800, 450)
    start, end = (
        (geometry.belt[1], geometry.belt[3])
        if geometry.is_vertical
        else (geometry.belt[0], geometry.belt[2])
    )

    assert geometry.counting_line_pos == expected_position
    assert start <= geometry.counting_line_pos < end


def test_config_rejects_counting_line_outside_detection_roi() -> None:
    with pytest.raises(ValueError, match="inside the detection ROI"):
        Config(direction="top_to_bottom", line_ratio=0.9).resolve(800, 450)


def test_config_rejects_line_without_hysteresis_room() -> None:
    with pytest.raises(ValueError, match="leave room for the count margin"):
        Config(direction="left_to_right", line_ratio=0.94).resolve(800, 450)


@pytest.mark.parametrize(
    ("direction", "expected_axis", "expected_position"),
    [
        ("left_to_right", "horizontal", 250),
        ("right_to_left", "horizontal", 250),
        ("top_to_bottom", "vertical", 125),
        ("bottom_to_top", "vertical", 125),
    ],
)
def test_config_resolves_direction_aware_line_and_independent_rois(
    direction: str,
    expected_axis: str,
    expected_position: int,
) -> None:
    config = Config(
        direction=direction,
        line_ratio=0.25,
        belt_ratio=(0.1, 0.1, 0.9, 0.9),
        belt_roi_ratio=(0.2, 0.2, 0.8, 0.8),
    )

    geometry = config.resolve(1000, 500)

    assert ("vertical" if geometry.is_vertical else "horizontal") == expected_axis
    assert geometry.counting_line_pos == expected_position
    assert geometry.belt == (100, 50, 900, 450)
    assert geometry.belt_roi == (200, 100, 800, 400)
