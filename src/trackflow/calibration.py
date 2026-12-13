"""Convert pixel speed into physical speed when a scale is known.

A camera image does not contain metres. A physical reference visible in the
conveyor plane (a ruler, printed gauge bar, or known belt width) must be
measured in pixels:

    pixels_per_meter = reference_px / (reference_cm / 100.0)
    meters_per_second = pixels_per_second / pixels_per_meter

Without calibration, speeds stay strictly in px/s and are never labelled as
physical units.

Assumptions and perspective limitation:
- A single scalar `pixels_per_meter` assumes the camera is mounted roughly
  perpendicular to the belt surface (planar scale along the belt axis) and all
  measured objects move in approximately the same plane as the calibration
  marker.
- When a camera views the belt at a steep oblique angle, perspective foreshortening
  changes the pixel-to-meter ratio from near-field to far-field; a 4-point planar
  homography (`cv2.getPerspectiveTransform`) should be used in that case.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Scale:
    """Linear spatial scale in pixels per meter."""

    pixels_per_meter: float

    def __post_init__(self) -> None:
        if self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be positive")

    @property
    def pixels_per_cm(self) -> float:
        return self.pixels_per_meter / 100.0

    @classmethod
    def from_reference(cls, reference_px: float, reference_cm: float) -> Scale:
        """Create a scale from a known physical length in cm and its pixel span."""
        if reference_px <= 0 or reference_cm <= 0:
            raise ValueError("reference length and pixel length must be positive")
        reference_m = reference_cm / 100.0
        return cls(reference_px / reference_m)

    def to_meters_per_second(self, pixels_per_second: float) -> float:
        return pixels_per_second / self.pixels_per_meter

    def to_cm_per_second(self, pixels_per_second: float) -> float:
        return self.to_meters_per_second(pixels_per_second) * 100.0


def format_speed(
    pixels_per_second: float | None,
    scale: Scale | None,
    signed: float | None = None,
    vertical: bool = False,
) -> str:
    """Format speed with strict unit honesty (physical units only when calibrated)."""
    if pixels_per_second is None:
        return "unavailable"
    arrow = ""
    if signed is not None:
        if vertical:
            arrow = " v" if signed >= 0 else " ^"
        else:
            arrow = " ->" if signed >= 0 else " <-"
    if scale is None:
        return f"{pixels_per_second:.1f} px/s{arrow}"
    meters = scale.to_meters_per_second(pixels_per_second)
    centimeters = meters * 100.0
    return f"{meters:.3f} m/s ({centimeters:.1f} cm/s){arrow}"


def scale_from_file(path: str | Path) -> Scale:
    """Load calibration scale from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "pixels_per_meter" in data:
        return Scale(float(data["pixels_per_meter"]))
    if "reference_px" in data and "reference_cm" in data:
        return Scale.from_reference(float(data["reference_px"]), float(data["reference_cm"]))
    raise ValueError("Calibration file needs pixels_per_meter, or reference_px and reference_cm")


def save_calibration(
    path: str | Path,
    scale: Scale,
    reference_px: float | None = None,
    reference_cm: float | None = None,
    notes: str | None = None,
) -> Path:
    """Persist calibration metadata as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "pixels_per_meter": round(scale.pixels_per_meter, 4),
        "pixels_per_cm": round(scale.pixels_per_cm, 4),
    }
    if reference_px is not None:
        payload["reference_px"] = round(float(reference_px), 3)
    if reference_cm is not None:
        payload["reference_cm"] = round(float(reference_cm), 3)
    if notes:
        payload["notes"] = notes
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def interactive_calibrate(frame: np.ndarray) -> tuple[Scale, float, float]:
    """Prompt the user to click two endpoints on `frame` and enter physical length in cm."""
    points: list[tuple[int, int]] = []
    window_name = "TrackFlowAI Calibration - Click 2 points, ENTER to confirm, ESC to cancel"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= 2:
                points.clear()
            points.append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _on_mouse)

    try:
        while True:
            canvas = frame.copy()
            cv2.putText(
                canvas,
                "Click 2 endpoints of known reference distance; press ENTER (or R reset, ESC cancel)",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            for pt in points:
                cv2.circle(canvas, pt, 5, (0, 255, 0), -1)
            if len(points) == 2:
                cv2.line(canvas, points[0], points[1], (0, 255, 0), 2)
                dist_px = math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
                cv2.putText(
                    canvas,
                    f"Distance: {dist_px:.1f} px",
                    (16, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(points) == 2:
                break
            if key in (ord("r"), ord("R")):
                points.clear()
            elif key == 27:
                raise RuntimeError("Calibration cancelled by user")
    finally:
        cv2.destroyWindow(window_name)

    reference_px = math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    if reference_px <= 1.0:
        raise ValueError("Selected calibration points are too close")
    raw = input(f"Measured {reference_px:.1f} px. Enter real-world distance in cm: ").strip()
    reference_cm = float(raw)
    scale = Scale.from_reference(reference_px, reference_cm)
    return scale, reference_px, reference_cm
