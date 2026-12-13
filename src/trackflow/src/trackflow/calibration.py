"""Convert pixel speed into physical speed when a scale is known.

A camera image does not contain metres. The scale has to be measured:
pick a real length on the belt (a ruler, a tile, a printed mark) and count
how many pixels that length occupies in the processed frame.

    pixels_per_meter = reference_pixels / reference_meters
    meters_per_second = pixels_per_second / pixels_per_meter

Without that measurement the display stays in px/s.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scale:
    pixels_per_meter: float

    def __post_init__(self) -> None:
        if self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be positive")

    @classmethod
    def from_reference(cls, reference_px: float, reference_cm: float) -> Scale:
        if reference_px <= 0 or reference_cm <= 0:
            raise ValueError("reference length and pixel length must be positive")
        reference_m = reference_cm / 100.0
        return cls(reference_px / reference_m)

    def to_meters_per_second(self, pixels_per_second: float) -> float:
        return pixels_per_second / self.pixels_per_meter

    def to_cm_per_second(self, pixels_per_second: float) -> float:
        return self.to_meters_per_second(pixels_per_second) * 100.0


def format_speed(pixels_per_second: float | None, scale: Scale | None, signed: float | None = None) -> str:
    """Label the unit. Physical units appear only when `scale` is set."""
    if pixels_per_second is None:
        return "unavailable"
    arrow = ""
    if signed is not None:
        arrow = " ->" if signed >= 0 else " <-"
    if scale is None:
        return f"{pixels_per_second:.1f} px/s{arrow}"
    meters = scale.to_meters_per_second(pixels_per_second)
    centimeters = meters * 100.0
    return f"{meters:.3f} m/s ({centimeters:.1f} cm/s){arrow}"


def scale_from_file(path: str | Path) -> Scale:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "pixels_per_meter" in data:
        return Scale(float(data["pixels_per_meter"]))
    if "reference_px" in data and "reference_cm" in data:
        return Scale.from_reference(float(data["reference_px"]), float(data["reference_cm"]))
    raise ValueError("Calibration file needs pixels_per_meter, or reference_px and reference_cm")
