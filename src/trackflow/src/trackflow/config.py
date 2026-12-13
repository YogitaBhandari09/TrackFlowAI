"""Geometry and thresholds for one monitoring run.

Default pixel values match the 800×450 synthetic conveyor. On a different
frame size the ratios are scaled, so the counting line stays at the same
fraction of the width.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Geometry:
    """Pixel geometry for the frame currently being processed."""

    width: int
    height: int
    counting_line_x: int
    belt: tuple[int, int, int, int]
    static: tuple[int, int, int, int]
    min_area: float
    max_area: float
    match_gate_px: float
    count_margin_px: float
    stop_shift_px: float
    direction: str


@dataclass
class Config:
    """User settings. Absolute pixel overrides win over the default ratios."""

    line_ratio: float = 650 / 800
    belt_ratio: tuple[float, float, float, float] = (40 / 800, 120 / 450, 760 / 800, 340 / 450)
    static_ratio: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 100 / 450)

    counting_line_x: int | None = None
    belt_bounds: tuple[int, int, int, int] | None = None
    static_bounds: tuple[int, int, int, int] | None = None

    # Areas are specified at the reference resolution and scaled with the frame.
    reference_width: int = 800
    reference_height: int = 450
    min_area: float = 500.0
    max_area: float = 30000.0
    match_gate_px: float = 80.0
    max_missed_frames: int = 10
    count_margin_px: float = 12.0
    direction: str = "left_to_right"
    stop_shift_px: float = 0.40
    stop_confirm_frames: int = 3
    speed_alpha: float = 0.35

    pixels_per_meter: float | None = None
    max_width: int | None = None
    show_mask_inset: bool = True

    def __post_init__(self) -> None:
        if self.direction not in ("left_to_right", "right_to_left"):
            raise ValueError("direction must be 'left_to_right' or 'right_to_left'")
        if self.min_area <= 0 or self.max_area <= self.min_area:
            raise ValueError("object area limits must satisfy 0 < min_area < max_area")
        if self.pixels_per_meter is not None and self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be positive")
        if self.max_missed_frames < 0:
            raise ValueError("max_missed_frames cannot be negative")
        if not 0.0 < self.speed_alpha <= 1.0:
            raise ValueError("speed_alpha must be in (0, 1]")

    def resolve(self, width: int, height: int) -> Geometry:
        if width < 32 or height < 32:
            raise ValueError(f"frame is too small: {width}x{height}")

        scale_x = width / self.reference_width
        scale_y = height / self.reference_height
        line = self.counting_line_x
        if line is None:
            line = int(round(self.line_ratio * width))
        line = int(min(max(line, 1), width - 2))

        belt = self.belt_bounds
        if belt is None:
            belt = _scale_rect(self.belt_ratio, width, height)
        static = self.static_bounds
        if static is None:
            static = _scale_rect(self.static_ratio, width, height)

        return Geometry(
            width=width,
            height=height,
            counting_line_x=line,
            belt=_clamp_rect(belt, width, height, "belt"),
            static=_clamp_rect(static, width, height, "static reference"),
            min_area=self.min_area * scale_x * scale_y,
            max_area=self.max_area * scale_x * scale_y,
            match_gate_px=self.match_gate_px * scale_x,
            count_margin_px=self.count_margin_px * scale_x,
            stop_shift_px=self.stop_shift_px * scale_x,
            direction=self.direction,
        )


def _scale_rect(ratios: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = ratios
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def _clamp_rect(
    rect: tuple[int, int, int, int],
    width: int,
    height: int,
    name: str,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = rect
    x1 = int(min(max(x1, 0), width - 2))
    y1 = int(min(max(y1, 0), height - 2))
    x2 = int(min(max(x2, x1 + 1), width))
    y2 = int(min(max(y2, y1 + 1), height))
    if x2 - x1 < 16 or y2 - y1 < 16:
        raise ValueError(f"{name} region is too small after fitting it to the frame")
    return x1, y1, x2, y2
