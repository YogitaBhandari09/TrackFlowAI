"""Geometry and thresholds for one monitoring run.

Default pixel values match the 800x450 synthetic conveyor. On a different
frame size the ratios are scaled so the counting line and belt ROI stay at the
same relative positions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Geometry:
    """Pixel geometry for the frame currently being processed."""

    width: int
    height: int
    counting_line_x: int
    counting_line_y: int
    belt: tuple[int, int, int, int]
    belt_roi: tuple[int, int, int, int]
    static: tuple[int, int, int, int]
    min_area: float
    max_area: float
    stripe_median_kernel: int
    match_gate_px: float
    count_margin_px: float
    stop_shift_px: float
    direction: str

    @property
    def is_vertical(self) -> bool:
        """Whether conveyor motion runs vertically in image coordinates."""
        return self.direction in ("top_to_bottom", "bottom_to_top")

    @property
    def counting_line_pos(self) -> int:
        """Active counting line coordinate along the travel axis."""
        return self.counting_line_y if self.is_vertical else self.counting_line_x


@dataclass
class Config:
    """User settings. Absolute pixel overrides win over the default ratios."""

    line_ratio: float | None = None
    belt_ratio: tuple[float, float, float, float] = (40 / 800, 120 / 450, 760 / 800, 340 / 450)
    belt_roi_ratio: tuple[float, float, float, float] | None = None
    static_ratio: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 100 / 450)

    counting_line_x: int | None = None
    counting_line_y: int | None = None
    belt_bounds: tuple[int, int, int, int] | None = None
    belt_roi_bounds: tuple[int, int, int, int] | None = None
    static_bounds: tuple[int, int, int, int] | None = None

    # Areas are specified at the reference resolution and scaled with the frame.
    reference_width: int = 800
    reference_height: int = 450
    min_area: float = 350.0
    max_area: float = 45000.0
    stripe_median_kernel: int = 7
    match_gate_px: float = 80.0
    max_missed_frames: int = 12
    min_track_hits: int = 2
    count_margin_px: float = 12.0
    direction: str = "left_to_right"
    stop_shift_px: float = 0.35
    stop_confirm_frames: int = 3
    speed_alpha: float = 0.35
    belt_texture_std_min: float = 2.0
    belt_response_min: float = 0.08

    pixels_per_meter: float | None = None
    reference_px: float | None = None
    reference_cm: float | None = None
    calibration_file: str | None = None
    max_width: int | None = None
    show_mask_inset: bool = True
    show_belt_roi: bool = True
    show_trails: bool = True

    def __post_init__(self) -> None:
        if self.direction not in ("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"):
            raise ValueError(
                "direction must be 'left_to_right', 'right_to_left', 'top_to_bottom', or 'bottom_to_top'"
            )
        if self.min_area <= 0 or self.max_area <= self.min_area:
            raise ValueError("object area limits must satisfy 0 < min_area < max_area")
        if self.stripe_median_kernel not in (5, 7):
            raise ValueError("stripe_median_kernel must be 5 or 7")
        if self.line_ratio is not None and not 0.0 < self.line_ratio < 1.0:
            raise ValueError("line_ratio must be between 0 and 1")
        if self.pixels_per_meter is not None and self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be positive")
        if (self.reference_px is None) != (self.reference_cm is None):
            raise ValueError("reference_px and reference_cm must be provided together")
        if self.reference_px is not None and self.reference_px <= 0:
            raise ValueError("reference_px must be positive")
        if self.reference_cm is not None and self.reference_cm <= 0:
            raise ValueError("reference_cm must be positive")
        if self.max_missed_frames < 0:
            raise ValueError("max_missed_frames cannot be negative")
        if self.min_track_hits < 1:
            raise ValueError("min_track_hits must be at least 1")
        if not 0.0 < self.speed_alpha <= 1.0:
            raise ValueError("speed_alpha must be in (0, 1]")
        if self.belt_texture_std_min <= 0:
            raise ValueError("belt_texture_std_min must be positive")
        if not 0.0 < self.belt_response_min <= 1.0:
            raise ValueError("belt_response_min must be in (0, 1]")

    def resolve(self, width: int, height: int) -> Geometry:
        """Scale relative geometry ratios to concrete pixel coordinates."""
        if width < 32 or height < 32:
            raise ValueError(f"frame is too small: {width}x{height}")

        is_vert = self.direction in ("top_to_bottom", "bottom_to_top")
        scale_x = width / self.reference_width
        scale_y = height / self.reference_height
        axis_scale = scale_y if is_vert else scale_x

        belt = self.belt_bounds
        if belt is None:
            belt = _scale_rect(self.belt_ratio, width, height)
        clamped_belt = _clamp_rect(belt, width, height, "belt")

        if self.belt_roi_bounds is not None:
            belt_roi = self.belt_roi_bounds
        elif self.belt_roi_ratio is not None:
            belt_roi = _scale_rect(self.belt_roi_ratio, width, height)
        else:
            belt_roi = clamped_belt
        clamped_belt_roi = _clamp_rect(belt_roi, width, height, "belt ROI")

        static = self.static_bounds
        if static is None:
            static = _scale_rect(self.static_ratio, width, height)

        if is_vert:
            line_x = int(round(self.counting_line_x if self.counting_line_x is not None else width / 2))
            if self.counting_line_y is not None:
                line_y = int(self.counting_line_y)
            elif self.line_ratio is not None:
                line_y = int(round(self.line_ratio * height))
            else:
                position = 0.75 if self.direction == "top_to_bottom" else 0.25
                line_y = int(round(clamped_belt[1] + position * (clamped_belt[3] - clamped_belt[1])))
        else:
            if self.counting_line_x is not None:
                line_x = int(self.counting_line_x)
            elif self.line_ratio is not None:
                line_x = int(round(self.line_ratio * width))
            else:
                default_position = (650 / 800 - 40 / 800) / (760 / 800 - 40 / 800)
                position = (
                    default_position
                    if self.direction == "left_to_right"
                    else 1.0 - default_position
                )
                line_x = int(round(clamped_belt[0] + position * (clamped_belt[2] - clamped_belt[0])))
            line_y = int(round(self.counting_line_y if self.counting_line_y is not None else height / 2))

        line_x = int(min(max(line_x, 1), width - 2))
        line_y = int(min(max(line_y, 1), height - 2))
        line_position = line_y if is_vert else line_x
        roi_start, roi_end = (
            (clamped_belt[1], clamped_belt[3])
            if is_vert
            else (clamped_belt[0], clamped_belt[2])
        )
        if not roi_start <= line_position < roi_end:
            axis = "height" if is_vert else "width"
            raise ValueError(f"counting line must be inside the detection ROI along the frame {axis}")
        downstream_room = (
            roi_end - 1 - line_position
            if self.direction in ("left_to_right", "top_to_bottom")
            else line_position - roi_start
        )
        count_margin_px = self.count_margin_px * axis_scale
        if downstream_room < count_margin_px:
            raise ValueError("counting line must leave room for the count margin before the detection ROI ends")

        return Geometry(
            width=width,
            height=height,
            counting_line_x=line_x,
            counting_line_y=line_y,
            belt=clamped_belt,
            belt_roi=clamped_belt_roi,
            static=_clamp_rect(static, width, height, "static reference"),
            min_area=self.min_area * scale_x * scale_y,
            max_area=self.max_area * scale_x * scale_y,
            stripe_median_kernel=self.stripe_median_kernel,
            match_gate_px=self.match_gate_px * 0.5 * (scale_x + scale_y),
            count_margin_px=count_margin_px,
            stop_shift_px=self.stop_shift_px * axis_scale,
            direction=self.direction,
        )


def _scale_rect(
    ratios: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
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
