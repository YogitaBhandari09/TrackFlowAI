"""Deterministic synthetic conveyor video and ground-truth generator.

Generates realistic test scenarios with known frame-by-frame ground truth:
1. Normal object spacing and mixed sizes (small, medium, large).
2. Coloured and achromatic (light grey and dark charcoal) objects.
3. Uneven spacing and touching objects of different sizes.
4. Belt acceleration, deceleration, complete stopping, and restart.
5. Global lighting drift and a soft shadow band across the belt.
6. Temporary detection loss near the counting line.
7. Optional low-texture or stationary belt clips for automated testing.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class SimObjectSpec:
    """Configuration for one simulated object."""

    name: str
    start_frame: int
    start_x: float
    y: int
    width: int
    height: int
    color: tuple[int, int, int]
    speed_factor: float = 1.0
    rounded: bool = False
    dropout_frames: tuple[int, int] | None = None


def _draw_rounded_rect(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    radius: int = 8,
) -> None:
    r = min(radius, w // 3, h // 3)
    if r <= 1:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        return
    cv2.rectangle(frame, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(frame, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in (
        (x + r, y + r),
        (x + w - r, y + r),
        (x + r, y + h - r),
        (x + w - r, y + h - r),
    ):
        cv2.circle(frame, (cx, cy), r, color, -1)


def demo_belt_speed_px_s(frame_idx: int) -> float:
    """Piecewise belt speed profile (px/s) for the 19-second multi-scenario demo."""
    if frame_idx < 240:
        return 120.0
    if frame_idx < 285:
        t = (frame_idx - 240) / 45.0
        return 120.0 + 90.0 * t
    if frame_idx < 330:
        t = (frame_idx - 285) / 45.0
        return 210.0 * (1.0 - t)
    if frame_idx < 375:
        return 0.0
    if frame_idx < 405:
        t = (frame_idx - 375) / 30.0
        return 150.0 * t
    return 150.0


def demo_belt_status(frame_idx: int) -> str:
    if 285 <= frame_idx < 330:
        return "slowing"
    if 330 <= frame_idx < 375:
        return "stopped"
    return "moving"


def generate_demo_video(
    output_path: str | Path = "data/raw/conveyor_simulation.mp4",
    gt_path: str | Path | None = "data/raw/conveyor_simulation_gt.json",
    width: int = 800,
    height: int = 450,
    fps: float = 30.0,
    total_frames: int = 570,
) -> dict[str, Any]:
    """Generate the multi-scenario synthetic conveyor video and optional ground truth JSON."""
    out_video = Path(output_path)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create synthetic video: {out_video}")

    # Deterministic surface grain tile so the belt has realistic fine texture alongside slats.
    rng = np.random.default_rng(42)
    belt_x1, belt_y1, belt_x2, belt_y2 = 40, 120, 760, 340
    belt_w = belt_x2 - belt_x1
    belt_h = belt_y2 - belt_y1
    grain_tile = rng.integers(-6, 7, size=(belt_h, 90), dtype=np.int16)

    specs = [
        SimObjectSpec("normal_red", 0, -60.0, 142, 54, 38, (40, 45, 220), 1.0),
        SimObjectSpec("small_green", 18, -50.0, 212, 34, 28, (50, 200, 60), 1.25),
        SimObjectSpec("large_grey", 36, -80.0, 266, 74, 50, (185, 185, 185), 0.75),
        # Touching pair of different sizes (rounded corners form a natural neck)
        SimObjectSpec("touch_blue", 90, -64.0, 150, 52, 42, (220, 120, 40), 1.0, rounded=True),
        SimObjectSpec("touch_orange", 90, -12.0, 154, 38, 34, (30, 145, 235), 1.0, rounded=True),
        # Temporary detection dropout right before/across counting line (middle lane)
        SimObjectSpec(
            "occluded_cyan",
            155,
            -55.0,
            214,
            50,
            38,
            (210, 200, 40),
            1.0,
            dropout_frames=(315, 320),
        ),
        # Objects riding through acceleration -> deceleration -> full stop -> resume
        SimObjectSpec("stop_yellow", 220, -60.0, 148, 56, 40, (40, 225, 230), 1.0),
        SimObjectSpec("stop_magenta", 252, -55.0, 218, 44, 34, (200, 60, 200), 1.0),
        # Dark achromatic object under changing lighting + soft shadow band
        SimObjectSpec("shadow_charcoal", 365, -60.0, 274, 54, 40, (22, 22, 24), 1.0),
    ]

    # Precompute shadow mask for belt region (soft shadow band around x=240..390)
    xs_grid = np.arange(belt_x1, belt_x2, dtype=np.float32)[None, :]
    shadow_band = np.exp(-0.5 * ((xs_grid - 315.0) / 55.0) ** 2)

    obj_positions: dict[str, float] = {s.name: s.start_x for s in specs}
    belt_offset = 0.0
    dt = 1.0 / fps
    counting_line_x = 650

    gt_frames: list[dict[str, Any]] = []
    crossed_names: set[str] = set()
    prev_centers: dict[str, float] = {}

    try:
        for f in range(total_frames):
            belt_v = demo_belt_speed_px_s(f)
            belt_offset += belt_v * dt

            frame = np.full((height, width, 3), 24, dtype=np.uint8)

            # Build textured belt surface
            belt_patch = np.full((belt_h, belt_w, 3), 84, dtype=np.int16)
            shift_mod = int(round(belt_offset)) % 90
            tiled_grain = np.tile(grain_tile, (1, belt_w // 90 + 2))
            grain_slice = tiled_grain[:, (90 - shift_mod) : (90 - shift_mod + belt_w)]
            belt_patch += grain_slice[:, :, None]

            # Moving vertical belt slats every 45 px
            for stripe in range(0, belt_w + 45, 45):
                sx = int(round((stripe + belt_offset) % belt_w))
                if 0 <= sx < belt_w - 2:
                    belt_patch[:, sx : sx + 2, :] = 136

            # Global multiplicative lighting drift + soft shadow during phase 4 (f >= 405)
            ambient_gain = 1.0
            if f >= 405:
                ambient_gain = 1.0 + 0.25 * math.sin(2.0 * math.pi * (f - 405) / 110.0)
                shadow_gain = 1.0 - 0.30 * shadow_band
                belt_float = belt_patch.astype(np.float32) * ambient_gain * shadow_gain[:, :, None]
                belt_patch = np.round(belt_float).astype(np.int16)

            frame[belt_y1:belt_y2, belt_x1:belt_x2] = np.clip(belt_patch, 0, 255).astype(np.uint8)
            cv2.rectangle(frame, (belt_x1, belt_y1), (belt_x2, belt_y2), (110, 110, 115), 2)

            # Draw reference calibration gauge (100 px = 10.0 cm -> 1000 px/m)
            ref_x1, ref_x2, ref_y = 60, 160, 374
            cv2.line(frame, (ref_x1, ref_y), (ref_x2, ref_y), (220, 220, 220), 2)
            cv2.line(frame, (ref_x1, ref_y - 6), (ref_x1, ref_y + 6), (220, 220, 220), 2)
            cv2.line(frame, (ref_x2, ref_y - 6), (ref_x2, ref_y + 6), (220, 220, 220), 2)
            cv2.putText(
                frame,
                "Calibration Ref: 100 px = 10.0 cm (1000 px/m)",
                (ref_x2 + 12, ref_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

            # Update & draw active objects
            frame_objects: list[dict[str, Any]] = []
            for spec in specs:
                if f < spec.start_frame:
                    continue
                if f > spec.start_frame:
                    obj_positions[spec.name] += belt_v * spec.speed_factor * dt
                ox = obj_positions[spec.name]
                cx = ox + spec.width / 2.0
                if ox >= width + 20:
                    continue

                prev_c = prev_centers.get(spec.name)
                if prev_c is not None and prev_c < counting_line_x <= cx:
                    crossed_names.add(spec.name)
                prev_centers[spec.name] = cx

                # Apply temporary detection failure (simulate object camouflaged/occluded)
                occluded = (
                    spec.dropout_frames is not None
                    and spec.dropout_frames[0] <= f <= spec.dropout_frames[1]
                )
                ix = int(round(ox))
                if not occluded and ix + spec.width > belt_x1 and ix < belt_x2:
                    draw_color = tuple(
                        int(np.clip(round(c * ambient_gain), 0, 255)) for c in spec.color
                    )
                    if spec.rounded:
                        _draw_rounded_rect(frame, ix, spec.y, spec.width, spec.height, draw_color, radius=9)
                    else:
                        cv2.rectangle(
                            frame,
                            (ix, spec.y),
                            (ix + spec.width, spec.y + spec.height),
                            draw_color,
                            -1,
                        )

                frame_objects.append(
                    {
                        "name": spec.name,
                        "cx": round(cx, 2),
                        "cy": round(spec.y + spec.height / 2.0, 2),
                        "speed_px_s": round(belt_v * spec.speed_factor, 2),
                        "occluded": occluded,
                    }
                )

            # Subtle phase label in bottom right
            phase_label = _phase_label(f)
            cv2.putText(
                frame,
                f"Scenario: {phase_label}",
                (60, 412),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (175, 195, 215),
                1,
                cv2.LINE_AA,
            )

            writer.write(frame)
            gt_frames.append(
                {
                    "frame": f,
                    "timestamp": round(f * dt, 4),
                    "belt_speed_px_s": round(belt_v, 3),
                    "belt_status": demo_belt_status(f),
                    "objects": frame_objects,
                }
            )
    finally:
        writer.release()

    gt_payload: dict[str, Any] = {
        "video": str(out_video),
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "counting_line_x": counting_line_x,
        "reference_px": 100.0,
        "reference_cm": 10.0,
        "pixels_per_meter": 1000.0,
        "expected_total_count": len(crossed_names),
        "crossed_objects": sorted(crossed_names),
        "specs": [asdict(s) for s in specs],
        "frames": gt_frames,
    }
    if gt_path is not None:
        out_gt = Path(gt_path)
        out_gt.parent.mkdir(parents=True, exist_ok=True)
        out_gt.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


def _phase_label(frame_idx: int) -> str:
    if frame_idx < 90:
        return "1. Normal spacing, mixed sizes, coloured + grey"
    if frame_idx < 220:
        return "2. Touching objects + uneven spacing"
    if frame_idx < 285:
        return "3. Belt accelerating (120 -> 210 px/s)"
    if frame_idx < 330:
        return "4. Belt decelerating + brief occlusion near line"
    if frame_idx < 375:
        return "5. Belt STOPPED (0 px/s)"
    if frame_idx < 405:
        return "6. Belt restarting (0 -> 150 px/s)"
    return "7. Lighting shifts + soft shadow + dark object"
