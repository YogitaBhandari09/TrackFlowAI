"""OpenCV real-time dashboard overlay for TrackFlowAI."""

from __future__ import annotations

import cv2
import numpy as np

from trackflow.calibration import Scale, format_speed
from trackflow.config import Config, Geometry
from trackflow.pipeline import FrameReport

_STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "moving": (80, 230, 110),
    "slowing": (40, 195, 255),
    "stopped": (65, 95, 255),
    "unavailable": (160, 160, 160),
    "warming_up": (190, 190, 190),
}


class DashboardRenderer:
    """Renders bounding boxes, IDs, speeds, counting line, and HUD telemetry."""

    def __init__(self) -> None:
        self._flash_frames = 0

    def render(
        self,
        frame: np.ndarray,
        report: FrameReport,
        geometry: Geometry,
        scale: Scale | None,
        config: Config,
    ) -> np.ndarray:
        canvas = frame.copy()
        height, width = canvas.shape[:2]

        if report.counted_ids_this_frame:
            self._flash_frames = 8
        elif self._flash_frames > 0:
            self._flash_frames -= 1

        if config.show_belt_roi:
            dx1, dy1, dx2, dy2 = geometry.belt
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), (120, 165, 180), 1)
            roi_label = (
                "Detection / belt-speed ROI"
                if geometry.belt_roi == geometry.belt
                else "Detection ROI"
            )
            cv2.putText(
                canvas,
                roi_label,
                (dx1 + 6, max(dy1 + 14, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (170, 210, 225),
                1,
                cv2.LINE_AA,
            )
            if geometry.belt_roi != geometry.belt:
                rx1, ry1, rx2, ry2 = geometry.belt_roi
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (130, 220, 180), 1)
                cv2.putText(
                    canvas,
                    "Belt-speed ROI",
                    (rx1 + 4, max(ry1 + 13, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (130, 220, 180),
                    1,
                    cv2.LINE_AA,
                )

        # Virtual counting line across the belt
        bx1, by1, bx2, by2 = geometry.belt
        line_color = (80, 255, 110) if self._flash_frames > 0 else (0, 220, 255)
        line_thickness = 3 if self._flash_frames > 0 else 2
        if geometry.is_vertical:
            ly = geometry.counting_line_y
            cv2.line(canvas, (bx1, ly), (bx2, ly), line_color, line_thickness)
            dir_arrow = "v" if geometry.direction == "top_to_bottom" else "^"
            cv2.putText(
                canvas,
                f"COUNT {dir_arrow}",
                (bx1 + 8, max(ly - 8, 92)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                line_color,
                1,
                cv2.LINE_AA,
            )
        else:
            lx = geometry.counting_line_x
            cv2.line(canvas, (lx, by1), (lx, by2), line_color, line_thickness)
            dir_arrow = "->" if geometry.direction == "left_to_right" else "<-"
            cv2.putText(
                canvas,
                f"COUNT {dir_arrow}",
                (max(8, lx - 48), max(by1 - 8, 92)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                line_color,
                1,
                cv2.LINE_AA,
            )

        # Tracked objects
        for track in report.tracks:
            if not track.confirmed and track.hits < config.min_track_hits:
                continue
            x, y, w, h = track.bbox
            cx = int(round(track.centroid_x))
            cy = int(round(track.centroid_y))

            if not track.measured:
                box_color = (0, 175, 255)  # coasting during occlusion
            elif track.counted:
                box_color = (90, 235, 120)
            else:
                box_color = (255, 215, 70)

            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)
            cv2.circle(canvas, (cx, cy), 4, box_color, -1)

            if config.show_trails and len(track.trail) >= 2:
                pts = np.asarray(track.trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], False, box_color, 1, cv2.LINE_AA)

            coast_tag = "*" if not track.measured else ""
            id_label = f"ID {track.object_id}{coast_tag}"
            _draw_label_pill(canvas, id_label, (x, max(y - 6, 95)), box_color, (15, 15, 15))

            spd = track.speed.smoothed_px_s
            if spd is None:
                speed_label = "measuring..." if track.fully_visible else "edge"
            else:
                speed_label = format_speed(
                    spd,
                    scale,
                    track.speed.smooth,
                    vertical=geometry.is_vertical,
                )
            _draw_label_pill(
                canvas,
                speed_label,
                (x, min(height - 8, y + h + 16)),
                (28, 30, 34),
                (245, 245, 245),
            )

        # Translucent top HUD banner
        hud_h = min(76, max(64, height // 6))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (width, hud_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)
        cv2.line(canvas, (0, hud_h), (width, hud_h), (75, 90, 110), 1)

        # Left block: prominent Total Count
        count_text = f"TOTAL COUNT: {report.total_count}"
        if report.reverse_events > 0:
            count_text += f"  (rev: {report.reverse_events})"
        cv2.putText(
            canvas,
            count_text,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (100, 255, 140),
            2,
            cv2.LINE_AA,
        )

        # Scale & Time line
        scale_text = (
            f"Scale: {scale.pixels_per_cm:.1f} px/cm ({scale.pixels_per_meter:.0f} px/m)"
            if scale is not None
            else "Scale: uncalibrated (px/s only)"
        )
        cv2.putText(
            canvas,
            f"{scale_text}  |  Time: {report.timestamp:.2f}s  |  Proc: {report.processing_fps:.1f} FPS",
            (14, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (210, 220, 230),
            1,
            cv2.LINE_AA,
        )

        # Right block: Belt Speed, Status & Confidence
        belt = report.belt
        status_label = belt.status.upper()
        status_color = _STATUS_COLORS.get(belt.status, (200, 200, 200))
        belt_speed_text = format_speed(
            belt.speed_px_per_sec,
            scale,
            belt.signed_px_per_sec,
            vertical=geometry.is_vertical,
        )
        belt_line = f"BELT: {belt_speed_text}  [{status_label}]"
        conf_line = (
            f"Conf: {belt.response:.2f} | Texture: {belt.texture:.1f}"
            if belt.speed_px_per_sec is not None
            else f"Belt signal: {belt.reason or belt.status} (tex={belt.texture:.1f})"
        )

        text_x = max(width // 2 - 40, 310)
        cv2.putText(
            canvas,
            belt_line,
            (text_x, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            conf_line,
            (text_x, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (200, 210, 220),
            1,
            cv2.LINE_AA,
        )

        # Optional foreground mask inset
        if config.show_mask_inset and width >= 400 and height >= 260:
            inset_w = min(150, width // 5)
            inset_h = int(round(inset_w * (height / width)))
            small_mask = cv2.resize(report.mask, (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
            inset_bgr = cv2.cvtColor(small_mask, cv2.COLOR_GRAY2BGR)
            x0 = width - inset_w - 10
            y0 = height - inset_h - 10
            canvas[y0 : y0 + inset_h, x0 : x0 + inset_w] = inset_bgr
            cv2.rectangle(canvas, (x0, y0), (x0 + inset_w, y0 + inset_h), (140, 160, 180), 1)
            cv2.putText(
                canvas,
                "MASK",
                (x0 + 4, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )

        return canvas


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.43
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    x = max(2, min(x, canvas.shape[1] - tw - 8))
    y = max(th + 6, min(y, canvas.shape[0] - baseline - 2))
    cv2.rectangle(canvas, (x - 2, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
    cv2.putText(canvas, text, (x + 1, y - 1), font, scale, fg_color, thickness, cv2.LINE_AA)
