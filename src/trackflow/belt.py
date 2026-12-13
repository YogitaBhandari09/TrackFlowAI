"""Estimate belt speed independently from the belt surface texture.

The belt is modelled as a global translation of its visible surface texture.
2D phase correlation finds that translation as the peak of the cross-power
spectrum between consecutive high-pass filtered patches:

    net_shift_x = belt_shift_x - camera_shift_x
    speed = net_shift_x / dt

`camera_shift_x` comes from a static background region outside the belt (when
that region contains enough texture) so small camera vibrations are not
reported as belt motion.

Why phase correlation instead of dense Farneback flow or Shi-Tomasi corners:
- On sparse or repeating belt stripes, flat gaps dominate dense optical flow
  and pull the median toward zero while the belt is moving.
- Straight stripes have strong 1D gradients (aperture problem) and produce very
  few corners for `goodFeaturesToTrack`.
- High-pass normalization before phase correlation suppresses smooth lighting
  gradients and global brightness shifts, and allows honest low-texture
  detection so a featureless belt reports `unavailable` rather than 0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from trackflow.config import Geometry


@dataclass
class BeltReading:
    """Result of one belt-motion estimation step."""

    speed_px_per_sec: float | None
    signed_px_per_sec: float | None
    status: str
    response: float
    shift_px: float | None
    texture: float
    reason: str = ""


class BeltSpeedEstimator:
    """Independent phase-correlation belt speed estimator."""

    def __init__(
        self,
        stop_shift_px: float = 0.35,
        stop_confirm_frames: int = 3,
        alpha: float = 0.35,
        texture_std_min: float = 2.0,
        response_min: float = 0.12,
    ) -> None:
        if stop_shift_px < 0:
            raise ValueError("stop_shift_px cannot be negative")
        if stop_confirm_frames < 1:
            raise ValueError("stop_confirm_frames must be at least 1")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.stop_shift_px = float(stop_shift_px)
        self.stop_confirm_frames = int(stop_confirm_frames)
        self.alpha = float(alpha)
        self.texture_std_min = float(texture_std_min)
        self.response_min = float(response_min)

        self._prev: np.ndarray | None = None
        self._prev_fg: np.ndarray | None = None
        self._prev_t: float | None = None
        self._smooth: float | None = None
        self._still_frames = 0
        self._repeat_frames = 0
        self._unavailable_frames = 0
        self._recent_speeds: deque[float] = deque(maxlen=10)
        self._windows: dict[tuple[int, int], np.ndarray] = {}

    def update(
        self,
        gray: np.ndarray,
        timestamp: float,
        geometry: Geometry,
        foreground: np.ndarray | None = None,
    ) -> BeltReading:
        """Estimate belt speed between the previous frame and `gray`."""
        if gray.ndim != 2:
            raise ValueError("belt estimator expects a grayscale frame")

        fg_mask = None
        if foreground is not None:
            if foreground.shape != gray.shape:
                raise ValueError("foreground mask shape must match grayscale frame")
            fg_mask = cv2.dilate(foreground, np.ones((9, 9), dtype=np.uint8)) > 0

        if self._prev is None or self._prev.shape != gray.shape:
            self._prev = gray.copy()
            self._prev_fg = None if fg_mask is None else fg_mask.copy()
            self._prev_t = timestamp
            self._smooth = None
            self._still_frames = 0
            self._repeat_frames = 0
            self._unavailable_frames = 0
            self._recent_speeds.clear()
            return BeltReading(None, None, "warming_up", 0.0, None, 0.0, "initial_frame")

        dt = timestamp - float(self._prev_t if self._prev_t is not None else timestamp)
        if dt <= 1e-6:
            self._prev = gray.copy()
            self._prev_fg = None if fg_mask is None else fg_mask.copy()
            self._prev_t = timestamp
            return BeltReading(None, None, "warming_up", 0.0, None, 0.0, "non_positive_dt")

        combined_fg: np.ndarray | None = None
        if fg_mask is not None and self._prev_fg is not None:
            combined_fg = fg_mask | self._prev_fg
        elif fg_mask is not None:
            combined_fg = fg_mask
        elif self._prev_fg is not None:
            combined_fg = self._prev_fg

        vertical = geometry.is_vertical
        measurement = _belt_shift(
            self._prev,
            gray,
            geometry.belt_roi,
            combined_fg,
            self.texture_std_min,
            self.response_min,
            self._windows,
            vertical=vertical,
        )

        static_shift = 0.0
        static_measurement = _region_shift(
            self._prev,
            gray,
            geometry.static,
            self.texture_std_min,
            self.response_min,
            self._windows,
            vertical=vertical,
        )
        if static_measurement is not None:
            static_shift = static_measurement[0]

        frame_diff = float(cv2.absdiff(gray, self._prev).mean())

        self._prev = gray.copy()
        self._prev_fg = None if fg_mask is None else fg_mask.copy()
        self._prev_t = timestamp

        shift_px, response, texture, reason = measurement
        if shift_px is None:
            self._unavailable_frames += 1
            if self._unavailable_frames >= 3:
                self._smooth = None
                self._recent_speeds.clear()
            self._still_frames = 0
            self._repeat_frames = 0
            return BeltReading(None, None, "unavailable", response, None, texture, reason)

        self._unavailable_frames = 0
        net_shift = shift_px - static_shift
        bx1, by1, bx2, by2 = geometry.belt_roi
        span_px = (by2 - by1) if vertical else (bx2 - bx1)
        max_step_px = max(28.0, 0.08 * span_px)
        if abs(net_shift) > max_step_px or (
            response < 0.35
            and self._smooth is not None
            and abs((net_shift / dt) - self._smooth) > 150.0
        ):
            self._unavailable_frames += 1
            return BeltReading(None, None, "unavailable", response, None, texture, "outlier_rejected")

        return self._finish(net_shift, dt, response, texture, frame_diff=frame_diff)

    def _finish(
        self,
        net_shift: float,
        dt: float,
        response: float,
        texture: float,
        frame_diff: float = 999.0,
    ) -> BeltReading:
        raw_signed = net_shift / dt
        # Hold state across brief 1-2 frame container repeats (e.g. screen-recorded feeds)
        # before counting them toward a genuine conveyor stop.
        if (
            abs(net_shift) <= self.stop_shift_px
            and frame_diff < 0.6
            and self._smooth is not None
            and abs(self._smooth) > 5.0
            and self._repeat_frames < 2
        ):
            self._repeat_frames += 1
            return BeltReading(
                speed_px_per_sec=abs(self._smooth),
                signed_px_per_sec=self._smooth,
                status="moving",
                response=response,
                shift_px=net_shift,
                texture=texture,
                reason="repeat_frame_hold",
            )

        self._repeat_frames = 0
        if abs(net_shift) <= self.stop_shift_px:
            self._still_frames += 1
        else:
            self._still_frames = 0

        if self._still_frames >= self.stop_confirm_frames:
            self._smooth = 0.0
            self._recent_speeds.append(0.0)
            return BeltReading(0.0, 0.0, "stopped", response, net_shift, texture)

        if self._smooth is None:
            self._smooth = raw_signed
        else:
            self._smooth = self.alpha * raw_signed + (1.0 - self.alpha) * self._smooth

        abs_smooth = abs(self._smooth)
        self._recent_speeds.append(abs_smooth)

        status = "moving"
        if abs(net_shift) <= self.stop_shift_px:
            status = "slowing"
        elif len(self._recent_speeds) >= 4:
            recent_peak = max(list(self._recent_speeds)[:-1])
            if recent_peak > 15.0 and abs_smooth < recent_peak * 0.85:
                status = "slowing"

        return BeltReading(
            speed_px_per_sec=abs_smooth,
            signed_px_per_sec=self._smooth,
            status=status,
            response=response,
            shift_px=net_shift,
            texture=texture,
        )


def _belt_shift(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rect: tuple[int, int, int, int],
    foreground: np.ndarray | None,
    texture_std_min: float,
    response_min: float,
    windows: dict[tuple[int, int], np.ndarray],
    vertical: bool = False,
) -> tuple[float | None, float, float, str]:
    x1, y1, x2, y2 = rect
    prev_raw = prev_gray[y1:y2, x1:x2]
    curr_raw = curr_gray[y1:y2, x1:x2]
    if prev_raw.size == 0 or prev_raw.shape[0] < 16 or prev_raw.shape[1] < 16:
        return None, 0.0, 0.0, "roi_too_small"

    prev_even = _even(prev_raw)
    curr_even = _even(curr_raw)
    eh, ew = prev_even.shape
    target_w, target_h = _axis_patch_size(ew, eh, vertical=vertical, cap_other=72)
    if (target_w, target_h) != (ew, eh):
        prev_patch = cv2.resize(prev_even, (target_w, target_h), interpolation=cv2.INTER_AREA)
        curr_patch = cv2.resize(curr_even, (target_w, target_h), interpolation=cv2.INTER_AREA)
        mask_patch = None
        if foreground is not None:
            fg_crop = foreground[y1 : y1 + eh, x1 : x1 + ew].astype(np.uint8)
            mask_patch = cv2.resize(fg_crop, (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        prev_patch = prev_even
        curr_patch = curr_even
        mask_patch = foreground[y1 : y1 + eh, x1 : x1 + ew] if foreground is not None else None

    h, w = prev_patch.shape
    if mask_patch is not None:
        unmasked_ratio = float(np.mean(~mask_patch))
        if unmasked_ratio < 0.20:
            return None, 0.0, 0.0, "occluded_belt"

    prev_hp, prev_tex = _highpass_texture(prev_patch, mask_patch)
    curr_hp, curr_tex = _highpass_texture(curr_patch, mask_patch)
    texture = min(prev_tex, curr_tex)
    if texture < texture_std_min:
        return None, 0.0, texture, "low_texture"

    hann = _get_hann(h, w, windows)
    (dx, dy), response = cv2.phaseCorrelate(prev_hp * hann, curr_hp * hann)
    shift = dy if vertical else dx
    response = float(response)
    if not np.isfinite(shift) or not np.isfinite(response) or response < response_min:
        return None, max(0.0, response) if np.isfinite(response) else 0.0, texture, "low_confidence"
    return float(shift), response, texture, ""


def _region_shift(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rect: tuple[int, int, int, int],
    texture_std_min: float,
    response_min: float,
    windows: dict[tuple[int, int], np.ndarray],
    vertical: bool = False,
) -> tuple[float, float, float] | None:
    x1, y1, x2, y2 = rect
    prev_raw = prev_gray[y1:y2, x1:x2]
    curr_raw = curr_gray[y1:y2, x1:x2]
    if prev_raw.size == 0 or prev_raw.shape[0] < 16 or prev_raw.shape[1] < 16:
        return None
    # Quick texture early-exit before high-pass + FFT on flat static regions.
    if float(np.std(prev_raw)) < texture_std_min * 0.5 and float(np.std(curr_raw)) < texture_std_min * 0.5:
        return None

    prev_even = _even(prev_raw)
    curr_even = _even(curr_raw)
    eh, ew = prev_even.shape
    target_w, target_h = _axis_patch_size(ew, eh, vertical=vertical, cap_other=48)
    if (target_w, target_h) != (ew, eh):
        prev_patch = cv2.resize(prev_even, (target_w, target_h), interpolation=cv2.INTER_AREA)
        curr_patch = cv2.resize(curr_even, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        prev_patch = prev_even
        curr_patch = curr_even

    prev_hp, prev_tex = _highpass_texture(prev_patch, None)
    curr_hp, curr_tex = _highpass_texture(curr_patch, None)
    if min(prev_tex, curr_tex) < texture_std_min:
        return None

    h, w = prev_patch.shape
    hann = _get_hann(h, w, windows)
    (dx, dy), response = cv2.phaseCorrelate(prev_hp * hann, curr_hp * hann)
    shift = dy if vertical else dx
    response = float(response)
    if not np.isfinite(shift) or not np.isfinite(response) or response < response_min:
        return None
    return float(shift), response, min(prev_tex, curr_tex)


def _axis_patch_size(
    ew: int,
    eh: int,
    vertical: bool,
    cap_other: int,
) -> tuple[int, int]:
    """Preserve full resolution along the belt travel axis while downsampling the cross-axis."""
    if vertical:
        dw = min(ew, cap_other) & ~1
        return (dw, eh) if (dw < ew and dw >= 16) else (ew, eh)
    dh = min(eh, cap_other) & ~1
    return (ew, dh) if (dh < eh and dh >= 16) else (ew, eh)


def _highpass_texture(
    patch: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Remove smooth illumination gradients and foreground masks, returning HP image & std."""
    work = patch.astype(np.float32)
    if mask is not None and np.any(mask):
        valid = ~mask
        fill = float(np.median(work[valid])) if np.any(valid) else 0.0
        work = work.copy()
        work[mask] = fill
    else:
        valid = None

    ksize = _odd_kernel(min(31, max(9, min(patch.shape) // 2)))
    low_freq = cv2.boxFilter(work, cv2.CV_32F, (ksize, ksize))
    hp = work - low_freq
    if mask is not None and np.any(mask):
        hp[mask] = 0.0
        texture = float(np.std(hp[valid])) if valid is not None and np.any(valid) else 0.0
    else:
        texture = float(np.std(hp))
    return hp, texture


def _get_hann(
    height: int,
    width: int,
    cache: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    key = (height, width)
    win = cache.get(key)
    if win is None:
        win = cv2.createHanningWindow((width, height), cv2.CV_32F)
        cache[key] = win
    return win


def _odd_kernel(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _even(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return image[: height - (height % 2), : width - (width % 2)]
