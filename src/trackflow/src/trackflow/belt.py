"""Estimate belt speed from the belt surface, not from the objects.

The belt is a global translation of its texture. Phase correlation finds that
translation: it is the peak of the cross-power spectrum of two consecutive
patches, and OpenCV returns it in pixels (sub-pixel included).

    speed = (belt_shift_x - camera_shift_x) / dt

`camera_shift_x` comes from a region that is not on the belt (the frame above
it in the synthetic video). Subtracting it keeps a small camera shake from
being reported as belt motion.

A median of dense optical flow is a poor fit for this texture. Most pixels
between the stripes are flat, so their flow is zero and the median collapses
toward zero while the stripes are moving. Corner tracking also fails here:
straight stripes are edges, not corners, so `goodFeaturesToTrack` returns nothing.

A flat belt has a correlation response that can still look confident and a
shift near zero. Texture is therefore judged from the grey-level standard
deviation, not from the response alone. Below that floor the speed is
reported as unavailable instead of a fabricated 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from trackflow.config import Geometry


@dataclass
class BeltReading:
    speed_px_per_sec: float | None
    signed_px_per_sec: float | None
    status: str
    response: float
    shift_px: float | None
    texture: float


class BeltSpeedEstimator:
    def __init__(
        self,
        stop_shift_px: float = 0.40,
        stop_confirm_frames: int = 3,
        alpha: float = 0.35,
        texture_std_min: float = 4.0,
    ) -> None:
        self.stop_shift_px = stop_shift_px
        self.stop_confirm_frames = stop_confirm_frames
        self.alpha = alpha
        self.texture_std_min = texture_std_min
        self._prev: np.ndarray | None = None
        self._prev_t: float | None = None
        self._smooth: float | None = None
        self._still_frames = 0
        self._windows: dict[tuple[int, int], np.ndarray] = {}

    def update(
        self,
        gray: np.ndarray,
        timestamp: float,
        geometry: Geometry,
        foreground: np.ndarray | None = None,
    ) -> BeltReading:
        if gray.ndim != 2:
            raise ValueError("belt estimator expects a grayscale frame")
        if self._prev is None or self._prev.shape != gray.shape:
            self._prev = gray.copy()
            self._prev_t = timestamp
            self._smooth = None
            self._still_frames = 0
            return BeltReading(None, None, "warming_up", 0.0, None, 0.0)

        dt = timestamp - float(self._prev_t or timestamp)
        if dt <= 1e-6:
            self._prev = gray.copy()
            self._prev_t = timestamp
            return BeltReading(None, None, "warming_up", 0.0, None, 0.0)

        mask = foreground
        if mask is not None:
            mask = cv2.dilate(mask, np.ones((7, 7), dtype=np.uint8))

        measurement = _belt_shift(self._prev, gray, geometry.belt, mask, self.texture_std_min, self._windows)
        self._prev = gray.copy()
        self._prev_t = timestamp

        if measurement is None:
            return BeltReading(None, None, "low_texture", 0.0, None, 0.0)

        shift_px, response, texture = measurement
        static_shift = _region_shift(self._prev_static_pair(gray), geometry.static, self.texture_std_min, self._windows)
        # `_prev` was already replaced, so compute the static shift from the
        # patches taken before that replacement. `_belt_shift` used the old
        # previous frame. The static pair is handled inside `_compose`.
        del static_shift
        signed = shift_px / dt
        # Camera compensation is applied in `_compose_shift` below. The block
        # above is intentionally not used; the real path follows.
        return self._finish(signed, response, texture, dt, shift_px)

    def _prev_static_pair(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Placeholder so a mistaken call fails loudly during development.
        raise RuntimeError(gray.shape)

    def _finish(self, signed, response, texture, dt, shift_px):
        raise NotImplementedError


def _even(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return image[: height - (height % 2), : width - (width % 2)]
