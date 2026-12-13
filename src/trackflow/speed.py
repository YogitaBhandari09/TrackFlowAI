"""Individual object speed calculation along the conveyor axis.

Speed is calculated strictly from real frame timestamps rather than assuming a
constant frame rate:

    v_k = (x_k - x_{k-1}) / (t_k - t_{k-1})

An exponential moving average (`smoothed_px_s`) dampens single-frame centroid
quantization jitter, while `average_px_s` accumulates total measured travel over
total elapsed time across valid observations (including across temporary
detection gaps).
"""

from __future__ import annotations

import math


class SpeedSeries:
    """Timestamped object speed tracker with EMA smoothing."""

    def __init__(self, alpha: float = 0.35, axis: str = "horizontal") -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if axis not in ("horizontal", "vertical", "euclidean"):
            raise ValueError("axis must be 'horizontal', 'vertical', or 'euclidean'")
        self.alpha = float(alpha)
        self.axis = axis
        self.prev_t: float | None = None
        self.prev_x: float | None = None
        self.prev_y: float | None = None
        self.instant: float | None = None
        self.smooth: float | None = None
        self.total_abs_dx = 0.0
        self.total_time = 0.0
        self.sample_count = 0

    def update(self, timestamp: float, x: float, y: float | None = None) -> None:
        """Record a measured object position at `timestamp` seconds."""
        if self.prev_t is not None and self.prev_x is not None:
            dt = timestamp - self.prev_t
            if dt > 1e-6:
                dx = x - self.prev_x
                dy = 0.0 if (y is None or self.prev_y is None) else (y - self.prev_y)
                if self.axis == "euclidean" and y is not None and self.prev_y is not None:
                    step = math.hypot(dx, dy)
                    signed = step / dt if dx >= 0 else -step / dt
                elif self.axis == "vertical":
                    step = math.hypot(dx, dy) if (y is not None and self.prev_y is not None) else abs(dx)
                    primary = dy if (y is not None and self.prev_y is not None) else dx
                    signed = step / dt if primary >= 0 else -step / dt
                else:
                    step = abs(dx)
                    signed = dx / dt
                self.instant = signed
                if self.smooth is None:
                    self.smooth = signed
                else:
                    self.smooth = self.alpha * signed + (1.0 - self.alpha) * self.smooth
                self.total_abs_dx += step
                self.total_time += dt
                self.sample_count += 1
        self.prev_t = timestamp
        self.prev_x = x
        self.prev_y = y

    @property
    def smoothed_px_s(self) -> float | None:
        if self.smooth is None:
            return None
        return abs(self.smooth)

    @property
    def average_px_s(self) -> float | None:
        if self.total_time <= 1e-6:
            return None
        return self.total_abs_dx / self.total_time

    @property
    def direction(self) -> str | None:
        if self.smooth is None:
            return None
        if self.axis == "vertical":
            return "down" if self.smooth >= 0 else "up"
        return "right" if self.smooth >= 0 else "left"
