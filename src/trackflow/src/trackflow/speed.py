"""Object speed along the belt.

The belt in this project runs horizontally, so the speed that matters is the
horizontal speed. Vertical jitter in the centroid is not motion along the belt.

    v_k = (x_k - x_{k-1}) / (t_k - t_{k-1})

`v_k` is the instantaneous speed. A smoothed value is an exponential average
of those samples, which is what the display treats as the current speed.
The average speed is the path length divided by the time those samples cover:

    v_avg = sum(|dx|) / sum(dt)

Timestamps are seconds. The result is pixels per second until a Scale is applied.
"""

from __future__ import annotations


class SpeedSeries:
    def __init__(self, alpha: float = 0.35) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.prev_t: float | None = None
        self.prev_x: float | None = None
        self.instant: float | None = None
        self.smooth: float | None = None
        self.total_abs_dx = 0.0
        self.total_time = 0.0

    def update(self, timestamp: float, x: float) -> None:
        if self.prev_t is not None and self.prev_x is not None:
            dt = timestamp - self.prev_t
            if dt > 1e-6:
                signed = (x - self.prev_x) / dt
                self.instant = signed
                if self.smooth is None:
                    self.smooth = signed
                else:
                    self.smooth = self.alpha * signed + (1.0 - self.alpha) * self.smooth
                self.total_abs_dx += abs(x - self.prev_x)
                self.total_time += dt
        self.prev_t = timestamp
        self.prev_x = x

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
        return "right" if self.smooth >= 0 else "left"
