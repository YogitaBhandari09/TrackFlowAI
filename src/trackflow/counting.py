"""Count each tracked object once when its centroid clearly crosses the line.

A track must appear on the upstream side of `line_x` and advance at least
`margin` pixels past the line before incrementing `total`. That hysteresis
prevents duplicate counts from centroid flicker right on the line.

Each object ID is counted at most once. Reverse crossings after a forward count
are recorded in `reverse_events` without altering `total`.
"""

from __future__ import annotations


class LineCounter:
    """Virtual line counter with hysteresis and reverse-crossing detection."""

    def __init__(
        self,
        line_x: float,
        margin: float = 12.0,
        direction: str = "left_to_right",
    ) -> None:
        if direction not in ("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"):
            raise ValueError("unsupported counting direction")
        if margin < 0:
            raise ValueError("margin cannot be negative")
        self.line_x = float(line_x)
        self.line_pos = float(line_x)
        self.margin = float(margin)
        self.direction = direction
        self._positive_forward = direction in ("left_to_right", "top_to_bottom")
        self.total = 0
        self.reverse_events = 0
        self._states: dict[int, dict] = {}

    def update(self, object_id: int, x: float, confirmed: bool = True) -> str | None:
        """Update line-crossing state for `object_id` at centroid position `x`."""
        object_id = int(object_id)
        x = float(x)
        state = self._states.get(object_id)
        if state is None:
            self._states[object_id] = {"last_x": x, "pending": False, "counted": False}
            return None

        last_x = state["last_x"]
        event = None
        if not state["counted"]:
            if self._crossed_forward(last_x, x):
                state["pending"] = True
            if state["pending"] and self._committed(x):
                if confirmed:
                    self.total += 1
                    state["counted"] = True
                    state["pending"] = False
                    event = "counted"
            elif state["pending"] and self._retreated(x):
                state["pending"] = False
        elif self._reversed(last_x, x):
            self.reverse_events += 1
            event = "reversed"

        state["last_x"] = x
        return event

    def is_counted(self, object_id: int) -> bool:
        state = self._states.get(int(object_id))
        return bool(state and state["counted"])

    def _crossed_forward(self, previous: float, current: float) -> bool:
        if self._positive_forward:
            return previous < self.line_pos <= current
        return previous > self.line_pos >= current

    def _committed(self, current: float) -> bool:
        if self._positive_forward:
            return current >= self.line_pos + self.margin
        return current <= self.line_pos - self.margin

    def _retreated(self, current: float) -> bool:
        if self._positive_forward:
            return current < self.line_pos
        return current > self.line_pos

    def _reversed(self, previous: float, current: float) -> bool:
        if self._positive_forward:
            return previous >= self.line_pos and current < self.line_pos - self.margin
        return previous <= self.line_pos and current > self.line_pos + self.margin
