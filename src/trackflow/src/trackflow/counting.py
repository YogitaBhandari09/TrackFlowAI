"""Count each tracked object once when it clearly passes the line.

The count is not the number of blobs in the frame. A track has to be seen on
the upstream side and then reach `margin` pixels past the line. That margin
is what ignores a centroid that jitters on the line itself.

Each object ID is counted at most once. If the same ID travels back across
the line, the reverse trip is recorded and the total is left unchanged.
"""

from __future__ import annotations


class LineCounter:
    def __init__(self, line_x: float, margin: float = 12.0, direction: str = "left_to_right") -> None:
        if direction not in ("left_to_right", "right_to_left"):
            raise ValueError("unsupported counting direction")
        if margin < 0:
            raise ValueError("margin cannot be negative")
        self.line_x = float(line_x)
        self.margin = float(margin)
        self.direction = direction
        self.total = 0
        self.reverse_events = 0
        self._states: dict[int, dict] = {}

    def update(self, object_id: int, x: float) -> str | None:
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
        if self.direction == "left_to_right":
            return previous < self.line_x <= current
        return previous > self.line_x >= current

    def _committed(self, current: float) -> bool:
        if self.direction == "left_to_right":
            return current >= self.line_x + self.margin
        return current <= self.line_x - self.margin

    def _retreated(self, current: float) -> bool:
        if self.direction == "left_to_right":
            return current < self.line_x
        return current > self.line_x

    def _reversed(self, previous: float, current: float) -> bool:
        if self.direction == "left_to_right":
            return previous >= self.line_x and current < self.line_x - self.margin
        return previous <= self.line_x and current > self.line_x + self.margin
