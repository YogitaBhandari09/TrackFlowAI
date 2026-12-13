"""Count confirmed tracks once when their centroid crosses the direction-aware line.

A track must first appear upstream. A crossing is confirmed after the track
reaches `margin` pixels downstream or remains downstream for two updates,
whichever comes first. This limits line jitter without losing tracks that
disappear shortly after crossing.

Each object ID is counted at most once. Reverse crossings after a forward count
are recorded in `reverse_events` without altering `total`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _CrossingState:
    last_x: float
    confirmed_seen: bool = False
    pending: bool = False
    counted: bool = False
    downstream_samples: int = 0
    candidates: int = 0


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
        self.candidate_crossings = 0
        self.rejected_crossings = 0
        self.rejection_reasons: dict[str, int] = {}
        self._states: dict[int, _CrossingState] = {}

    def update(self, object_id: int, x: float, confirmed: bool = True) -> str | None:
        """Update line-crossing state for `object_id` at centroid position `x`."""
        object_id = int(object_id)
        x = float(x)
        state = self._states.get(object_id)
        if state is None:
            self._states[object_id] = _CrossingState(
                last_x=x,
                confirmed_seen=confirmed,
            )
            return None

        state.confirmed_seen = state.confirmed_seen or confirmed
        last_x = state.last_x
        event = None
        if not state.counted:
            if self._crossed_forward(last_x, x) and not state.pending:
                state.pending = True
                state.downstream_samples = 0
                state.candidates += 1
                self.candidate_crossings += 1

            if state.pending and self._retreated(x):
                self._reject(state, "retreated_before_confirmation")
                event = "rejected"
            elif state.pending:
                if self._is_downstream(x):
                    state.downstream_samples += 1
                else:
                    state.downstream_samples = 0
                if confirmed and (
                    self._committed(x) or state.downstream_samples >= 2
                ):
                    self.total += 1
                    state.counted = True
                    state.pending = False
                    event = "counted"
        elif self._reversed(last_x, x):
            self.reverse_events += 1
            event = "reversed"

        state.last_x = x
        return event

    def is_counted(self, object_id: int) -> bool:
        state = self._states.get(int(object_id))
        return bool(state and state.counted)

    def reject_pending(self, object_id: int, reason: str) -> bool:
        """Record a candidate that could not be confirmed before its track ended."""
        state = self._states.get(int(object_id))
        if state is None or not state.pending or state.counted:
            return False
        self._reject(state, reason)
        return True

    @property
    def pending_crossings(self) -> int:
        return sum(state.pending for state in self._states.values())

    @property
    def tracks_without_crossing(self) -> int:
        return sum(
            state.confirmed_seen and state.candidates == 0
            for state in self._states.values()
        )

    @property
    def unique_track_ids_seen(self) -> int:
        return len(self._states)

    @property
    def unique_confirmed_track_ids_seen(self) -> int:
        return sum(state.confirmed_seen for state in self._states.values())

    def _reject(self, state: _CrossingState, reason: str) -> None:
        state.pending = False
        state.downstream_samples = 0
        self.rejected_crossings += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1

    def _is_downstream(self, position: float) -> bool:
        if self._positive_forward:
            return position > self.line_pos
        return position < self.line_pos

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
