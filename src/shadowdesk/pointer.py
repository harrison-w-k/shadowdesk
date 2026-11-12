"""Pointer state in projector pixels, what it touches, and pinch-to-click.

The simulated pointer (the mouse on the projector page) and the shadow pointer
(one per hand) produce PointerEvents. PinchClick turns a hand's pinch into a
left button; ZoneTrigger decides when resting on an element fires it.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PointerEvent:
    """A pointer position in projector pixels. x and y are None when hidden.

    `source` is "sim" (the mouse) or "shadow" / "shadow2" (first and second
    hand). `pressed` is the left button: a held pinch, or the mouse button.
    """

    x: float | None
    y: float | None
    visible: bool
    source: str
    pressed: bool = False
    gesture: str | None = None
    hand: str | None = None  # "left" / "right" when the shadow shows it

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "type": "pointer",
            "x": self.x,
            "y": self.y,
            "visible": self.visible,
            "source": self.source,
            "pressed": self.pressed,
        }
        if self.gesture is not None:
            msg["gesture"] = self.gesture
        if self.hand is not None:
            msg["hand"] = self.hand
        return msg


def parse_sim_pointer(msg: dict[str, Any], width: int, height: int) -> PointerEvent:
    """Validate a `sim_pointer` message from a page and clamp it to the projector.

    Raises ValueError on a malformed message instead of guessing.
    """
    if msg.get("type") != "sim_pointer":
        raise ValueError(f"expected type 'sim_pointer', got {msg.get('type')!r}")

    visible = msg.get("visible", True)
    if not isinstance(visible, bool):
        raise ValueError("'visible' must be a boolean")
    pressed = msg.get("pressed", False)
    if not isinstance(pressed, bool):
        raise ValueError("'pressed' must be a boolean")
    if not visible:
        return PointerEvent(x=None, y=None, visible=False, source="sim")

    coords = []
    for key in ("x", "y"):
        value = msg.get(key)
        # bool is an int subclass; reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'{key}' must be a number, got {value!r}")
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"'{key}' must be finite")
        coords.append(float(value))

    x = min(max(coords[0], 0.0), float(width))
    y = min(max(coords[1], 0.0), float(height))
    return PointerEvent(x=x, y=y, visible=True, source="sim", pressed=pressed)


Point = tuple[float, float]


class PinchClick:
    """Turns one hand's fingertip and pinch observations into a left button.

    - Press: a pinch is seen in `press_frames` frames in a row. Closing the
      fingers moves the hand, so the press lands where the pointer was
      `lookback` seconds earlier, not where the pinch finished.
    - Hold: while pinched the pointer follows the pinch's movement (drag).
    - Release: no pinch for `release_frames` frames; the release lands where
      the drag was, and the pointer then eases back onto the fingertip over
      `settle` seconds instead of jumping.

    All positions are projector pixels.
    """

    def __init__(self, press_frames: int = 2, release_frames: int = 3,
                 lookback: float = 0.2, settle: float = 0.25) -> None:
        self.press_frames = press_frames
        self.release_frames = release_frames
        self.lookback = lookback
        self.settle = settle
        self.reset()

    def reset(self) -> None:
        self.pressed = False
        self._seen = 0
        self._misses = 0
        self._pos: Point | None = None
        self._press_pos: Point | None = None
        self._anchor: Point | None = None
        self._offset: Point = (0.0, 0.0)
        self._offset_t = 0.0
        self._history: deque[tuple[float, Point]] = deque()

    def _position_at(self, t: float) -> Point | None:
        before = [p for ts, p in self._history if ts <= t]
        if before:
            return before[-1]
        return self._history[0][1] if self._history else None

    def _offset_now(self, t: float) -> Point:
        k = max(0.0, 1.0 - (t - self._offset_t) / self.settle) if self.settle > 0 else 0.0
        return self._offset[0] * k, self._offset[1] * k

    def update(self, t: float, tip: Point | None, pinch: Point | None) -> tuple[Point | None, bool]:
        """One frame in; the pointer position (None = hidden) and button state out."""
        if self.pressed:
            if pinch is not None:
                self._misses = 0
                self._pos = (self._press_pos[0] + pinch[0] - self._anchor[0],
                             self._press_pos[1] + pinch[1] - self._anchor[1])
            else:
                self._misses += 1
                if self._misses >= self.release_frames:
                    self.pressed = False
                    self._seen = 0
                    if tip is not None:
                        self._offset = (self._pos[0] - tip[0], self._pos[1] - tip[1])
                        self._offset_t = t
                    self._record(t)
                    return self._pos, False
        else:
            self._seen = self._seen + 1 if pinch is not None else 0
            if self._seen >= self.press_frames:
                self.pressed = True
                self._misses = 0
                self._press_pos = self._position_at(t - self.lookback) or pinch
                self._anchor = pinch
                self._pos = self._press_pos
            elif tip is None and pinch is None:
                self._pos = None
                self._history.clear()
                return None, False
            else:
                base = tip if tip is not None else pinch
                dx, dy = self._offset_now(t)
                self._pos = (base[0] + dx, base[1] + dy)
        self._record(t)
        return self._pos, self.pressed

    def _record(self, t: float) -> None:
        self._history.append((t, self._pos))
        while self._history and t - self._history[0][0] > 1.0:
            self._history.popleft()


class ZoneTrigger:
    """Decides when a pointer touching an element fires it.

    - The pointer must stay on an element for `hold` seconds before it fires,
      so a hand sweeping across the desk doesn't press everything it passes.
    - It fires once per touch; move off and back on to fire again. Elements
      with `repeat` keep firing every `repeat` seconds while held (volume).
    - Leaving needs the pointer `margin` pixels outside the element, so
      jitter at an edge doesn't count as a new touch.

    Returns events: ("enter", zone), ("leave", zone), ("fire", zone).
    """

    def __init__(self, hold: float = 0.25, margin: float = 12.0) -> None:
        self.hold = hold
        self.margin = margin
        self.zones: list[Any] = []
        self.reset()

    def reset(self) -> None:
        self.current: Any = None
        self._entered = 0.0
        self._last_fire: float | None = None

    def set_zones(self, zones: list[Any], hold: float | None = None) -> list[tuple[str, Any]]:
        """New layout. Returns a leave event if the current element went away."""
        events = []
        if self.current is not None and all(z.id != self.current.id for z in zones):
            events.append(("leave", self.current))
            self.reset()
        elif self.current is not None:
            self.current = next(z for z in zones if z.id == self.current.id)
        self.zones = zones
        if hold is not None:
            self.hold = hold
        return events

    def _hit(self, x: float, y: float) -> Any:
        if self.current is not None and self.current.contains(x, y, self.margin):
            return self.current
        for zone in reversed(self.zones):  # last drawn is on top
            if zone.contains(x, y):
                # The move grip in the corner is for picking the element up, not pressing it.
                return None if zone.in_grip(x, y) else zone
        return None

    def mark_fired(self, zone: Any, t: float) -> None:
        """The element was pressed another way (a pinch): don't fire it again on this touch."""
        if self.current is not None and self.current.id == zone.id:
            self._last_fire = t

    def update(self, t: float, x: float | None, y: float | None, visible: bool = True) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        hit = self._hit(x, y) if visible and x is not None and y is not None else None
        if hit is not self.current:
            if self.current is not None:
                events.append(("leave", self.current))
            self.current = hit
            self._entered = t
            self._last_fire = None
            if hit is not None:
                events.append(("enter", hit))
        if self.current is not None:
            if self._last_fire is None:
                if t - self._entered >= self.hold:
                    events.append(("fire", self.current))
                    self._last_fire = t
            elif self.current.repeat and t - self._last_fire >= self.current.repeat:
                events.append(("fire", self.current))
                self._last_fire = t
        return events
