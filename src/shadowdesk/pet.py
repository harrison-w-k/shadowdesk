"""How Son moves on the PC desktop: he floats, drifting from spot to spot, and naps.

No windows or Qt here: positions go in, positions come out, so it all tests
offline. son_desktop.py draws him.

Coordinates are the desktop's logical pixels, y growing downwards. Son's
position is the middle of his ring. There is no gravity: he steers smoothly
towards wherever he wants to be, slows as he arrives, and glides to a stop when
he has nowhere to go. Thrown, he sails on and slows down by himself.
"""

import math
import random
from dataclasses import dataclass, field

Rect = tuple[float, float, float, float]  # left, top, right, bottom

DRIFT_SPEED = 85.0     # px/s: his cruising speed
STEER = 2.2            # per second: how quickly his velocity turns towards where he wants to go
GLIDE = 1.6            # per second: how quickly he slows with nowhere to go (or after a throw)
ARRIVE = 120.0         # px: he starts slowing this far from where he's going
MAX_THROW = 1400.0     # px/s: the fastest a throw can send him
EDGE = 60.0            # px: inside this far from the edge of his area he is eased back
EDGE_PUSH = 900.0      # px/s² away from the edge, so he never thuds into it
SLEEP_AFTER = 90.0     # s without anyone talking to him before he naps


@dataclass
class Body:
    """Where Son is and how fast he's drifting."""
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0

    def step(self, dt: float, area: Rect, target: tuple[float, float] | None = None) -> None:
        """Move by dt seconds towards target (or glide on without one), inside area."""
        al, at, ar, ab = area
        if target is not None:
            dx, dy = target[0] - self.x, target[1] - self.y
            dist = math.hypot(dx, dy)
            speed = DRIFT_SPEED * min(1.0, dist / ARRIVE)  # eases in to land on the spot
            want = (dx / dist * speed, dy / dist * speed) if dist > 0.5 else (0.0, 0.0)
            k = 1 - math.exp(-STEER * dt)
            self.vx += (want[0] - self.vx) * k
            self.vy += (want[1] - self.vy) * k
        else:
            k = math.exp(-GLIDE * dt)
            self.vx *= k
            self.vy *= k
        # a soft push back from the edges, then a hard stop at them
        for lo, hi, pos, axis in ((al, ar, self.x, "vx"), (at, ab, self.y, "vy")):
            if pos < lo + EDGE:
                setattr(self, axis, getattr(self, axis) + EDGE_PUSH * (1 - (pos - lo) / EDGE) * dt)
            elif pos > hi - EDGE:
                setattr(self, axis, getattr(self, axis) - EDGE_PUSH * (1 - (hi - pos) / EDGE) * dt)
        self.x += self.vx * dt
        self.y += self.vy * dt
        if not al <= self.x <= ar:
            self.x, self.vx = min(max(self.x, al), ar), -self.vx * 0.3
        if not at <= self.y <= ab:
            self.y, self.vy = min(max(self.y, at), ab), -self.vy * 0.3

    def throw(self, vx: float, vy: float) -> None:
        """Let go while moving: he sails on at that speed (up to a limit) and slows by himself."""
        speed = math.hypot(vx, vy)
        k = min(1.0, MAX_THROW / speed) if speed else 0.0
        self.vx, self.vy = vx * k, vy * k


@dataclass
class Brain:
    """What Son does when nobody is talking to him: hover, drift somewhere new, and eventually nap."""
    rng: random.Random = field(default_factory=random.Random)
    mood: str = "idle"      # idle, drift, sleep
    target: tuple[float, float] | None = None
    until: float = 0.0      # when the current mood ends
    quiet_since: float = 0.0

    def poke(self, now: float) -> None:
        """Someone talked to him or picked him up: wake up, hover where he is, start counting again."""
        self.mood, self.target, self.until, self.quiet_since = "idle", None, now + 2.0, now

    def think(self, now: float, body: Body, area: Rect) -> tuple[float, float] | None:
        """Pick what to do next. Returns where he wants to be (None: just hover). Call every frame."""
        if self.mood == "sleep":
            return None
        if self.mood == "drift" and self.target is not None:
            arrived = math.hypot(self.target[0] - body.x, self.target[1] - body.y) < 6
            if arrived or now >= self.until:
                self.mood, self.target, self.until = "idle", None, now + self.rng.uniform(2.0, 6.0)
            return self.target
        if now < self.until:
            return None
        if now - self.quiet_since > SLEEP_AFTER:
            self.mood = "sleep"
            return None
        self.mood, self.target = "drift", self._somewhere(body, area)
        self.until = now + 12.0  # gives up on a spot he can't reach (say the screen changed)
        return self.target

    def _somewhere(self, body: Body, area: Rect) -> tuple[float, float]:
        """A spot a comfortable drift away, clear of the area's edges."""
        al, at, ar, ab = area[0] + EDGE, area[1] + EDGE, area[2] - EDGE, area[3] - EDGE
        angle = self.rng.uniform(0, 2 * math.pi)
        reach = self.rng.uniform(150.0, 450.0)
        x = min(max(body.x + math.cos(angle) * reach, al), ar)
        y = min(max(body.y + math.sin(angle) * reach, at), ab)
        return x, y
