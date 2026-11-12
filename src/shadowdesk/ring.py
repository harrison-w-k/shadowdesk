"""How Son's glowing ring looks from moment to moment, without drawing anything.

Son is a light blue ring of light. What he is doing (listening, thinking,
speaking...) sets targets for a few numbers (how bright the glow is, how big the
ring is, how fast it breathes), and every frame the numbers ease towards those
targets, so a change of state never jumps. Size moves on a spring, so it settles
with a small, soft overshoot. Phases (the breath, the thinking arc going round)
are added up over time rather than computed from the clock, so changing speed
never makes them skip.

The desktop Son (son_desktop.py) paints from these numbers. The wall's Son tile
(static/projector.html) has the same model in JavaScript; keep the two alike.
"""

import math
from dataclasses import dataclass

BLUE = (143, 211, 255)   # the shadow cursor's light blue: light enough that the camera never reads it as a hand
CORAL = (255, 180, 168)  # trouble, just as light

# What each state aims for. glow: brightness of the halo; scale: ring size;
# thick: line width; arc: the bright comet that circles while thinking;
# ripple: rings of light spreading out while listening; breathe/rate: how much
# and how fast (breaths per second) he swells; warn: 0 blue .. 1 coral.
LOOKS: dict[str, dict[str, float]] = {
    "idle":      dict(glow=.45, scale=1.00, thick=1.00, arc=0, ripple=0, breathe=.035, rate=.25, warn=0, talk=0),
    "listening": dict(glow=.95, scale=1.10, thick=1.15, arc=0, ripple=1, breathe=.030, rate=.80, warn=0, talk=0),
    "thinking":  dict(glow=.65, scale=.94, thick=.90, arc=1, ripple=0, breathe=.015, rate=.50, warn=0, talk=0),
    "speaking":  dict(glow=.80, scale=1.02, thick=1.10, arc=0, ripple=0, breathe=.000, rate=.00, warn=0, talk=1),
    "happy":     dict(glow=1.0, scale=1.06, thick=1.10, arc=0, ripple=0, breathe=.030, rate=.60, warn=0, talk=0),
    "error":     dict(glow=.60, scale=.97, thick=1.00, arc=0, ripple=0, breathe=.020, rate=.30, warn=1, talk=0),
    "sleep":     dict(glow=.18, scale=.90, thick=.80, arc=0, ripple=0, breathe=.040, rate=.12, warn=0, talk=0),
    "held":      dict(glow=.90, scale=1.08, thick=1.10, arc=0, ripple=0, breathe=.020, rate=.90, warn=0, talk=0),
}
EASE = 6.0               # per second: how quickly the eased numbers close the gap (about 0.4 s to settle)
SPRING, DAMP = 140.0, 13.0   # the size spring: stiff and a little bouncy
ORBIT = 1.0              # turns per second of the thinking arc at full speed


def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0)
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))


@dataclass
class Look:
    """The ring's eased numbers. Call step() once a frame, then read the fields."""
    state: str = "idle"
    glow: float = .45
    scale: float = 1.0
    scale_v: float = 0.0     # the size spring's speed
    thick: float = 1.0
    arc: float = 0.0
    ripple: float = 0.0
    breathe: float = .035
    rate: float = .25
    warn: float = 0.0
    talk: float = 0.0
    breath: float = 0.0      # radians, added up
    orbit: float = 0.0       # radians, added up
    ripple_t: float = 0.0    # seconds of rippling, added up
    pulse: float = 0.0       # a word was just spoken: 1, fading
    clock: float = 0.0

    def set(self, state: str) -> None:
        """Change what he is doing. Unknown states look idle."""
        state = state if state in LOOKS else "idle"
        if state != self.state and state in ("speaking", "happy", "listening"):
            self.scale_v += 1.2      # a soft pop as he comes alive
        if state == "error" and self.state != "error":
            self.scale_v -= 1.0
        self.state = state

    def word(self) -> None:
        """A word started: the ring gives a small throb."""
        self.pulse = 1.0

    def step(self, dt: float) -> None:
        dt = min(max(dt, 0.0), 0.1)  # a stalled frame never makes him leap
        self.clock += dt
        want = LOOKS[self.state]
        k = 1 - math.exp(-EASE * dt)
        for name in ("glow", "thick", "arc", "ripple", "breathe", "rate", "warn", "talk"):
            v = getattr(self, name)
            setattr(self, name, v + (want[name] - v) * k)
        # size on a spring: semi-implicit Euler is steady at frame rates from 20 to 240
        self.scale_v += (want["scale"] - self.scale) * SPRING * dt
        self.scale_v *= math.exp(-DAMP * dt)
        self.scale += self.scale_v * dt
        self.breath = (self.breath + dt * self.rate * 2 * math.pi) % (2 * math.pi)
        self.orbit = (self.orbit + dt * ORBIT * 2 * math.pi * (0.4 + 0.6 * self.arc)) % (2 * math.pi)
        if self.ripple > 0.01:
            self.ripple_t += dt
        self.pulse *= math.exp(-9.0 * dt)

    # ---- what to draw ----

    def voice(self) -> float:
        """0..1: how much he is 'talking' right now (words plus a speech-like wobble)."""
        t = self.clock
        wobble = .5 * math.sin(t * 11.0) + .3 * math.sin(t * 17.3 + 1.0) + .2 * math.sin(t * 6.1 + 2.0)
        return self.talk * (.30 + .45 * max(wobble, 0.0)) + .5 * self.pulse * max(self.talk, .3)

    def size(self) -> float:
        """Ring radius as a multiple of its resting radius."""
        return self.scale * (1 + self.breathe * math.sin(self.breath)) + .06 * self.voice()

    def width(self) -> float:
        """Ring line width as a multiple of its resting width."""
        return self.thick * (1 + .35 * self.voice())

    def brightness(self) -> float:
        """0..1: the halo's strength."""
        return min(1.0, self.glow * (1 + .25 * math.sin(self.breath)) + .3 * self.voice())

    def color(self) -> tuple[int, int, int]:
        return mix(BLUE, CORAL, self.warn)

    def ripples(self, period: float = 1.4) -> list[tuple[float, float]]:
        """Rings spreading out while listening: (how far out 0..1, opacity 0..1) each."""
        if self.ripple < 0.01:
            return []
        out = []
        for k in (0.0, 0.5):
            p = (self.ripple_t / period + k) % 1.0
            out.append((p, (1 - p) ** 1.5 * self.ripple))
        return out
