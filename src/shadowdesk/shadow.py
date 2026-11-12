"""Shadow detection on frames already warped into projector space.

Each frame is compared with how the desk is expected to look: a reference
photo of the lit desk (when ShadowDesk's own page is projected), or a
prediction from what the projector is displaying (when applications are).
A shadow blocks the projector's light, so the fraction of the expected
projector light that still arrives is small:

    r(x, y) = (I_now - I_black) / (I_expected - I_black)    shadow if r < threshold

I_black is the desk lit only by the room (zero when there's no light model).

Each shadow shape is then split into palm and fingers: opening the shape with
a disc wider than a finger erases the fingers and keeps palm, arm, head and
body. What was erased and sticks out past the palm is a finger. Shapes with no
fingers (a head, a shoulder) are ignored. The fingertip followed is the index
finger (named below); if none can be told apart, the finger reaching farthest
from the edge the shadow enters from.

Each hand also gets a 2-D skeleton: wrist, palm, and per finger the base
knuckle, two middle joints and the tip. The thumb is the finger that splays
furthest from the hand's direction and starts nearest the wrist; the other
fingers are named outward from it, and the thumb's side tells a left hand from
a right one. A C (thumb and fingers curved round an open space, held sideways) is
recognised from the hollow in the shadow's outline and followed at its middle. A pinch is thumb and finger touching to close a ring that the
projector shines through: a hole in the shadow bordered mostly by finger.

Every function here takes arrays and returns data; nothing touches a camera.
"""

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

EDGES = ("left", "right", "top", "bottom")


@dataclass
class ShadowSettings:
    threshold: float = 0.6         # ratio below which a pixel counts as shadow
    min_area: float = 0.002        # smallest shape, as a fraction of the frame area
    min_light: float = 25.0        # spots getting less projector light than this can't show a shadow
    kernel: int = 5                # mask clean-up, pixels at detection resolution
    finger_width: float = 40.0     # typical finger shadow width, projector pixels
    ignore_hand: bool = False      # drop pixels whose colour changed (the real hand, not its shadow)
    chroma_tolerance: float = 0.08 # how much colour change counts as "the real hand"
    max_hands: int = 1             # how many hands to follow at once (1: the other hand is ignored)
    max_shadow_ratio: float = 0.45 # apps mode: a real shadow is deeper than this (typical light left)


@dataclass
class FingerSkeleton:
    tip: tuple[float, float]
    dip: tuple[float, float]
    pip: tuple[float, float]
    mcp: tuple[float, float]
    length: float
    label: str | None = None

    @property
    def joints(self) -> list[tuple[float, float]]:
        return [self.mcp, self.pip, self.dip, self.tip]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tip": (round(self.tip[0], 1), round(self.tip[1], 1)),
            "dip": (round(self.dip[0], 1), round(self.dip[1], 1)),
            "pip": (round(self.pip[0], 1), round(self.pip[1], 1)),
            "mcp": (round(self.mcp[0], 1), round(self.mcp[1], 1)),
            "length": round(self.length, 1),
            "label": self.label,
            "joints": [(round(x, 1), round(y, 1)) for x, y in [self.mcp, self.pip, self.dip, self.tip]],
        }


@dataclass
class HandSkeleton:
    wrist: tuple[float, float]
    palm: tuple[float, float]
    palm_radius: float
    fingers: list[FingerSkeleton]
    gesture: str = "unknown"
    pinch: bool = False
    pinch_point: tuple[float, float] | None = None
    side: str | None = None  # "left" or "right" hand, when the thumb shows it

    @property
    def bones(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        b: list[tuple[tuple[float, float], tuple[float, float]]] = [(self.wrist, self.palm)]
        for f in self.fingers:
            b.append((self.palm, f.mcp))
            b.append((f.mcp, f.pip))
            b.append((f.pip, f.dip))
            b.append((f.dip, f.tip))
        return b

    def to_dict(self) -> dict[str, Any]:
        return {
            "wrist": (round(self.wrist[0], 1), round(self.wrist[1], 1)),
            "palm": (round(self.palm[0], 1), round(self.palm[1], 1)),
            "palm_radius": round(self.palm_radius, 1),
            "gesture": self.gesture,
            "pinch": self.pinch,
            "pinch_point": (round(self.pinch_point[0], 1), round(self.pinch_point[1], 1)) if self.pinch_point else None,
            "side": self.side,
            "fingers": [f.to_dict() for f in self.fingers],
            "bones": [[(round(x1, 1), round(y1, 1)), (round(x2, 1), round(y2, 1))] for (x1, y1), (x2, y2) in self.bones],
        }


@dataclass
class Hand:
    tip: tuple[float, float]             # fingertip reaching farthest into the desk
    edge: str
    area: float
    contour: np.ndarray = field(repr=False)
    finger_mask: np.ndarray = field(repr=False)
    skeleton: HandSkeleton | None = None


@dataclass
class Detection:
    tip: tuple[float, float] | None      # fingertip, frame pixels
    edge: str | None                     # edge the shadow enters from
    area: float                          # hand shape area, frame pixels
    mask: np.ndarray                     # cleaned shadow mask (uint8, 0/255)
    contour: np.ndarray | None = field(default=None, repr=False)
    ignored: int = 0                     # shapes without fingers (head, body) that were skipped
    finger_mask: np.ndarray | None = field(default=None, repr=False)
    hand_mask: np.ndarray | None = field(default=None, repr=False)  # pixels dropped as the real hand
    skeleton: HandSkeleton | None = None
    hands: list["Hand"] = field(default_factory=list, repr=False)  # every hand found, followed one first


def to_gray(frame: np.ndarray) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def make_reference(frames: list[np.ndarray]) -> np.ndarray:
    """Average several frames (colour kept) into a low-noise reference image."""
    if not frames:
        raise ValueError("need at least one frame for a reference")
    return np.mean([f.astype(np.float32) for f in frames], axis=0).astype(np.float32)


def darkening_mask(
    gray: np.ndarray, expected: np.ndarray, threshold: float, min_light: float, black: np.ndarray | None = None
) -> np.ndarray:
    """Pixels getting less than `threshold` of the projector light they should."""
    if gray.shape != expected.shape:
        raise ValueError(f"frame {gray.shape} and reference {expected.shape} differ in size")
    if black is None:
        black = np.zeros_like(expected)
    light = expected - black
    ratio = (gray - black) / np.maximum(light, 1.0)
    return (((ratio < threshold) & (light >= min_light)) * 255).astype(np.uint8)


def light_ratio(gray: np.ndarray, expected: np.ndarray, black: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the fraction of the expected projector light that arrived, and
    how much projector light was expected."""
    if gray.shape != expected.shape:
        raise ValueError(f"frame {gray.shape} and reference {expected.shape} differ in size")
    if black is None:
        black = np.zeros_like(expected)
    light = expected - black
    return (gray - black) / np.maximum(light, 1.0), light


def looks_like_app_content(shape_mask: np.ndarray, ratio: np.ndarray, settings: ShadowSettings) -> bool:
    """True for dark shapes that come from what's displayed rather than a hand.

    Used when apps are on the projector, where the room light is known: a real
    shadow blocks the projector and leaves the desk near room-light level
    (ratio near 0), while a window or tab the prediction got slightly wrong is
    only part-way dark.
    """
    return float(np.median(ratio[shape_mask > 0])) > settings.max_shadow_ratio


def heal_reference(reference: np.ndarray, gray: np.ndarray, margin: float = 1.15, rate: float = 0.3) -> int:
    """Pull the reference up wherever the desk now looks clearly brighter than it.

    A shadow can only make the desk darker, so a spot that is brighter than the
    reference must have been dark when the reference was taken: a hand was in
    the way. Raising those spots repairs the reference over a few frames. Small
    changes (camera noise) are left alone. Updates `reference` in place and
    returns how many pixels changed.
    """
    brighter = gray > reference * margin + 3
    reference[brighter] += rate * (gray[brighter] - reference[brighter])
    return int(brighter.sum())


def colour_change_mask(frame: np.ndarray, reference: np.ndarray, tolerance: float, min_level: float = 30.0) -> np.ndarray:
    """Pixels whose colour (not just brightness) changed: the real hand, not a shadow.

    A shadow dims the desk but keeps its colour; skin lit by the projector shifts
    it. Very dark pixels are left out: their colour is mostly noise.
    """
    f = frame.astype(np.float32)
    r = reference.astype(np.float32)
    chroma_now = f / (f.sum(axis=2, keepdims=True) + 1e-3)
    chroma_ref = r / (r.sum(axis=2, keepdims=True) + 1e-3)
    change = np.abs(chroma_now - chroma_ref).sum(axis=2)
    return (change > tolerance) & (f.mean(axis=2) >= min_level)


def clean_mask(mask: np.ndarray, kernel: int) -> np.ndarray:
    """Open to drop speckle, then close to fill small gaps."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)


def entry_edge(contour: np.ndarray, shape: tuple[int, ...], margin: int = 2) -> str:
    """The frame edge the shape touches most; if it touches none, the nearest one."""
    h, w = shape[:2]
    pts = contour.reshape(-1, 2)
    touching = {
        "left": int((pts[:, 0] <= margin).sum()),
        "right": int((pts[:, 0] >= w - 1 - margin).sum()),
        "top": int((pts[:, 1] <= margin).sum()),
        "bottom": int((pts[:, 1] >= h - 1 - margin).sum()),
    }
    best = max(EDGES, key=lambda e: touching[e])
    if touching[best] > 0:
        return best
    m = cv2.moments(contour)
    cx, cy = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else pts.mean(axis=0)
    gaps = {"left": cx, "right": w - 1 - cx, "top": cy, "bottom": h - 1 - cy}
    return min(EDGES, key=lambda e: gaps[e])


def distance_from_edge(pts: np.ndarray, edge: str, shape: tuple[int, ...]) -> np.ndarray:
    h, w = shape[:2]
    if edge == "left":
        return pts[:, 0].astype(float)
    if edge == "right":
        return (w - 1 - pts[:, 0]).astype(float)
    if edge == "top":
        return pts[:, 1].astype(float)
    return (h - 1 - pts[:, 1]).astype(float)


def fingertip(contour: np.ndarray, shape: tuple[int, ...]) -> tuple[tuple[float, float], str]:
    """The shape point farthest from its entry edge (averaged over the very tip)."""
    edge = entry_edge(contour, shape)
    pts = contour.reshape(-1, 2)
    dist = distance_from_edge(pts, edge, shape)
    tip_pts = pts[dist >= dist.max() - 1.5]
    x, y = tip_pts.mean(axis=0)
    return (float(x), float(y)), edge


def _disc(diameter: float) -> np.ndarray:
    d = max(3, int(round(diameter)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


# Where the middle joints sit along a finger, from base knuckle (0) to tip (1).
# Real fingers' bones run about 1 : 0.6 : 0.45 from the knuckle out.
PIP_AT, DIP_AT = 0.49, 0.78
FINGER_ORDER = ("index", "middle", "ring", "pinky")


@dataclass
class _FingerShape:
    """One finger as found in the shadow: its pixels, base and tip."""
    mask: np.ndarray            # bool, this finger's pixels
    tip: tuple[float, float]
    base: tuple[float, float]   # where it leaves the palm


def _wrist(pts: np.ndarray, edge: str, shape: tuple[int, ...]) -> tuple[float, float]:
    """Middle of where the arm crosses the frame edge (or the point nearest it)."""
    h, w = shape[:2]
    margin = 3
    on_edge = {
        "left": pts[:, 0] <= margin, "right": pts[:, 0] >= w - 1 - margin,
        "top": pts[:, 1] <= margin, "bottom": pts[:, 1] >= h - 1 - margin,
    }[edge]
    if on_edge.any():
        e = pts[on_edge]
        return float(e[:, 0].mean()), float(e[:, 1].mean())
    idx = int(np.argmin(distance_from_edge(pts, edge, shape)))
    return float(pts[idx, 0]), float(pts[idx, 1])


def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-6 else (0.0, -1.0)


def _find_fingers(palm: np.ndarray, fingers: np.ndarray, finger_px: float) -> list[_FingerShape]:
    """Finger-shaped pieces sticking out of the palm."""
    found: list[_FingerShape] = []
    to_palm = cv2.distanceTransform(cv2.bitwise_not(palm), cv2.DIST_L2, 5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fingers, connectivity=8)
    for j in range(1, n):
        if stats[j, cv2.CC_STAT_AREA] < 0.6 * finger_px**2:
            continue  # a sliver where the opening rounded a corner
        piece = labels == j
        ys, xs = np.nonzero(piece)
        d = to_palm[ys, xs]
        if d.max() < 0.8 * finger_px:
            continue  # doesn't stick out far enough to be a finger
        tip_sel = d >= d.max() - 1.5
        base_sel = d <= d.min() + 1.5
        found.append(_FingerShape(
            mask=piece,
            tip=(float(xs[tip_sel].mean()), float(ys[tip_sel].mean())),
            base=(float(xs[base_sel].mean()), float(ys[base_sel].mean())),
        ))
    return found


def _ring_hole(shape_mask: np.ndarray, finger_mask: np.ndarray, finger_px: float) -> tuple[float, float] | None:
    """Centre of a hole bordered mostly by finger: thumb and finger touching.

    A hole bordered by palm or arm (say an arm shadow meeting a head shadow)
    is not a pinch.
    """
    contours, hierarchy = cv2.findContours(shape_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    shape_area = float((shape_mask > 0).sum())
    ring_k = _disc(finger_px * 0.8)
    best, best_area = None, 0.0
    for c, (_, _, _, parent) in zip(contours, hierarchy[0]):
        if parent == -1:
            continue  # an outline, not a hole
        area = cv2.contourArea(c)
        if area < (0.4 * finger_px) ** 2 or area > 0.6 * shape_area or area <= best_area:
            continue
        hole = np.zeros_like(shape_mask)
        cv2.drawContours(hole, [c], -1, 255, -1)
        ring = cv2.dilate(hole, ring_k) & ~hole & shape_mask
        ring_px = int((ring > 0).sum())
        if ring_px == 0 or ((ring > 0) & (finger_mask > 0)).sum() / ring_px < 0.3:
            continue
        m = cv2.moments(c)
        if m["m00"]:
            best, best_area = (m["m10"] / m["m00"], m["m01"] / m["m00"]), area
    return best


def build_skeleton(
    shape_mask: np.ndarray,
    contour: np.ndarray,
    edge: str,
    palm: np.ndarray,
    fingers: list[_FingerShape],
    finger_px: float,
    finger_mask: np.ndarray | None = None,
) -> HandSkeleton:
    """A 2-D hand rig from the shadow: wrist, palm, joints, finger names, pinch."""
    wrist = _wrist(contour.reshape(-1, 2), edge, shape_mask.shape)

    if palm.any():
        dist = cv2.distanceTransform(palm, cv2.DIST_L2, 5)
        r = float(dist.max())
        ys, xs = np.nonzero(dist >= r - 0.5)
        palm_c, palm_r = (float(xs.mean()), float(ys.mean())), r
    else:
        palm_c, palm_r = wrist, finger_px * 0.5

    # The hand's direction: wrist towards palm (or towards the finger, with no palm).
    if math.dist(wrist, palm_c) > 1 or not fingers:
        ux, uy = _unit(palm_c[0] - wrist[0], palm_c[1] - wrist[1])
    else:
        ux, uy = _unit(fingers[0].tip[0] - wrist[0], fingers[0].tip[1] - wrist[1])

    skels = []
    for f in fingers:
        vx, vy = f.tip[0] - f.base[0], f.tip[1] - f.base[1]
        skels.append(FingerSkeleton(
            tip=f.tip, mcp=f.base,
            pip=(f.base[0] + PIP_AT * vx, f.base[1] + PIP_AT * vy),
            dip=(f.base[0] + DIP_AT * vx, f.base[1] + DIP_AT * vy),
            length=math.hypot(vx, vy),
        ))

    # Name the fingers. The thumb splays away from the hand's direction and
    # starts nearer the wrist than the others.
    def splay(f: FingerSkeleton) -> float:
        dx, dy = _unit(f.tip[0] - f.mcp[0], f.tip[1] - f.mcp[1])
        return math.degrees(math.acos(max(-1.0, min(1.0, dx * ux + dy * uy))))

    def along(p: tuple[float, float]) -> float:  # distance along the hand from the wrist
        return (p[0] - wrist[0]) * ux + (p[1] - wrist[1]) * uy

    def across(p: tuple[float, float]) -> float:  # sideways offset from the hand's line
        return (p[0] - palm_c[0]) * uy - (p[1] - palm_c[1]) * ux

    side = None
    thumb = None
    if len(skels) >= 2:
        cand = max(skels, key=splay)
        others = [f for f in skels if f is not cand]
        if splay(cand) > 35 and along(cand.mcp) < min(along(f.mcp) for f in others):
            thumb = cand
    if thumb is not None:
        thumb.label = "thumb"
        t_side = across(thumb.mcp)
        # Seen from above, palm down: a right hand's thumb is on the left of its
        # direction, which is the positive side of across().
        side = "right" if t_side > 0 else "left"
        rest = sorted((f for f in skels if f is not thumb), key=lambda f: across(f.tip) * (1 if t_side < 0 else -1))
        for f, name in zip(rest, FINGER_ORDER):
            f.label = name
    elif skels:
        # No thumb to go by: the finger reaching furthest along the hand is the index.
        lead = max(skels, key=lambda f: along(f.tip))
        lead.label = "index"
        rest = sorted((f for f in skels if f is not lead), key=lambda f: abs(across(f.tip) - across(lead.tip)))
        for f, name in zip(rest, FINGER_ORDER[1:]):
            f.label = name

    pinch_point = None
    if finger_mask is not None:
        pinch_point = _ring_hole(shape_mask, finger_mask, finger_px)
    pinch = pinch_point is not None

    n = len(skels)
    gesture = "pinch" if pinch else {0: "fist", 1: "point", 2: "two", 3: "three", 4: "four"}.get(n, "open")
    return HandSkeleton(wrist=wrist, palm=palm_c, palm_radius=palm_r, fingers=skels,
                        gesture=gesture, pinch=pinch, pinch_point=pinch_point, side=side)


# The C hand: thumb and fingers curved round an open space, held sideways.
C_MIN_RADIUS = 1.0     # the hollow inside the C is at least this many finger widths in radius
C_MAX_OPENING = 3.2    # and the gap between the two tips at most this many hollow radii across
C_SIDEWAYS = 0.64      # the gap faces at least 50 degrees away from the way the arm points (cos 50)
_ARM_DIRECTION = {"bottom": (0.0, -1.0), "top": (0.0, 1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}


def find_c_shape(shape_mask: np.ndarray, contour: np.ndarray, edge: str, finger_px: float
                 ) -> tuple[tuple[float, float], ...] | None:
    """The two tips of a hand held as a sideways C (the ends either side of its gap), or None
    if the shape isn't one.

    A C is an arm (the shape touches the frame) whose outline curls round a hollow:
    the convex hull of the shadow minus the shadow leaves a roundish bay, wide
    enough inside to be more than the gap between fingers, and with a mouth no
    wider than the bay is across. The mouth must face away from the arm's own
    direction (sideways), or it is a claw, an open hand or a pincer, not a C.
    A closed ring is a pinch, which is found elsewhere.
    """
    h, w = shape_mask.shape
    pts = contour.reshape(-1, 2)
    if min(pts[:, 0].min(), pts[:, 1].min(), w - 1 - pts[:, 0].max(), h - 1 - pts[:, 1].max()) > 3:
        return None  # not attached to the frame: an object on the desk, not an arm
    hull_mask = np.zeros_like(shape_mask)
    cv2.fillConvexPoly(hull_mask, cv2.convexHull(contour), 255)
    bay = cv2.subtract(hull_mask, shape_mask)
    bay = cv2.morphologyEx(bay, cv2.MORPH_OPEN, _disc(finger_px * 0.5))  # slivers between fingers
    if not bay.any():
        return None
    dist = cv2.distanceTransform(bay, cv2.DIST_L2, 5)
    radius = float(dist.max())
    if radius < C_MIN_RADIUS * finger_px:
        return None
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    _, labels = cv2.connectedComponents(bay, connectivity=8)
    hollow = labels == labels[cy, cx]
    # The mouth: where this bay meets the edge of the hull rather than the shadow.
    hull_edge = cv2.subtract(hull_mask, cv2.erode(hull_mask, np.ones((3, 3), np.uint8)))
    my, mx = np.nonzero(hollow & (hull_edge > 0))
    if not len(mx):
        return None
    mouth = np.stack([mx, my], axis=1).astype(float)
    centre = mouth.mean(axis=0)
    width = max(math.dist(a, b) for a in mouth[::max(1, len(mouth) // 40)] for b in mouth[::max(1, len(mouth) // 40)])
    if width > C_MAX_OPENING * radius:
        return None
    facing = (centre[0] - cx, centre[1] - cy)
    norm = math.hypot(*facing)
    if norm < 1e-6:
        return None
    arm = _ARM_DIRECTION[edge]
    if abs(facing[0] * arm[0] + facing[1] * arm[1]) / norm > C_SIDEWAYS:
        return None
    first = mouth[int(np.argmax(np.hypot(*(mouth - centre).T)))]  # the two ends of the gap
    second = mouth[int(np.argmax(np.hypot(*(mouth - first).T)))]
    return (float(first[0]), float(first[1])), (float(second[0]), float(second[1]))


C_PRONG_RATIO = 1.4    # one end of the C this much thicker than the other is the fingers; the other, the thumb
FOLLOW_REACH = 2.0     # a finger moves at most this many finger widths between two frames


def c_index_tip(ends: tuple[tuple[float, float], ...], shape_mask: np.ndarray, edge: str, finger_px: float,
                last_tip: tuple[float, float] | None) -> tuple[float, float]:
    """Which end of the C is the index finger's tip.

    The gap of a C is between the thumb and the index finger, so the index is the end
    of the fat prong (the four fingers together; the thumb alone is thin). If the two
    ends look alike, stay with the one already followed, else take the one reaching
    farthest into the desk.
    """
    dist = cv2.distanceTransform(shape_mask, cv2.DIST_L2, 5)
    reach = int(finger_px * 1.5)

    def thickness(p: tuple[float, float]) -> float:
        x, y = int(round(p[0])), int(round(p[1]))
        return 2.0 * float(dist[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1].max())

    ta, tb = thickness(ends[0]), thickness(ends[1])
    if max(ta, tb) >= C_PRONG_RATIO * max(min(ta, tb), 1e-6):
        return ends[0] if ta > tb else ends[1]
    if last_tip is not None:
        return min(ends, key=lambda p: math.dist(p, last_tip))
    far = distance_from_edge(np.array(ends), edge, shape_mask.shape)
    return ends[int(np.argmax(far))]


def choose_fingertip(skeleton: HandSkeleton, edge: str, shape: tuple[int, ...], finger_px: float,
                     last_tip: tuple[float, float] | None) -> tuple[float, float] | None:
    """The point the cursor follows: always the index finger.

    A visible thumb makes the index certain (it is the finger next to the thumb), so that
    wins. With no thumb in view the "index" is only a guess (the finger reaching farthest),
    so the finger already being followed is kept; a middle finger that happens to be
    longer must not take the cursor. Only then, the guess, or with nothing followed yet
    the finger reaching farthest into the desk. No fingers: the pinch.
    """
    fingers = skeleton.fingers
    if not fingers:
        return skeleton.pinch_point
    index = next((f for f in fingers if f.label == "index"), None)
    if index is not None and skeleton.side is not None:
        return index.tip
    if last_tip is not None:
        near = min(fingers, key=lambda f: math.dist(f.tip, last_tip))
        if math.dist(near.tip, last_tip) <= FOLLOW_REACH * finger_px:
            return near.tip
    if index is not None:
        return index.tip
    tips = np.array([f.tip for f in fingers])
    return fingers[int(np.argmax(distance_from_edge(tips, edge, shape)))].tip


def _bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return cv2.remap(img, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _rise(values: np.ndarray, level: float, start: int) -> float | None:
    """Where `values`, going up from index `start` (which must be below `level`), first reach
    `level`, as a fractional index; None if they never do."""
    if values[start] >= level:
        return None
    for k in range(start + 1, len(values)):
        if values[k] >= level:
            return k - 1 + (level - values[k - 1]) / (values[k] - values[k - 1])
    return None


def refine_tip(ratio: np.ndarray, tip: tuple[float, float], direction: tuple[float, float],
               width: float, iterations: int = 2) -> tuple[float, float] | None:
    """The fingertip to a fraction of a pixel, from a full-resolution picture of the light.

    `ratio` is how much of the expected light reaches each pixel (1 lit, about 0.3 in a
    shadow), cropped around a fingertip found roughly (`tip`, within a few pixels) pointing
    along `direction` (from the knuckle towards the tip). `width` is a finger's width in
    pixels. The tip is where the shadow's edge crosses halfway between its own darkness and
    the light, which is exactly the edge however deep or soft the shadow is:
      1. along the finger's centre line, the edge in front of the tip;
      2. across the finger just behind the tip, at two places, the finger's centre there
         (two places also give the finger's true direction, so a tilted finger is followed).
    Returns None if the picture doesn't look like a finger poking into light.
    """
    ux, uy = direction
    norm = math.hypot(ux, uy)
    if norm < 1e-9:
        return None
    u = np.array([ux, uy]) / norm
    c = np.array(tip, float)
    start = c.copy()
    step = 0.25
    for _ in range(iterations):
        v = np.array([-u[1], u[0]])
        # 1. the edge along the centre line
        ts = np.arange(-1.5 * width, 1.0 * width + 1e-9, step)
        # only the very middle: a round tip's edge curves away to either side, and averaging across it would pull the edge back
        ss = np.linspace(-0.03 * width, 0.03 * width, 3)
        px = c[0] + ts[:, None] * u[0] + ss[None, :] * v[0]
        py = c[1] + ts[:, None] * u[1] + ss[None, :] * v[1]
        profile = _bilinear(ratio, px, py).mean(axis=1)
        inside = float(np.median(profile[(ts >= -1.2 * width) & (ts <= -0.6 * width)]))
        outside = float(np.median(profile[(ts >= 0.5 * width) & (ts <= 0.9 * width)]))
        if outside - inside < 0.15:
            return None  # no shadow behind the tip, or none of the desk's light beyond it
        level = (inside + outside) / 2
        k = _rise(profile, level, int(np.searchsorted(ts, -0.6 * width)))
        if k is None:
            return None
        t_edge = ts[0] + k * step
        # 2. the finger's centre across it, at two places behind the tip
        centres = []
        for behind in (0.5 * width, 1.1 * width):
            t = t_edge - behind
            ls = np.arange(-1.2 * width, 1.2 * width + 1e-9, step)
            along = np.linspace(-0.15 * width, 0.15 * width, 5)
            qx = c[0] + t * u[0] + ls[:, None] * v[0] + along[None, :] * u[0]
            qy = c[1] + t * u[1] + ls[:, None] * v[1] + along[None, :] * u[1]
            across = _bilinear(ratio, qx, qy).mean(axis=1)
            mid = len(ls) // 2
            if across[mid] >= level:
                return None
            right = _rise(across[mid:], level, 0)
            left = _rise(across[:mid + 1][::-1], level, 0)
            if left is None or right is None:
                return None
            s_right, s_left = ls[mid] + right * step, ls[mid] - left * step
            if not 0.3 * width <= s_right - s_left <= 2.5 * width:
                return None
            centres.append(c + t * u + (s_right + s_left) / 2 * v)
        near, far = centres
        axis = near - far
        if np.linalg.norm(axis) < 1e-9:
            return None
        u = axis / np.linalg.norm(axis)
        c = near + u * 0.5 * width
    if np.linalg.norm(c - start) > 1.5 * width:
        return None
    return float(c[0]), float(c[1])


def analyse_shape(shape_mask: np.ndarray, finger_px: float,
                  last_tip: tuple[float, float] | None = None) -> Hand | None:
    """Split one shadow shape into palm and fingers. None if it has no fingers.
    `last_tip` is where this hand's cursor was last frame, so it can stay on the same finger."""
    contours, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    edge = entry_edge(contour, shape_mask.shape)
    area = float(cv2.contourArea(contour))

    # Opening with a disc wider than a finger keeps palm, arm, head, body.
    palm = cv2.morphologyEx(shape_mask, cv2.MORPH_OPEN, _disc(finger_px * 1.6))
    loose = cv2.subtract(shape_mask, palm)
    loose = cv2.morphologyEx(loose, cv2.MORPH_OPEN, _disc(3))

    finger_mask = np.zeros_like(shape_mask)
    if palm.any():
        fingers = _find_fingers(palm, loose, finger_px)
        for f in fingers:
            finger_mask[f.mask] = 255
    elif area >= 0.6 * finger_px**2:
        # The whole shape is finger-thin: a finger poking in from the edge.
        tip, _ = fingertip(contour, shape_mask.shape)
        base = _wrist(contour.reshape(-1, 2), edge, shape_mask.shape)
        fingers = [_FingerShape(mask=shape_mask > 0, tip=tip, base=base)]
        finger_mask = shape_mask.copy()
    else:
        fingers = []

    skeleton = build_skeleton(shape_mask, contour, edge, palm, fingers, finger_px, finger_mask)
    # A C: followed at its index end, never the middle of the hollow. (A ring that closes is a pinch instead.)
    c_ends = None if skeleton.pinch else find_c_shape(shape_mask, contour, edge, finger_px)
    if c_ends is not None:
        skeleton.gesture = "c"
        tip = c_index_tip(c_ends, shape_mask, edge, finger_px, last_tip)
        return Hand(tip=tip, edge=edge, area=area, contour=contour, finger_mask=finger_mask, skeleton=skeleton)
    if not fingers and not skeleton.pinch:
        return None
    # The followed point: the index fingertip (see choose_fingertip); with no fingers, the pinch.
    tip = choose_fingertip(skeleton, edge, shape_mask.shape, finger_px, last_tip)
    return Hand(tip=tip, edge=edge, area=area, contour=contour, finger_mask=finger_mask, skeleton=skeleton)


class ShadowDetector:
    """Holds the reference image and turns frames into detections.

    `scale` is detection pixels per projector pixel, so settings given in
    projector pixels (finger width) work at any detection resolution.
    """

    def __init__(self, settings: ShadowSettings | None = None, scale: float = 1.0) -> None:
        self.settings = settings or ShadowSettings()
        self.scale = scale
        self.reference: np.ndarray | None = None        # gray, float32
        self.reference_color: np.ndarray | None = None  # BGR, float32 (when frames are colour)
        self.black: np.ndarray | None = None            # room light only, from a LightModel

    def set_reference(self, reference: np.ndarray) -> None:
        reference = reference.astype(np.float32)
        self.reference_color = reference if reference.ndim == 3 else None
        self.reference = to_gray(reference)

    def detect(
        self, frame: np.ndarray, last_tip: tuple[float, float] | None = None, expected: np.ndarray | None = None
    ) -> Detection:
        """Find the hand. `expected` is a predicted desk image (gray); without it
        the reference photo is used."""
        s = self.settings
        if expected is None:
            if self.reference is None:
                raise ValueError("no reference frame: capture one with nothing over the desk")
            raw = darkening_mask(to_gray(frame), self.reference, s.threshold, s.min_light)
        else:
            ratio, light = light_ratio(to_gray(frame), expected, self.black)
            raw = (((ratio < s.threshold) & (light >= s.min_light)) * 255).astype(np.uint8)
        hand_mask = None
        # The colour test needs the desk's expected colour, which only the reference photo has.
        if s.ignore_hand and expected is None and frame.ndim == 3 and self.reference_color is not None:
            hand_mask = colour_change_mask(frame, self.reference_color, s.chroma_tolerance)
            raw[hand_mask] = 0
        mask = clean_mask(raw, s.kernel)

        h, w = mask.shape
        finger_px = s.finger_width * self.scale
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        hands, ignored = [], 0
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < s.min_area * w * h:
                continue
            shape = ((labels == i) * 255).astype(np.uint8)
            if expected is not None and looks_like_app_content(shape, ratio, s):
                ignored += 1  # a window or tab on the projector, not a hand
                continue
            hand = analyse_shape(shape, finger_px, last_tip)
            if hand is None:
                ignored += 1
            else:
                hands.append(hand)

        if not hands:
            return Detection(tip=None, edge=None, area=0.0, mask=mask, ignored=ignored, hand_mask=hand_mask)
        if s.max_hands == 1 and last_tip is not None:
            # One hand: keep the one being followed, even if another shadow is bigger.
            hands = [min(hands, key=lambda hd: math.dist(hd.tip, last_tip))]
        else:
            # The biggest hands win if there are more than max_hands (a stray finger shadow loses).
            hands = sorted(hands, key=lambda hd: hd.area, reverse=True)[: max(1, s.max_hands)]
        if last_tip is not None:
            # Stay with the hand we were following, so the cursor doesn't jump.
            hand = min(hands, key=lambda hd: math.dist(hd.tip, last_tip))
        else:
            hand = max(hands, key=lambda hd: distance_from_edge(np.array([hd.tip]), hd.edge, mask.shape)[0])
        hands.remove(hand)
        hands.insert(0, hand)
        finger_mask = np.zeros_like(mask)
        for hd in hands:
            finger_mask |= hd.finger_mask
        return Detection(
            tip=hand.tip, edge=hand.edge, area=hand.area, mask=mask, contour=hand.contour,
            ignored=ignored, finger_mask=finger_mask, hand_mask=hand_mask, skeleton=hand.skeleton,
            hands=hands,
        )


# ---- predicting the desk from what's displayed ----

# Solid colours the projector shows while measuring the light (BGR).
LIGHT_LEVELS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "grey64": (64, 64, 64),
    "grey128": (128, 128, 128),
    "grey192": (192, 192, 192),
    "white": (255, 255, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "red": (0, 0, 255),
}
_GREYS = (("black", 0), ("grey64", 64), ("grey128", 128), ("grey192", 192), ("white", 255))


class LightModel:
    """How the camera sees the desk for any displayed image.

    expected = black + sum over channels c of gain_c * response[display_c]

    black: room light alone, per pixel. gain_c: how much projector channel c at
    full brightness adds, per pixel (the camera's sensitivity to each projector
    colour). response: the shared 0..1 curve from display value to light,
    which is far from linear (projector gamma).
    """

    def __init__(self, black: np.ndarray, gains: np.ndarray, response: np.ndarray) -> None:
        self.black = black.astype(np.float32)
        self.gains = gains.astype(np.float32)        # (H, W, 3), BGR order
        self.response = response.astype(np.float32)  # (256,)

    @property
    def size(self) -> tuple[int, int]:
        return self.black.shape[1], self.black.shape[0]

    def predict(self, display: np.ndarray) -> np.ndarray:
        """Expected gray camera image for a displayed BGR image (same size)."""
        light = self.response[display]  # (H, W, 3) in 0..1
        return self.black + (light * self.gains).sum(axis=2)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, black=self.black, gains=self.gains, response=self.response)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "LightModel":
        with np.load(io.BytesIO(data)) as z:
            black, gains, response = z["black"], z["gains"], z["response"]
        if gains.shape != black.shape + (3,) or response.shape != (256,):
            raise ValueError("light model arrays have the wrong shapes")
        return cls(black, gains, response)


def fit_light_model(captures: dict[str, np.ndarray]) -> tuple[LightModel, list[str]]:
    """Fit a LightModel from gray camera images of each LIGHT_LEVELS colour.

    Returns the model and a list of warnings worth showing the user.
    """
    missing = set(LIGHT_LEVELS) - set(captures)
    if missing:
        raise ValueError(f"missing light captures: {', '.join(sorted(missing))}")
    warnings = []
    black = captures["black"].astype(np.float32)
    white_light = captures["white"] - black
    usable = white_light > 20
    if usable.mean() < 0.5:
        raise ValueError(
            "the projector barely lights the desk in the camera image: is the ShadowDesk page showing, "
            "and is the camera exposure too low?"
        )
    clipped = (captures["white"] >= 250) & usable
    if clipped.mean() > 0.05:
        warnings.append(f"{clipped.mean():.0%} of the desk is clipped white in the camera: lower the exposure")
    if (black > 0.5 * captures["white"]).mean() > 0.3:
        warnings.append("the room is bright compared with the projector: dim the room for stronger shadows")

    # Response curve from the greys, measured where the projector clearly reaches.
    points = [0.0]
    for name, _ in _GREYS[1:-1]:
        frac = (captures[name] - black)[usable] / white_light[usable]
        points.append(float(np.median(frac)))
    points.append(1.0)
    response = np.interp(np.arange(256), [v for _, v in _GREYS], np.clip(points, 0, 1))
    response = np.maximum.accumulate(response)  # brighter input never gives less light

    gains = np.stack([np.maximum(captures[c] - black, 0) for c in ("blue", "green", "red")], axis=2)
    # Scale so full white predicts exactly what was measured for white.
    total = gains.sum(axis=2)
    gains *= (np.maximum(white_light, 0) / np.maximum(total, 1.0))[:, :, None]
    return LightModel(black, gains, response), warnings


class OneEuroFilter:
    """One Euro filter (Casiez et al. 2012) for a 2-D point.

    Steady when the input is still, quick when it moves. Lower min_cutoff means
    less jitter at rest; higher beta means less lag when moving fast.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx = np.zeros(2)
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, point: tuple[float, float], t: float) -> tuple[float, float]:
        x = np.asarray(point, dtype=float)
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._t = x, t
            return float(x[0]), float(x[1])
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return float(self._x[0]), float(self._x[1])


SHADOW_GRID_COLS = 64  # the coarse shadow map sent to the projector page (30 px cells at 1920 wide)


def shadow_grid(mask: np.ndarray | None, shape: tuple[int, int], cols: int = SHADOW_GRID_COLS) -> dict[str, Any]:
    """Where the shadows are, as a coarse grid for the projector page (the glass
    ball rolls away from them). `shape` is the frame's (height, width), for an
    empty grid when there is no mask. A cell counts as shadow when at least a
    third of it is. Rows run top to bottom, cells left to right, one bit each
    (most significant first), base64 encoded."""
    h, w = shape
    rows = max(1, round(cols * h / w))
    if mask is None or not mask.any():
        cells = np.zeros((rows, cols), bool)
    else:
        cells = cv2.resize((mask > 0).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) >= 1 / 3
    return {"cols": cols, "rows": rows, "bits": base64.b64encode(np.packbits(cells.ravel()).tobytes()).decode()}
