"""A finger shadow drawn at a known position, to measure how accurate the tracking is.

The shadow is a capsule (a round-ended finger) on an arm, with soft edges and
camera noise, at a sub-pixel position given in projector pixel coordinates (a
pixel's centre is its whole-number position, as everywhere in ShadowDesk). The
tip, the point a cursor should sit on, is the extreme point of the round end.
"""

import numpy as np

from shadowdesk.calibration import compute_calibration, marker_points
from shadowdesk.camera import CameraManager
from shadowdesk.tracking import REFERENCE_FRAMES, ShadowTracker
from tests.conftest import fake_factory

PROJ = (1920, 1080)
LIT, SHADE = 200.0, 80.0
FPS = 30.0


def identity_calibration():
    pts = marker_points(*PROJ)
    return compute_calibration(pts, pts, PROJ, PROJ)


def _coverage(sd: np.ndarray) -> np.ndarray:
    """How much of each pixel is inside a shape, from its signed distance (negative inside)."""
    return np.clip(0.5 - sd, 0.0, 1.0)


_YY, _XX = np.mgrid[0:PROJ[1], 0:PROJ[0]].astype(np.float32)


def finger_frame(tip_x: float, tip_y: float, angle_deg: float = 0.0, width: float = 30.0, arm_width: float = 244.0,
                 blur: float = 1.0, noise: float = 2.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """A camera frame of a finger pointing from the bottom edge, its tip at (tip_x, tip_y).

    angle_deg tilts the finger (0 = straight up, positive = leaning right).
    """
    rng = rng or np.random.default_rng(0)
    r = width / 2
    a = np.radians(angle_deg)
    up = np.array([np.sin(a), -np.cos(a)], np.float32)           # the direction the finger points
    tip = np.array([tip_x, tip_y], np.float32)
    top = tip - up * r                                           # the centre of the round end
    base = top - up * 1500                                       # far below the frame
    # distance from every pixel to the segment base..top, minus the radius
    d = top - base
    px = _XX - base[0]
    py = _YY - base[1]
    t = np.clip((px * d[0] + py * d[1]) / float(d @ d), 0.0, 1.0)
    sd_finger = np.hypot(px - t * d[0], py - t * d[1]) - r
    cov = _coverage(sd_finger)
    # the arm: a box from the bottom edge, as wide as a hand, under the finger's base
    arm_left = tip_x - arm_width / 2 - 300 * np.tan(a)
    arm_top = 1080 - 480
    sd_arm = np.maximum.reduce([arm_left - _XX, _XX - (arm_left + arm_width), arm_top - _YY])
    cov = np.maximum(cov, _coverage(sd_arm))
    img = LIT - (LIT - SHADE) * cov
    if blur:
        import cv2

        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img + rng.normal(0.0, noise, img.shape)
    return np.repeat(np.clip(img, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def lit_frame() -> np.ndarray:
    return np.full((PROJ[1], PROJ[0], 3), int(LIT), np.uint8)


def make_tracker(smooth: bool = True):
    """A tracker on a camera that sees exactly what the projector draws, at FPS frames a second."""
    events: list = []
    cal = identity_calibration()
    now = [0.0]

    def clock() -> float:
        return now[0]

    t = ShadowTracker(CameraManager(fake_factory()), lambda: cal, events.append, clock=clock)
    t.events, t.cal, t.now = events, cal, now
    t.require_open_hand = False
    if not smooth:  # the raw measurement, with no smoothing, to judge the detection alone
        for slot in t.slots:
            slot.filter.min_cutoff = 1e6
    t.capture_reference()
    for _ in range(REFERENCE_FRAMES):
        t.process(lit_frame(), cal)
        now[0] += 1 / FPS
    return t


def _stats(errors: list) -> dict:
    e = np.array(errors, float)
    e = e[~np.isnan(e[:, 0])]
    bias = e.mean(axis=0)
    return {"found": len(e), "bias": bias.round(2).tolist(),
            "jitter_rms": float(np.sqrt(((e - bias) ** 2).sum(axis=1).mean())),
            "rms": float(np.sqrt((e ** 2).sum(axis=1).mean()))}


def measure_still(n: int = 40, seed: int = 1, angle_deg: float = 0.0, width: float = 30.0, noise: float = 2.0) -> dict:
    """Error, in projector pixels, for n random sub-pixel finger positions, of the coarse detected tip
    ("detected": found at a quarter of full size) and of the cursor the tracker sends (unsmoothed)."""
    rng = np.random.default_rng(seed)
    t = make_tracker(smooth=False)
    detected, cursor = [], []
    for _ in range(n):
        tx, ty = rng.uniform(880, 960), rng.uniform(300, 360)
        t.events.clear()
        det = t.process(finger_frame(tx, ty, angle_deg, width, noise=noise, rng=rng), t.cal)
        t.now[0] += 1 / FPS
        shown = [e for e in t.events if e.visible]
        detected.append((det.tip[0] / t.scale - tx, det.tip[1] / t.scale - ty) if det and det.tip else (np.nan, np.nan))
        cursor.append((shown[-1].x - tx, shown[-1].y - ty) if shown else (np.nan, np.nan))
    return {"detected": _stats(detected), "cursor": _stats(cursor)}


def measure_moving(speed: float = 600.0, frames: int = 30, rest_frames: int = 20, seed: int = 2) -> dict:
    """How far the cursor trails a finger sweeping sideways at `speed` px/s (RMS, px), and how far it is
    off once the finger stops."""
    rng = np.random.default_rng(seed)
    t = make_tracker(smooth=True)
    moving, resting = [], []
    for i in range(frames + rest_frames):
        x = 700 + speed * min(i, frames) / FPS
        t.events.clear()
        t.process(finger_frame(x, 330, rng=rng), t.cal)
        t.now[0] += 1 / FPS
        shown = [e for e in t.events if e.visible]
        if shown:
            (moving if i < frames else resting).append((shown[-1].x - x, shown[-1].y - 330))
    m, r = np.array(moving[6:], float), np.array(resting[10:], float)
    return {"moving_lag_rms": float(np.sqrt((m ** 2).sum(axis=1).mean())),
            "resting_error_rms": float(np.sqrt((r ** 2).sum(axis=1).mean()))}
