"""The live shadow pointer: camera frames in, pointer events out.

Runs on a background thread. Each new camera frame is warped into projector
space (through calibration.py), run through the shadow detector, smoothed, and
emitted as a pointer event. `process` does one frame and is what the tests use.

Two modes, by what the projector shows:
- "page": ShadowDesk's own page. The desk is compared with a reference photo,
  one per view (scene and test pattern), taken automatically a moment after
  the view first appears and kept, so switching back is instant. References
  heal themselves: a spot that turns clearly brighter can't be shadow, so it
  must have had a hand over it when the photo was taken.
- "screen": Windows applications. The projector display is screen-captured
  and a LightModel predicts how the desk should look for it, so dark windows
  aren't mistaken for shadow. The light model is measured once by projecting
  a few solid colours (measure_light).
"""

import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np

from shadowdesk.calibration import Calibration, CalibrationError
from shadowdesk.camera import CameraManager, FpsMeter
from shadowdesk.pointer import PinchClick, PointerEvent
from shadowdesk.screen import ScreenCapture
from shadowdesk.shadow import (
    LIGHT_LEVELS,
    Detection,
    LightModel,
    OneEuroFilter,
    ShadowDetector,
    ShadowSettings,
    fit_light_model,
    heal_reference,
    make_reference,
    refine_tip,
    shadow_grid,
    to_gray,
)

REFERENCE_FRAMES = 10
REFERENCE_SETTLE = 0.5  # seconds after a view changes before its reference is taken
LIGHT_FRAMES = 6
MODES = ("page", "screen")
HAND_SOURCES = ("shadow", "shadow2")  # pointer source names for the first and second hand
MATCH_DISTANCE = 0.3  # a hand further than this (fraction of frame width) from where it was is a new hand
OPEN_HAND = ("four", "open", "c")  # gestures that start following a new hand
LOCK_GRACE = 10       # frames a followed hand may go missing before it must show an open hand again
SHADOW_MAP_INTERVAL = 1 / 30  # seconds between shadow maps sent to the projector (the glass ball)
ABSORB_FRAMES = 45    # frames (about 3 s) a still, untracked dark shape lasts before it joins the desk


class HandSlot:
    """One tracked hand: its own smoothing and pinch button, and where it was."""

    def __init__(self, source: str, min_cutoff: float = 10.0, beta: float = 0.1) -> None:
        self.source = source
        self.filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self.clicker = PinchClick()
        self.last_tip: tuple[float, float] | None = None  # detection px
        self.visible = False
        self.info: dict[str, Any] | None = None
        self.missed = 0  # frames since this hand was last seen

    def reset(self) -> None:
        self.filter.reset()
        self.clicker.reset()
        self.last_tip = None
        self.info = None
        self.missed = 0


class TrackingError(RuntimeError):
    """The shadow pointer can't run (no camera, no calibration...)."""


class ShadowTracker:
    def __init__(
        self,
        camera: CameraManager,
        get_calibration: Callable[[], Calibration | None],
        emit: Callable[[PointerEvent], None],
        scale: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        light: LightModel | None = None,
        save_light: Callable[[LightModel], None] | None = None,
        emit_shadow: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.camera = camera
        # Page mode: a coarse map of every shadow (shadow.shadow_grid), sent when it changes.
        self.emit_shadow = emit_shadow
        self._shadow_sent: str | None = None
        self._shadow_at = -1e9
        self.get_calibration = get_calibration
        self.emit = emit
        self.scale = scale  # detection runs at this fraction of projector size
        self.clock = clock
        self.detector = ShadowDetector(ShadowSettings(), scale=scale)
        self.slots = [HandSlot(src) for src in HAND_SOURCES]
        # A new pointer only starts on a shadow showing an open hand, so windows,
        # icons and text on the projector never become pointers by themselves.
        self.require_open_hand = True
        # Learn still, untracked dark shapes into the desk (page mode), so a
        # window or object put on the desk stops reading as shadow on its own.
        self.absorb = True
        self._still_age: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._waiting = 0  # hand-like shapes seen but not followed yet
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._capture: list[np.ndarray] | None = None  # frames being averaged into a reference
        # Page mode: a reference per view (what's projected), and when to take one.
        self._view: Any = None
        self._references: dict[Any, tuple[np.ndarray, np.ndarray | None]] = {}
        self._auto_at: float | None = None
        self._last: dict[str, Any] = {}
        self._debug: tuple[int, bytes] | None = None
        self._debug_id = 0
        self._debug_frame: np.ndarray | None = None
        self._fps = FpsMeter()
        self._error: str | None = None
        self._note: str | None = None
        # Screen mode.
        self.mode = "page"
        self.screen: ScreenCapture | None = None
        self.window = 0.35        # seconds of screen frames the camera image might correspond to
        self.light_settle = 0.35  # wait after a colour appears before averaging camera frames
        self.screen_timeout = 4.0
        self.save_light = save_light
        self.light: LightModel | None = None
        self._predictions: dict[int, np.ndarray] = {}
        self._light_busy = False
        self._light_progress: str | None = None
        self._light_error: str | None = None
        self._light_warnings: list[str] = []
        if light is not None:
            self.set_light(light)

    # ---- control ----

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def check_ready(self) -> Calibration:
        cal = self.get_calibration()
        if cal is None:
            raise TrackingError("no calibration yet: calibrate on the Calibrate page first")
        status = self.camera.status()
        if not status["open"]:
            raise TrackingError("no camera is open: open one on the Setup page")
        if status["width"] and (status["width"], status["height"]) != cal.camera_size:
            raise TrackingError(
                f"calibrated at {cal.camera_size[0]}x{cal.camera_size[1]} but the camera gives "
                f"{status['width']}x{status['height']}: reopen it at that resolution or recalibrate"
            )
        return cal

    def start(self) -> None:
        if self.running:
            return
        self.check_ready()
        self._error = None
        if self.detector.reference is None and self._capture is None:
            self._auto_at = self.clock() + REFERENCE_SETTLE
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), name="shadow-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None
        self._hide()

    def capture_reference(self) -> None:
        """Retake the current view's reference now. Keep hands off the desk."""
        with self._lock:
            self._capture = []
            self._auto_at = None
            self._note = None

    def set_view(self, view: Any) -> None:
        """What the projector shows changed (scene or test pattern).

        Restores that view's reference if there is one; otherwise takes one
        after REFERENCE_SETTLE seconds.
        """
        with self._lock:
            if view == self._view:
                return
            self._view = view
            self._capture = None
            cached = self._references.get(view)
            if cached is not None:
                self.detector.reference, self.detector.reference_color = cached
                self._auto_at = None
            else:
                self.detector.reference = self.detector.reference_color = None
                self._auto_at = self.clock() + REFERENCE_SETTLE
        self._hide()

    def forget_references(self, reason: str, current_only: bool = False) -> None:
        """References are stale (elements edited, calibration changed): retake."""
        with self._lock:
            if current_only:
                self._references.pop(self._view, None)
            else:
                self._references.clear()
            self.detector.reference = self.detector.reference_color = None
            self._capture = None
            self._auto_at = self.clock() + REFERENCE_SETTLE
            self._note = f"retaking the reference ({reason})"
        self._hide()

    # ---- screen mode ----

    def set_light(self, light: LightModel) -> None:
        with self._lock:
            self.light = light
            self.detector.black = light.black
            self._predictions.clear()

    def set_mode(self, mode: str, screen: ScreenCapture | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
        if mode == "screen" and screen is None:
            raise ValueError("screen mode needs a screen capture")
        if self._light_busy:
            raise TrackingError("wait for the light measurement to finish")
        old = self.screen
        with self._lock:
            self.mode = mode
            self.screen = screen if mode == "screen" else None
            self._predictions.clear()
            self._note = None
        if old is not None and old is not self.screen:
            old.stop()
        if self.screen is not None:
            self.screen.start()
        self._hide()

    def _expected(self, t: float) -> np.ndarray | None:
        """The darkest the desk could look for anything displayed in the last
        `window` seconds. The camera lags the screen, so we don't know exactly
        which frame it saw; taking the darkest means changing content can't
        pass for shadow (at worst a shadow over just-darkened content is missed)."""
        if self.screen.error:
            raise TrackingError(self.screen.error)
        frames = self.screen.frames_since(t - self.window)
        if not frames:
            return None
        preds = []
        for fid, img in frames:
            pred = self._predictions.get(fid)
            if pred is None:
                pred = self.light.predict(img)
                self._predictions[fid] = pred
            preds.append(pred)
        keep = {fid for fid, _ in frames}
        for fid in [f for f in self._predictions if f not in keep]:
            del self._predictions[fid]
        return np.minimum.reduce(preds)

    def measure_light(self, show: Callable[[str], None], restore: Callable[[], None]) -> None:
        """Project each LIGHT_LEVELS colour, average the camera's view of it, and fit a
        LightModel. Runs in the background; `status()["light"]` reports progress."""
        if self._light_busy:
            raise TrackingError("already measuring the light")
        if self.mode != "screen" or self.screen is None:
            raise TrackingError("switch to Windows apps mode first")
        cal = self.check_ready()
        self._light_busy = True
        self._light_error = None
        self._light_warnings = []
        threading.Thread(target=self._measure_light, args=(cal, show, restore),
                         name="light-measure", daemon=True).start()

    def _measure_light(self, cal: Calibration, show: Callable[[str], None], restore: Callable[[], None]) -> None:
        try:
            captures = {}
            for i, (name, bgr) in enumerate(LIGHT_LEVELS.items(), start=1):
                self._light_progress = f"{i}/{len(LIGHT_LEVELS)}: {name}"
                show(name)
                self._wait_for_display(bgr)
                time.sleep(self.light_settle)
                captures[name] = self._average_camera(cal, LIGHT_FRAMES)
            model, warnings = fit_light_model(captures)
            self.set_light(model)
            if self.save_light is not None:
                self.save_light(model)
            self._light_warnings = warnings
        except Exception as exc:
            self._light_error = str(exc)
        finally:
            self._light_busy = False
            self._light_progress = None
            try:
                restore()
            except Exception:
                pass

    def _wait_for_display(self, bgr: tuple[int, int, int]) -> None:
        """Block until the screen capture shows the colour, which proves the
        ShadowDesk page is fullscreen and on top on the projector display."""
        target = np.array(bgr, dtype=np.int16)
        deadline = time.monotonic() + self.screen_timeout
        while True:
            frame = self.screen.latest()
            if frame is not None and (np.abs(frame.astype(np.int16) - target).max(axis=2) <= 40).mean() > 0.9:
                return
            if self.screen.error:
                raise TrackingError(self.screen.error)
            if time.monotonic() > deadline:
                raise TrackingError(
                    "the projector display isn't showing the ShadowDesk page: bring the projector window "
                    "to the front, fullscreen (double-click it), and try again"
                )
            time.sleep(0.02)

    def _average_camera(self, cal: Calibration, n: int) -> np.ndarray:
        frames: list[np.ndarray] = []
        last_id, _ = self.camera.latest()
        deadline = time.monotonic() + 5
        while len(frames) < n:
            fid, frame = self.camera.latest()
            if frame is not None and fid != last_id:
                last_id = fid
                frames.append(to_gray(cal.warp(frame, self.scale)))
            elif time.monotonic() > deadline:
                raise TrackingError("the camera stopped delivering frames")
            else:
                time.sleep(0.005)
        return np.mean(frames, axis=0)

    def update_settings(self, values: dict[str, float]) -> None:
        limits = {
            "threshold": (0.05, 0.99),
            "min_area": (0.0, 0.2),
            "min_light": (0.0, 255.0),
            "finger_width": (5.0, 300.0),
            "chroma_tolerance": (0.01, 1.0),
            "max_shadow_ratio": (0.05, 0.95),
            "ignore_hand": (0, 1),
            "min_cutoff": (0.01, 20.0),
            "beta": (0.0, 1.0),
        }
        for name, value in values.items():
            if name not in limits:
                raise ValueError(f"unknown shadow setting {name!r}")
            lo, hi = limits[name]
            if not lo <= value <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")
        with self._lock:
            for name, value in values.items():
                if name in ("min_cutoff", "beta"):
                    for slot in self.slots:
                        setattr(slot.filter, name, float(value))
                elif name == "ignore_hand":
                    self.detector.settings.ignore_hand = bool(value)
                else:
                    setattr(self.detector.settings, name, float(value))

    # ---- per-frame work ----

    def process(self, frame: np.ndarray, cal: Calibration) -> Detection | None:
        """Warp, detect, smooth and emit for one camera frame."""
        warped = cal.warp(frame, self.scale)
        t = self.clock()
        if self.mode == "screen":
            detection = None
            if self.light is not None and not self._light_busy:
                expected = self._expected(t)
                if expected is not None:
                    with self._lock:
                        detection = self.detector.detect(warped, self.slots[0].last_tip, expected)
            return self._finish(warped, detection, cal, t)
        with self._lock:
            if self._auto_at is not None and t >= self._auto_at and self.detector.reference is None:
                self._capture = []
                self._auto_at = None
            capturing = self._capture
            if capturing is not None:
                capturing.append(warped)
                if len(capturing) >= REFERENCE_FRAMES:
                    self.detector.set_reference(make_reference(capturing))
                    self._references[self._view] = (self.detector.reference, self.detector.reference_color)
                    self._capture = None
                    self._note = None
                    for slot in self.slots:
                        slot.reset()
            has_reference = self.detector.reference is not None
            detection = None
            if has_reference and capturing is None:
                detection = self.detector.detect(warped, self.slots[0].last_tip)
                # The cached reference is the same array, so healing keeps it too.
                heal_reference(self.detector.reference, to_gray(warped))
        return self._finish(warped, detection, cal, t, frame)

    @property
    def filter(self) -> OneEuroFilter:
        """The first hand's smoothing (all hands share its settings)."""
        return self.slots[0].filter

    def _match(self, hands: list[Any], width: int) -> list[tuple[HandSlot, Any]]:
        """Pair this frame's hands with the hands being followed, nearest first,
        so each cursor stays with its own hand."""
        limit = MATCH_DISTANCE * width
        pairs = sorted(
            ((math.dist(slot.last_tip, hand.tip), i, j)
             for i, slot in enumerate(self.slots) if slot.last_tip is not None
             for j, hand in enumerate(hands)),
        )
        used_slots, used_hands, matched = set(), set(), []
        for d, i, j in pairs:
            if d <= limit and i not in used_slots and j not in used_hands:
                used_slots.add(i)
                used_hands.add(j)
                matched.append((self.slots[i], hands[j]))
        # New hands take free slots, the first hand first, once they show an open hand.
        free = [s for i, s in enumerate(self.slots) if i not in used_slots]
        self._waiting = 0
        for j, hand in enumerate(hands):
            if j in used_hands:
                continue
            opened = hand.skeleton is not None and hand.skeleton.gesture in OPEN_HAND
            if free and (opened or not self.require_open_hand):
                matched.append((free.pop(0), hand))
            else:
                self._waiting += 1
        return matched

    def _refine(self, frame: np.ndarray, cal: Calibration, hand: Any) -> tuple[float, float] | None:
        """The fingertip to a fraction of a projector pixel, from a full-resolution crop of the camera
        frame around it (the detection itself runs at a quarter of that, which cuts the tip short).
        None where it can't be improved: no fingertip (a pinch), the crop leaves the desk, or it
        doesn't look like a finger."""
        skel, ref = hand.skeleton, self.detector.reference
        finger = next((f for f in skel.fingers if f.tip == hand.tip), None) if skel is not None else None
        if finger is None or ref is None:
            return None
        s, settings = self.scale, self.detector.settings
        width = settings.finger_width
        size = int(round(width * 5)) | 1
        tx, ty = hand.tip[0] / s, hand.tip[1] / s
        x0, y0 = int(round(tx)) - size // 2, int(round(ty)) - size // 2
        pw, ph = cal.projector_size
        if x0 < 0 or y0 < 0 or x0 + size > pw or y0 + size > ph:
            return None
        shift = np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1.0]])
        seen = to_gray(cv2.warpPerspective(frame, shift @ cal.homography, (size, size), flags=cv2.INTER_LINEAR))
        # the reference photo is at detection size: bring the same patch up to full size
        expected = cv2.warpAffine(ref, np.array([[s, 0, s * x0], [0, s, s * y0]], np.float32), (size, size),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if float(np.median(expected)) < settings.min_light:
            return None
        got = refine_tip(seen / np.maximum(expected, 1.0), (tx - x0, ty - y0),
                         (finger.tip[0] - finger.mcp[0], finger.tip[1] - finger.mcp[1]), width)
        return None if got is None else (got[0] + x0, got[1] + y0)

    def _finish(self, warped: np.ndarray, detection: Detection | None, cal: Calibration, t: float,
                frame: np.ndarray | None = None) -> Detection | None:
        """Smooth, click and emit each hand for one frame, and record it. `frame` (the camera
        picture, page mode) lets each fingertip be re-measured at full resolution."""
        hands = detection.hands if detection is not None else []
        matched = self._match(hands, warped.shape[1])
        seen = {id(slot) for slot, _ in matched}
        w, h = cal.projector_size
        s = self.scale

        for slot, hand in matched:
            slot.last_tip = hand.tip
            point = (hand.tip[0] / s, hand.tip[1] / s)
            if frame is not None:
                with self._lock:
                    point = self._refine(frame, cal, hand) or point
            tip = slot.filter(point, t)
            skel = hand.skeleton
            pinch = None
            if skel is not None and skel.pinch and skel.pinch_point is not None:
                pinch = (skel.pinch_point[0] / s, skel.pinch_point[1] / s)
            self._emit_slot(slot, slot.clicker.update(t, tip, pinch), (w, h),
                            skel.gesture if skel else None, skel.side if skel else None)
            slot.info = {
                "source": slot.source, "gesture": skel.gesture if skel else None,
                "side": skel.side if skel else None, "fingers": len(skel.fingers) if skel else 0,
                "pressed": slot.clicker.pressed,
                "skeleton": skel.to_dict() if skel else None,
            }
        for slot, _ in matched:
            slot.missed = 0
        for slot in self.slots:
            if id(slot) not in seen and slot.last_tip is not None:
                # Hand not seen: let a held pinch release cleanly and hide; keep
                # the lock for a few frames so a dropped frame needs no new open hand.
                slot.missed += 1
                slot.filter.reset()
                if slot.visible:
                    self._emit_slot(slot, slot.clicker.update(t, None, None), (w, h), None, None)
                slot.info = None
                if slot.missed > LOCK_GRACE:
                    slot.reset()
        if self.mode == "page" and self.absorb:
            self._absorb_still(warped, detection, [hand for _, hand in matched])
        if self.mode == "page" and self.emit_shadow is not None:
            self._send_shadow(detection.mask if detection is not None else None, warped.shape[:2], t)

        first = self.slots[0]
        skel = detection.skeleton if detection is not None else None
        self._last = {
            "tip": [round(v, 1) for v in first.clicker._pos] if first.visible and first.clicker._pos else None,
            "edge": detection.edge if detection else None,
            "area": round(detection.area / s**2) if detection else 0,
            "ignored": detection.ignored if detection else 0,
            "gesture": skel.gesture if skel else None,
            "pinch": bool(skel and skel.pinch),
            "pressed": any(sl.clicker.pressed for sl in self.slots),
            "skeleton": skel.to_dict() if skel else None,
            "hands": [sl.info for sl in self.slots if sl.info],
            "waiting_for_open_hand": self._waiting if self.require_open_hand else 0,
        }
        self._store_debug(warped, detection)
        return detection

    def _send_shadow(self, mask: np.ndarray | None, shape: tuple[int, int], t: float) -> None:
        """Send the shadow map if it changed (at most every SHADOW_MAP_INTERVAL s)."""
        if t - self._shadow_at < SHADOW_MAP_INTERVAL:
            return
        grid = shadow_grid(mask, shape)
        if grid["bits"] == self._shadow_sent:
            return
        self._shadow_sent, self._shadow_at = grid["bits"], t
        self.emit_shadow(grid)

    def _absorb_still(self, warped: np.ndarray, detection: Detection | None, tracked: list[Any]) -> None:
        """Fold still, untracked dark shapes into the reference.

        A followed hand (and a margin around it) is never learned, however still
        it is; anything else dark that hasn't changed for ABSORB_FRAMES frames is
        part of the desk now (a window, a phone, a mug).
        """
        gray = to_gray(warped)
        prev, self._prev_gray = self._prev_gray, gray
        with self._lock:
            ref = self.detector.reference
            if ref is None or detection is None or prev is None or prev.shape != gray.shape:
                self._still_age = None
                return
            if self._still_age is None or self._still_age.shape != gray.shape:
                self._still_age = np.zeros(gray.shape, np.uint16)
            protect = np.zeros(gray.shape, np.uint8)
            for hand in tracked:
                cv2.drawContours(protect, [hand.contour], -1, 255, -1)
            if tracked:
                margin = max(3, int(self.detector.settings.finger_width * self.scale * 2)) | 1
                protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin)))
            candidate = (detection.mask > 0) & (protect == 0) & (np.abs(gray - prev) < 6)
            self._still_age[candidate] += 1
            self._still_age[~candidate] = 0
            learned = self._still_age >= ABSORB_FRAMES
            if learned.any():
                ref[learned] = gray[learned]
                self._still_age[learned] = 0

    def _emit_slot(self, slot: HandSlot, result: tuple[Any, bool], size: tuple[int, int],
                   gesture: str | None, side: str | None) -> None:
        pos, pressed = result
        if pos is None:
            if slot.visible:
                slot.visible = False
                self.emit(PointerEvent(x=None, y=None, visible=False, source=slot.source))
            slot.clicker.reset()
            return
        x = min(max(pos[0], 0.0), float(size[0]))
        y = min(max(pos[1], 0.0), float(size[1]))
        slot.visible = True
        self.emit(PointerEvent(x=x, y=y, visible=True, source=slot.source, pressed=pressed,
                               gesture=gesture, hand=side))

    def _hide(self) -> None:
        for slot in self.slots:
            if slot.visible:
                slot.visible = False
                self.emit(PointerEvent(x=None, y=None, visible=False, source=slot.source))
            slot.reset()

    def _run(self, stop: threading.Event) -> None:
        last_id = 0
        while not stop.is_set():
            frame_id, frame = self.camera.latest()
            if frame is None or frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = frame_id
            try:
                cal = self.check_ready()
                self.process(frame, cal)
            except (TrackingError, CalibrationError, ValueError) as exc:
                self._error = str(exc)
                self._hide()
                return
            self._fps.tick(self.clock())

    # ---- status and debug view ----

    def _store_debug(self, warped: np.ndarray, detection: Detection | None) -> None:
        view = warped if warped.ndim == 3 else cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        view = view.copy()
        if detection is not None:
            # Shadow red, fingers yellow, real-hand pixels (ignored) blue.
            def tint(where: np.ndarray, bgr: tuple[int, int, int]) -> None:
                view[where] = (0.45 * view[where] + 0.55 * np.array(bgr)).astype(np.uint8)

            tint(detection.mask > 0, (40, 40, 230))
            if detection.finger_mask is not None:
                tint(detection.finger_mask > 0, (0, 220, 255))
            if detection.hand_mask is not None:
                tint(detection.hand_mask & (detection.mask == 0), (230, 120, 30))
            if detection.contour is not None:
                cv2.drawContours(view, [detection.contour], -1, (0, 200, 0), 1)
            for skel in [hd.skeleton for hd in (detection.hands or []) if hd.skeleton is not None]:
                for p1, p2 in skel.bones:
                    pt1 = (round(p1[0]), round(p1[1]))
                    pt2 = (round(p2[0]), round(p2[1]))
                    cv2.line(view, pt1, pt2, (238, 211, 34), 2, cv2.LINE_AA)
                px, py = round(skel.palm[0]), round(skel.palm[1])
                cv2.circle(view, (px, py), 5, (238, 211, 34), -1)
                cv2.circle(view, (px, py), max(2, round(skel.palm_radius)), (238, 211, 34), 1, cv2.LINE_AA)
                wx, wy = round(skel.wrist[0]), round(skel.wrist[1])
                cv2.circle(view, (wx, wy), 4, (180, 180, 180), -1)
                for f in skel.fingers:
                    for jpt in (f.mcp, f.pip, f.dip):
                        jx, jy = round(jpt[0]), round(jpt[1])
                        cv2.circle(view, (jx, jy), 3, (255, 255, 255), -1)
                    tx, ty = round(f.tip[0]), round(f.tip[1])
                    cv2.circle(view, (tx, ty), 5, (0, 240, 255), -1)
                if skel.pinch and skel.pinch_point is not None:
                    ppx, ppy = round(skel.pinch_point[0]), round(skel.pinch_point[1])
                    cv2.circle(view, (ppx, ppy), 10, (0, 255, 128), 2, cv2.LINE_AA)
                    cv2.putText(view, "PINCH", (ppx + 12, ppy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 128), 1, cv2.LINE_AA)
            if detection.tip is not None:
                tx, ty = (round(v) for v in detection.tip)
                cv2.circle(view, (tx, ty), 7, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(view, (tx, ty), 2, (255, 255, 0), -1)
        with self._lock:
            self._debug_id += 1
            self._debug_frame = view
            self._debug = None

    def debug_jpeg(self) -> tuple[int, bytes | None]:
        with self._lock:
            frame_id, frame, cached = self._debug_id, self._debug_frame, self._debug
        if frame is None:
            return frame_id, None
        if cached is not None and cached[0] == frame_id:
            return cached
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = buf.tobytes() if ok else None
        if data is not None:
            with self._lock:
                self._debug = (frame_id, data)
        return frame_id, data

    def debug_id(self) -> int:
        with self._lock:
            return self._debug_id

    def status(self) -> dict[str, Any]:
        with self._lock:
            capturing = self._capture is not None or self._auto_at is not None
            if self.mode == "screen":
                has_reference = self.light is not None
            else:
                has_reference = self.detector.reference is not None
            settings = asdict(self.detector.settings)
        settings.update(min_cutoff=self.filter.min_cutoff, beta=self.filter.beta)
        try:
            self.check_ready()
            ready, not_ready = True, None
        except TrackingError as exc:
            ready, not_ready = False, str(exc)
        return {
            "running": self.running,
            "ready": ready,
            "not_ready": not_ready,
            "capturing_reference": capturing,
            "has_reference": has_reference,
            "fps": round(self._fps.fps(self.clock()), 1),
            "error": self._error,
            "note": self._note,
            "settings": settings,
            "mode": self.mode,
            "screen": None if self.screen is None else {
                "description": self.screen.description, "running": self.screen.running, "error": self.screen.error,
            },
            "light": {
                "measured": self.light is not None,
                "busy": self._light_busy,
                "progress": self._light_progress,
                "error": self._light_error,
                "warnings": self._light_warnings,
            },
            **(self._last if self.running else {"tip": None, "edge": None, "area": 0, "ignored": 0,
                                                 "hands": [], "pressed": False}),
        }
