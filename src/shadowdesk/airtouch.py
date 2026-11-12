"""Airtouch: mid-air swipes seen by the computer's webcam (not the projector's camera).

Wave a hand across the webcam's view and the swipe becomes an action: swipe left, right, up
or down. Plain OpenCV, no model and no extra install: it tracks the moving blob between
frames and fires when it travels far and fast in a straight line. Slow movement (leaning,
turning your head), movement that fills the whole picture (the room's light changing) and
wobbly paths do not count.

Left and right are the person's own (the picture is mirrored, like a mirror). The detector
takes frames and returns names, so it is tested offline with synthetic frames.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from shadowdesk.camera import CameraError, CameraSource

log = logging.getLogger(__name__)

GESTURES = {"swipe_left": "Swipe left", "swipe_right": "Swipe right",
            "swipe_up": "Swipe up", "swipe_down": "Swipe down"}


class SwipeDetector:
    """Frames in, "swipe_left" / "swipe_right" / "swipe_up" / "swipe_down" (or None) out."""

    def __init__(self, size: tuple[int, int] = (160, 120), diff_threshold: int = 25,
                 min_area: float = 0.02, max_area: float = 0.4,
                 min_travel: float = 0.35, window: float = 0.7, gap: float = 0.25, cooldown: float = 1.0,
                 min_points: int = 4) -> None:
        self.size = size                    # frames are shrunk to this first: speed and noise
        self.diff_threshold = diff_threshold  # grey levels a pixel must change to count as moving
        self.min_area, self.max_area = min_area, max_area  # hand-and-arm sized, as a share of the picture
        self.min_travel = min_travel        # how far across the picture (0 to 1) a swipe must go...
        self.window = window                # ...within this many seconds
        self.gap = gap                      # no movement for this long ends a track
        self.cooldown = cooldown            # after a swipe, ignore movement for this long
        self.min_points = min_points        # frames of movement a swipe needs (a fast hand is in few of them)
        self.last_area = 0.0                # share of the picture the biggest moving blob covered (for tuning)
        self.reset()

    @property
    def track(self) -> tuple[tuple[float, float, float], ...]:
        """The moving hand's recent positions: (time, across, down), across and down from 0 to 1, mirrored."""
        return tuple(self._track)

    def reset(self) -> None:
        self._prev: np.ndarray | None = None
        self._track: deque[tuple[float, float, float]] = deque()
        self._quiet_until = 0.0

    def _blob(self, frame: np.ndarray) -> tuple[float, float] | None:
        """Where the moving hand is (0 to 1 across and down), or None if nothing hand-sized moves."""
        grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(cv2.resize(grey, self.size, interpolation=cv2.INTER_AREA), (5, 5), 0)
        grey = cv2.flip(grey, 1)  # a mirror: your right hand moves right on screen
        prev, self._prev = self._prev, grey
        if prev is None:
            return None
        moving = (cv2.absdiff(prev, grey) > self.diff_threshold).astype(np.uint8)
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        moving = cv2.dilate(moving, np.ones((9, 9), np.uint8))  # a fast hand leaves two edges: join them
        contours, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        area = self.last_area = cv2.contourArea(biggest) / (self.size[0] * self.size[1])
        if not self.min_area <= area <= self.max_area:
            return None
        m = cv2.moments(biggest)
        return m["m10"] / m["m00"] / self.size[0], m["m01"] / m["m00"] / self.size[1]

    def update(self, t: float, frame: np.ndarray) -> str | None:
        blob = self._blob(frame)
        if self._track and t - self._track[-1][0] > self.gap:
            self._track.clear()
        if blob is None or t < self._quiet_until:
            return None
        self._track.append((t, *blob))
        while t - self._track[0][0] > self.window:
            self._track.popleft()
        if len(self._track) < self.min_points:
            return None
        (_, x0, y0), (_, x1, y1) = self._track[0], self._track[-1]
        dx, dy = x1 - x0, y1 - y0
        major, minor = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        if major < self.min_travel or minor > 0.5 * major:
            return None
        self._track.clear()
        self._quiet_until = t + self.cooldown
        if abs(dx) >= abs(dy):
            return "swipe_right" if dx > 0 else "swipe_left"
        return "swipe_down" if dy > 0 else "swipe_up"


class AirTouch:
    """Reads the webcam in a thread of its own and reports each swipe to `on_gesture`."""

    FRAME_PAUSE = 0.02  # seconds between reads: plenty of frames for swipes, light on the CPU
    # A webcam read can block for good (the driver stops answering) instead of failing, so the
    # read loop can't notice; status() does: no picture for this long means the webcam is stuck.
    STALL_AFTER = 4.0

    def __init__(self, on_gesture: Callable[[str], None],
                 source_factory: Callable[[int, int | None, int | None], Any] = CameraSource,
                 detector_factory: Callable[[], SwipeDetector] = SwipeDetector,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.on_gesture = on_gesture
        self._factory, self._detector_factory, self._clock = source_factory, detector_factory, clock
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.camera: int | None = None
        self.error: str | None = None
        self.last: dict[str, Any] | None = None
        # The latest webcam picture and the hand's recent path, for the Airtouch page. The webcam
        # can only be open once, so the page watches it through here rather than opening it too.
        self._view: tuple[int, np.ndarray, list[tuple[float, float]]] | None = None
        self._view_id = 0
        self._source: Any = None          # the open webcam, so stop() can let go of a stuck one
        self._name = ""                   # the webcam's name, for messages
        self._since = 0.0                 # when the last picture (or the start) was, time.monotonic()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, index: int) -> None:
        self.stop()
        with self._lock:
            self._stop = threading.Event()
            self.camera, self.error = index, None
            self._since = time.monotonic()
            self._thread = threading.Thread(target=self._run, args=(index, self._stop), daemon=True, name="airtouch")
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
            source, self._source = self._source, None
            self._stop.set()
        if thread is not None:
            thread.join(timeout=3)
            if thread.is_alive() and source is not None:
                # Stuck inside a read: releasing the webcam from here ends that read, so the
                # webcam is free to open again (the camera page closes its camera the same way).
                source.release()
                thread.join(timeout=2)

    def _run(self, index: int, stop: threading.Event) -> None:
        try:
            source = self._factory(index, 640, 480)
        except CameraError as exc:
            self.error = str(exc)
            return
        with self._lock:
            if stop.is_set():  # stopped while the webcam was opening
                source.release()
                return
            self._source, self._name = source, getattr(source, "description", f"camera {index}")
        detector, failures = self._detector_factory(), 0
        try:
            while not stop.is_set():
                ok, frame = source.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        self.error = f"{self._name} stopped delivering frames (unplugged, or another app took it?)"
                        return
                    time.sleep(0.05)
                    continue
                failures = 0
                self._since = time.monotonic()
                gesture = detector.update(self._clock(), frame)
                self._view_id += 1
                self._view = (self._view_id, frame, [(x, y) for _, x, y in detector.track])
                if gesture is not None:
                    self.last = {"gesture": gesture, "time": time.time()}
                    self.on_gesture(gesture)
                stop.wait(self.FRAME_PAUSE)
        finally:
            source.release()
            self._view = None

    def frame_id(self) -> int:
        """Goes up by one with every webcam picture (0 while there is none)."""
        view = self._view
        return view[0] if view is not None else 0

    def jpeg(self) -> tuple[int, bytes | None]:
        """The latest webcam picture as a JPEG, mirrored like the swipes, with the hand's path drawn on."""
        view = self._view
        if view is None:
            return 0, None
        frame_id, frame, path = view
        picture = cv2.flip(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), 1)
        h, w = picture.shape[:2]
        points = np.array([(x * w, y * h) for x, y in path], np.int32)
        if len(points) > 1:
            cv2.polylines(picture, [points], False, (255, 211, 143), 4, cv2.LINE_AA)
        if len(points):
            cv2.circle(picture, tuple(int(v) for v in points[-1]), 10, (255, 211, 143), -1, cv2.LINE_AA)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return frame_id, data.tobytes() if ok else None

    def status(self) -> dict[str, Any]:
        running, error = self.running, self.error
        if running and error is None and time.monotonic() - self._since > self.STALL_AFTER:
            name = self._name or f"camera {self.camera}"
            error = (f"{name} isn't sending pictures. Another app may be using it, or it may need "
                     "unplugging and plugging back in; then press Stop and Start.")
        return {"running": running, "camera": self.camera, "error": error, "last": self.last}
