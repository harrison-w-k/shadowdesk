"""Screen capture of the projector display: what the projector is showing now.

When applications (not ShadowDesk's own page) are on the projector, the shadow
detector can't use a fixed reference photo of the desk. Instead it predicts
how the desk should look from what is being displayed, which this module
captures. Frames are kept for about a second so the detector can line them up
with the camera, which lags the screen by a frame or more.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np


class ScreenError(RuntimeError):
    """The projector display can't be found or captured."""


def list_screens() -> list[dict[str, Any]]:
    """Displays Windows knows about, numbered as mss numbers them (1 = first)."""
    import mss

    with mss.MSS() as sct:
        screens = []
        for i, m in enumerate(sct.monitors[1:], start=1):
            uid = m.get("unique_id") or ""
            # The display's model code sits in its device id: DISPLAY#<model>#...
            model = uid.split("#")[1] if uid.count("#") >= 2 else ""
            screens.append({
                "index": i, "left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"],
                "primary": bool(m.get("is_primary")), "name": m.get("name") or f"Display {i}", "model": model,
            })
        return screens


def pick_projector_screen(screens: list[dict[str, Any]], width: int, height: int) -> int | None:
    """The one non-primary display at the projector's size, if there's exactly one."""
    matches = [s for s in screens if (s["width"], s["height"]) == (width, height) and not s["primary"]]
    return matches[0]["index"] if len(matches) == 1 else None


Grabber = Callable[[], np.ndarray]


def mss_grabber(index: int) -> Callable[[], Grabber]:
    """A factory that, called on the capture thread, returns a grab function.

    mss handles are tied to the thread that made them, so the handle is made
    inside the capture thread.
    """

    def make() -> Grabber:
        import mss

        sct = mss.MSS()
        monitor = sct.monitors[index]
        return lambda: np.asarray(sct.grab(monitor))[:, :, :3]

    return make


class ScreenCapture:
    """Grabs a display on a background thread and keeps recent frames.

    Frames are stored resized to `size` (the detection resolution), so they
    line up pixel for pixel with the warped camera frames.
    """

    def __init__(
        self,
        make_grabber: Callable[[], Grabber],
        size: tuple[int, int],
        keep: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        description: str = "display",
    ) -> None:
        self._make_grabber = make_grabber
        self.size = size
        self.keep = keep
        self.clock = clock
        self.description = description
        self._lock = threading.Lock()
        self._frames: deque[tuple[float, int, np.ndarray]] = deque()
        self._next_id = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), name="screen-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None

    def add(self, frame: np.ndarray, t: float | None = None) -> None:
        """Store one full-size frame (the capture thread calls this; tests can too)."""
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        t = self.clock() if t is None else t
        with self._lock:
            self._frames.append((t, self._next_id, small))
            self._next_id += 1
            while self._frames and t - self._frames[0][0] > self.keep:
                self._frames.popleft()

    def _run(self, stop: threading.Event) -> None:
        try:
            grab = self._make_grabber()
            while not stop.is_set():
                self.add(grab())
        except Exception as exc:  # a display unplugged mid-run, a driver error
            self.error = f"screen capture of {self.description} failed: {exc}"

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._frames[-1][2] if self._frames else None

    def frames_since(self, t0: float) -> list[tuple[int, np.ndarray]]:
        """(id, frame) for frames captured at or after t0, plus the one just before it,
        which was still on screen at t0."""
        with self._lock:
            frames = list(self._frames)
        before = [f for f in frames if f[0] < t0]
        after = [f for f in frames if f[0] >= t0]
        chosen = ([before[-1]] if before else []) + after
        return [(fid, img) for _, fid, img in chosen]
