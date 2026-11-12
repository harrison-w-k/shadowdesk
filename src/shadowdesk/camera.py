"""Camera capture: frame sources (live camera or recorded clip) and a
background reader with a frame-rate readout and driver controls.

Vision code never depends on this module's threads. It takes frames as arrays.
"""

import logging
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """A camera could not be opened or stopped delivering frames."""


# Driver controls the setup page can set. Values are passed to OpenCV as-is;
# what they mean (and whether they work at all) depends on the camera driver,
# so the API always reports what the driver reads back.
CONTROLS: dict[str, int] = {
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS,
    "focus": cv2.CAP_PROP_FOCUS,
    "gain": cv2.CAP_PROP_GAIN,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
}

# Common values for "manual" on DirectShow webcams. Not every driver honours
# them; the driver settings dialog is the fallback.
LOCK_PRESET: dict[str, float] = {"auto_exposure": 0.25, "auto_wb": 0, "autofocus": 0}


class FrameSource(Protocol):
    description: str

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def set_control(self, name: str, value: float) -> bool: ...
    def get_control(self, name: str) -> float | None: ...
    def open_driver_dialog(self) -> bool: ...
    def release(self) -> None: ...


def _backend() -> int:
    # DirectShow opens quickly on Windows and supports the driver settings dialog.
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def camera_names() -> list[str]:
    """Each camera's name, in the order OpenCV numbers them: camera i is names[i].

    OpenCV only knows numbers. On Windows its DirectShow backend numbers cameras in the order
    DirectShow lists them, so asking DirectShow for that list gives the names. Elsewhere, or if
    Windows won't say, the list is empty and cameras are shown by number.
    """
    if sys.platform != "win32":
        return []
    try:
        return _directshow_names()
    except Exception as exc:  # a name is a nicety: never let it stop the camera list
        log.warning("couldn't read camera names from DirectShow: %s", exc)
        return []


def _directshow_names() -> list[str]:
    # comtypes is already installed (pycaw needs it). Only the three DirectShow interfaces it
    # lacks are declared here, with just the methods used (a COM vtable is read in order, so
    # methods after the last one called can be left out).
    from ctypes import POINTER, byref, c_ulong, c_void_p

    import comtypes
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
    from comtypes.persist import IPropertyBag

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetClassID", (["out"], POINTER(GUID), "clsid")),  # IPersist
            COMMETHOD([], HRESULT, "IsDirty"),                                         # IPersistStream
            COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "stream")),
            COMMETHOD([], HRESULT, "Save", (["in"], c_void_p, "stream"), (["in"], c_ulong, "clear")),
            COMMETHOD([], HRESULT, "GetSizeMax", (["in"], c_void_p, "size")),
            COMMETHOD([], HRESULT, "BindToObject", (["in"], c_void_p, "bc"), (["in"], c_void_p, "left"),
                      (["in"], POINTER(GUID), "iid"), (["in"], c_void_p, "obj")),
            COMMETHOD([], HRESULT, "BindToStorage", (["in"], c_void_p, "bc"), (["in"], c_void_p, "left"),
                      (["in"], POINTER(GUID), "iid"), (["in"], POINTER(POINTER(IPropertyBag)), "obj")),
        ]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Next", (["in"], c_ulong, "count"),
                      (["in"], POINTER(POINTER(IMoniker)), "monikers"), (["in"], POINTER(c_ulong), "fetched")),
        ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [
            COMMETHOD([], HRESULT, "CreateClassEnumerator", (["in"], POINTER(GUID), "category"),
                      (["in"], POINTER(POINTER(IEnumMoniker)), "enum"), (["in"], c_ulong, "flags")),
        ]

    system_device_enum = GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")
    video_inputs = GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")
    try:
        comtypes.CoInitialize()  # server requests run on worker threads that haven't started COM
    except OSError:
        pass  # this thread already started COM another way: that works too
    devices = comtypes.CoCreateInstance(system_device_enum, ICreateDevEnum, comtypes.CLSCTX_INPROC_SERVER)
    enum = POINTER(IEnumMoniker)()
    devices.CreateClassEnumerator(byref(video_inputs), byref(enum), 0)
    names: list[str] = []
    if not enum:  # no video devices at all (DirectShow answers "nothing" rather than an empty list)
        return names
    while True:
        moniker, fetched = POINTER(IMoniker)(), c_ulong()
        enum.Next(1, byref(moniker), byref(fetched))
        if not fetched.value:
            return names
        bag = POINTER(IPropertyBag)()
        moniker.BindToStorage(None, None, byref(IPropertyBag._iid_), byref(bag))
        names.append(str(bag.Read("FriendlyName", pErrorLog=None)))


class CameraSource:
    """A live camera opened through OpenCV."""

    def __init__(self, index: int, width: int | None = None, height: int | None = None) -> None:
        cap = cv2.VideoCapture(index, _backend())
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"camera {index} could not be opened (not connected, or in use by another app?)"
            )
        # Many webcams default to an uncompressed format that caps 1080p at a
        # few fps over USB; MJPG gets the full frame rate.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap = cap
        names = camera_names()
        self.description = f"camera {index} ({names[index]})" if index < len(names) else f"camera {index}"

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._cap.read()

    def set_control(self, name: str, value: float) -> bool:
        return bool(self._cap.set(CONTROLS[name], float(value)))

    def get_control(self, name: str) -> float | None:
        return float(self._cap.get(CONTROLS[name]))

    def open_driver_dialog(self) -> bool:
        return bool(self._cap.set(cv2.CAP_PROP_SETTINGS, 1))

    def release(self) -> None:
        self._cap.release()


class VideoFileSource:
    """A recorded clip, played at its own frame rate and looped."""

    def __init__(self, path: str, loop: bool = True) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"video file {path!r} could not be opened")
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._period = 1.0 / fps if fps and fps > 0 else 1.0 / 30
        self._next = 0.0
        self._cap = cap
        self._loop = loop
        self.description = f"clip {path}"

    def read(self) -> tuple[bool, np.ndarray | None]:
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next = time.monotonic() + self._period
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return ok, frame

    def set_control(self, name: str, value: float) -> bool:
        return False

    def get_control(self, name: str) -> float | None:
        return None

    def open_driver_dialog(self) -> bool:
        return False

    def release(self) -> None:
        self._cap.release()


SourceFactory = Callable[[int, int | None, int | None], FrameSource]


class FpsMeter:
    """Frames per second over a sliding window of recent frame times."""

    def __init__(self, window: float = 2.0) -> None:
        self.window = window
        self._times: deque[float] = deque()

    def tick(self, now: float) -> None:
        self._times.append(now)
        while self._times and now - self._times[0] > self.window:
            self._times.popleft()

    def fps(self, now: float) -> float:
        # A stalled camera reads as 0 fps rather than its last good rate.
        if len(self._times) < 2 or now - self._times[-1] > 1.0:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


def frame_brightness(frame: np.ndarray) -> dict[str, float]:
    """Mean brightness (0-255) and the fraction of clipped-white pixels."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = gray[::4, ::4]
    return {
        "mean": round(float(small.mean()), 1),
        "clipped": round(float((small >= 250).mean()), 4),
    }


def _probe_one(index: int, factory: SourceFactory) -> dict[str, Any]:
    try:
        source = factory(index, None, None)
    except CameraError as exc:
        return {"index": index, "ok": False, "error": str(exc)}
    try:
        ok, frame = source.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            return {"index": index, "ok": True, "width": w, "height": h}
        return {"index": index, "ok": False, "error": "opened but returned no frame"}
    finally:
        source.release()


def probe_cameras(
    indices: range | list[int] = range(5), factory: SourceFactory = CameraSource, timeout: float = 8.0
) -> list[dict[str, Any]]:
    """Try each camera index in turn and report which ones deliver a frame.

    Probes run one at a time: opening a virtual camera (NVIDIA Broadcast,
    OBS) while its real camera is being opened can make both fail. Some
    virtual cameras take 20 s or more to fail, so each probe gets `timeout`
    seconds and is reported as not answering after that.
    """
    results = []
    names = camera_names()
    for index in indices:
        box: dict[str, Any] = {}
        # Daemon thread: a stuck driver must not keep the app from exiting.
        t = threading.Thread(target=lambda i=index: box.update(_probe_one(i, factory)), daemon=True)
        t.start()
        t.join(timeout)
        result = box or {"index": index, "ok": False,
                         "error": f"no answer within {timeout:g} s (a virtual camera, or a busy driver)"}
        result["name"] = names[index] if index < len(names) else None
        results.append(result)
    return results


class CameraManager:
    """Owns the open camera and reads it on a background thread."""

    MAX_FAILED_READS = 30

    def __init__(self, factory: SourceFactory = CameraSource, clock: Callable[[], float] = time.monotonic) -> None:
        self._factory = factory
        self._clock = clock
        self._lock = threading.Lock()  # guards the fields below
        # Driver calls (set/get controls) are run by the reader thread between
        # frames, so only one thread ever touches the capture object.
        self._calls: queue.Queue[tuple[Callable[[FrameSource], Any], Future]] = queue.Queue()
        self._source: FrameSource | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._index: int | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._jpeg: tuple[int, bytes] | None = None
        self._fps = FpsMeter()
        self._error: str | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._source is not None

    def open(self, index: int, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        self.close()
        source = self._factory(index, width, height)  # raises CameraError
        with self._lock:
            self._source = source
            self._index = index
            self._frame = None
            self._frame_id = 0
            self._jpeg = None
            self._fps = FpsMeter()
            self._error = None
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(source, self._stop), name="camera-reader", daemon=True
            )
            self._thread.start()
        return self.status()

    def close(self) -> None:
        with self._lock:
            source, thread, stop = self._source, self._thread, self._stop
            self._source = None
            self._thread = None
            self._index = None
            self._frame = None
            self._jpeg = None
            stop.set()
        if thread is not None:
            thread.join(timeout=3)
        if source is not None:
            source.release()
        while not self._calls.empty():
            _, fut = self._calls.get_nowait()
            fut.set_exception(CameraError("camera was closed"))

    def _run(self, source: FrameSource, stop: threading.Event) -> None:
        failures = 0
        while not stop.is_set():
            self._run_pending_calls(source)
            ok, frame = source.read()
            if not ok or frame is None:
                failures += 1
                if failures >= self.MAX_FAILED_READS:
                    with self._lock:
                        self._error = f"{source.description} stopped delivering frames (unplugged?)"
                    return
                time.sleep(0.01)
                continue
            failures = 0
            with self._lock:
                if stop.is_set():  # closed while this read was in flight
                    return
                self._frame = frame
                self._frame_id += 1
                self._fps.tick(self._clock())

    def _run_pending_calls(self, source: FrameSource) -> None:
        while True:
            try:
                fn, fut = self._calls.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn(source))
            except Exception as exc:
                fut.set_exception(exc)

    def _call(self, fn: Callable[[FrameSource], Any]) -> Any:
        """Run fn(source) on the reader thread and wait for the result."""
        with self._lock:
            source, thread = self._source, self._thread
        if source is None:
            raise CameraError("no camera is open")
        if thread is None or not thread.is_alive():
            return fn(source)  # reader has stopped; nothing else is using the source
        fut: Future = Future()
        self._calls.put((fn, fut))
        return fut.result(timeout=5)

    def latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._frame_id, self._frame

    def jpeg(self, quality: int = 80) -> tuple[int, bytes | None]:
        """The latest frame as JPEG, encoded once per frame."""
        frame_id, frame = self.latest()
        if frame is None:
            return frame_id, None
        with self._lock:
            if self._jpeg is not None and self._jpeg[0] == frame_id:
                return self._jpeg
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return frame_id, None
        data = buf.tobytes()
        with self._lock:
            self._jpeg = (frame_id, data)
        return frame_id, data

    def status(self) -> dict[str, Any]:
        with self._lock:
            source, index, frame = self._source, self._index, self._frame
            frames, error = self._frame_id, self._error
            fps = self._fps.fps(self._clock())
        status: dict[str, Any] = {
            "open": source is not None,
            "index": index,
            "description": source.description if source else None,
            "frames": frames,
            "fps": round(fps, 1),
            "error": error,
            "width": None,
            "height": None,
            "brightness": None,
        }
        if frame is not None:
            status["height"], status["width"] = frame.shape[:2]
            status["brightness"] = frame_brightness(frame)
        return status

    def read_controls(self) -> dict[str, float | None]:
        return self._call(lambda source: {name: source.get_control(name) for name in CONTROLS})

    def set_controls(self, values: dict[str, float]) -> dict[str, Any]:
        """Apply driver controls, then report what the driver accepted and reads back."""
        unknown = set(values) - set(CONTROLS)
        if unknown:
            raise ValueError(f"unknown camera controls: {', '.join(sorted(unknown))}")
        accepted = self._call(
            lambda source: {name: source.set_control(name, value) for name, value in values.items()}
        )
        return {"accepted": accepted, "controls": self.read_controls()}

    def open_driver_dialog(self) -> bool:
        return self._call(lambda source: source.open_driver_dialog())

    def probe(self, indices: range = range(5)) -> list[dict[str, Any]]:
        """Probe cameras without disturbing the one already open."""
        with self._lock:
            open_index = self._index
        others = [i for i in indices if i != open_index]
        found = {c["index"]: c for c in probe_cameras(others, self._factory)}
        if open_index in indices:
            st = self.status()
            names = camera_names()
            found[open_index] = {"index": open_index, "ok": True, "in_use": True,
                                 "width": st["width"], "height": st["height"],
                                 "name": names[open_index] if open_index < len(names) else None}
        return [found[i] for i in indices]
