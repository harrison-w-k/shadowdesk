"""Things ShadowDesk does to the computer.

Every effect on the computer goes through `perform`, which honours a dry-run
flag: in dry run it only logs what it would do. Nothing else in ShadowDesk
sends keys or starts programs.
"""

import logging
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from shadowdesk import arduino
from shadowdesk.keys import EXTENDED, key_code, parse_shortcut
from shadowdesk.zones import HTTP_ACTIONS, validate_action

log = logging.getLogger(__name__)


class ActionError(RuntimeError):
    """An action can't be performed (wrong platform, Windows refused it...)."""


# Windows virtual-key codes for the media keys.
MEDIA_VK = {
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next": 0xB0,
    "previous": 0xB1,
    "play_pause": 0xB3,
}


def _press_keys(keys: list[tuple[int, bool]]) -> None:
    """Hold each (key code, extended) down in order, then release in reverse."""
    if sys.platform != "win32":
        raise ActionError("pressing keys is only supported on Windows")
    import ctypes

    user32 = ctypes.windll.user32
    keyeventf_extendedkey, keyeventf_keyup = 0x0001, 0x0002
    for vk, ext in keys:
        user32.keybd_event(vk, 0, keyeventf_extendedkey if ext else 0, 0)
    for vk, ext in reversed(keys):
        user32.keybd_event(vk, 0, (keyeventf_extendedkey if ext else 0) | keyeventf_keyup, 0)


def _press_key(vk: int) -> None:
    """Press and release one media key."""
    _press_keys([(vk, True)])


def _open_url(url: str) -> None:
    if not webbrowser.open(url):
        raise ActionError(f"no web browser could open {url}")


def _open_path(path: str) -> None:
    if not Path(path).exists():
        raise ActionError(f"{path} doesn't exist (moved, or on a drive that isn't connected?)")
    if sys.platform != "win32":
        raise ActionError("opening apps and files is only supported on Windows")
    os.startfile(path)  # what double-clicking it in Explorer does; no shell, no arguments


HTTP_TIMEOUT = 5.0  # seconds: a lamp that doesn't answer shouldn't hang the desk


def _call_address(method: str, url: str) -> None:
    """Ask a device (smart plug, lamp, webhook) to do its thing; ActionError if it can't be reached."""
    request = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as reply:  # raises HTTPError for 4xx / 5xx
            reply.read(1024)
    except urllib.error.HTTPError as exc:
        raise ActionError(f"{url} answered {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, OSError) as exc:  # unreachable, refused, timed out
        raise ActionError(f"couldn't reach {url}: {getattr(exc, 'reason', exc)}") from exc


def set_master_volume(level: float, dry_run: bool) -> str:
    """Set the speakers' master volume (0 to 1), or in dry run just log it."""
    level = min(max(float(level), 0.0), 1.0)
    if dry_run:
        log.info("dry run: would set the volume to %d%%", round(level * 100))
        return f"dry run: volume {round(level * 100)}%"
    if sys.platform != "win32":
        raise ActionError("setting the volume is only supported on Windows")
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        comtypes.CoInitialize()  # this thread's own COM, as in media.read_volume
        try:
            AudioUtilities.GetSpeakers().EndpointVolume.SetMasterVolumeLevelScalar(level, None)
        finally:
            comtypes.CoUninitialize()
    except ImportError as exc:
        raise ActionError("setting the volume needs pycaw (uv sync)") from exc
    except Exception as exc:  # no speakers, a COM hiccup
        raise ActionError(f"couldn't set the volume: {exc}") from exc
    return f"volume {round(level * 100)}%"


def describe(action: dict[str, Any]) -> str:
    action = validate_action(action)
    kind = action["type"]
    if kind in HTTP_ACTIONS:
        return f"{kind[5:].upper()} {action['url']}"
    if kind == "arduino":
        return f"Arduino {action['command']}"
    if kind == "media":
        return f"media key {action['key']}"
    if kind == "keys":
        return f"shortcut {action['keys']}"
    if kind == "open_url":
        return f"open {action['url']}"
    if kind == "open":
        return f"open {action['path']}"
    if kind == "scene":
        return f"switch to scene {action['scene']}"
    return kind


def perform(action: dict[str, Any], dry_run: bool) -> str:
    """Do one action, or in dry run just log it. Returns what was (or would be) done."""
    action = validate_action(action)  # unknown types are refused, never skipped
    what = describe(action)
    if dry_run:
        log.info("dry run: would do %s", what)
        return f"dry run: {what}"
    kind = action["type"]
    if kind == "media":
        _press_key(MEDIA_VK[action["key"]])
    elif kind == "keys":
        _press_keys([(key_code(k), k in EXTENDED) for k in parse_shortcut(action["keys"])])
    elif kind == "open_url":
        _open_url(action["url"])
    elif kind == "open":
        _open_path(action["path"])
    elif kind in HTTP_ACTIONS:
        _call_address(kind[5:].upper(), action["url"])
    elif kind == "arduino":
        try:
            what = f"Arduino {action['command']} ({arduino.link.send(action['command'])})"
        except arduino.ArduinoError as exc:
            raise ActionError(str(exc)) from exc
    elif kind == "scene":
        # Changes ShadowDesk, not the computer: the server switches scenes itself.
        raise ActionError("scene switches are handled by the server, not perform()")
    else:  # validate_action knows a type this function doesn't: a bug, not a silent no-op
        raise ActionError(f"no handler for action type {kind!r}")
    log.info("did %s", what)
    return what


# ---- hands driving the Windows mouse and windows ----

Rect = tuple[int, int, int, int]  # x, y, width, height in screen pixels

# Windows that are the desktop or taskbar, not something to move.
_NOT_WINDOWS = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


class WindowsInput:
    """The real mouse and windows, through the Win32 API."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise ActionError("controlling the mouse and windows is only supported on Windows")
        import ctypes
        from ctypes import wintypes

        try:  # physical pixels, matching the screen capture's display positions
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

        class INPUT(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [("mi", MOUSEINPUT)]
            _anonymous_ = ("u",)
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self._c, self._w, self._MI, self._IN = ctypes, wintypes, MOUSEINPUT, INPUT
        self._u = ctypes.windll.user32

    def _send(self, flags: int, dx: int = 0, dy: int = 0) -> None:
        inp = self._IN(type=0, mi=self._MI(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0))
        if self._u.SendInput(1, self._c.byref(inp), self._c.sizeof(inp)) != 1:
            raise ActionError("Windows refused the mouse input (is an admin window in front?)")

    def cursor(self) -> tuple[int, int]:
        pt = self._w.POINT()
        self._u.GetCursorPos(self._c.byref(pt))
        return pt.x, pt.y

    def move(self, x: int, y: int) -> None:
        vx, vy, vw, vh = (self._u.GetSystemMetrics(i) for i in (76, 77, 78, 79))  # the whole virtual desktop
        self._send(0x0001 | 0x8000 | 0x4000,  # MOVE | ABSOLUTE | VIRTUALDESK
                   round((x - vx) * 65535 / max(vw - 1, 1)), round((y - vy) * 65535 / max(vh - 1, 1)))

    def button(self, down: bool) -> None:
        self._send(0x0002 if down else 0x0004)  # LEFTDOWN / LEFTUP

    def window_at(self, x: int, y: int) -> int | None:
        hwnd = self._u.WindowFromPoint(self._w.POINT(x, y))
        hwnd = self._u.GetAncestor(hwnd, 2) if hwnd else None  # GA_ROOT: the top-level window
        if not hwnd:
            return None
        cls = self._c.create_unicode_buffer(64)
        self._u.GetClassNameW(hwnd, cls, 64)
        return None if cls.value in _NOT_WINDOWS else hwnd

    def window_rect(self, hwnd: int) -> Rect:
        r = self._w.RECT()
        self._u.GetWindowRect(hwnd, self._c.byref(r))
        return r.left, r.top, r.right - r.left, r.bottom - r.top

    def set_window_rect(self, hwnd: int, rect: Rect) -> None:
        if self._u.IsZoomed(hwnd):
            self._u.ShowWindow(hwnd, 9)  # SW_RESTORE: a maximised window can't be resized
        self._u.SetWindowPos(hwnd, 0, *rect, 0x0014)  # SWP_NOZORDER | SWP_NOACTIVATE

    def window_title(self, hwnd: int) -> str:
        buf = self._c.create_unicode_buffer(256)
        self._u.GetWindowTextW(hwnd, buf, 256)
        return buf.value


class DryRunInput:
    """Logs what the mouse and windows would do."""

    def __init__(self) -> None:
        self._pos = (0, 0)
        self._rects: dict[int, Rect] = {1: (100, 100, 800, 600)}

    def cursor(self) -> tuple[int, int]:
        return self._pos

    def move(self, x: int, y: int) -> None:
        self._pos = (x, y)

    def button(self, down: bool) -> None:
        log.info("dry run: left button %s at %d, %d", "down" if down else "up", *self._pos)

    def window_at(self, x: int, y: int) -> int | None:
        return 1

    def window_rect(self, hwnd: int) -> Rect:
        return self._rects[hwnd]

    def set_window_rect(self, hwnd: int, rect: Rect) -> None:
        self._rects[hwnd] = rect
        log.info("dry run: window to %s", rect)

    def window_title(self, hwnd: int) -> str:
        return "dry-run window"


class DeskControl:
    """Lets the hands on the desk work the computer's mouse and windows.

    - One hand: its pointer moves the cursor on the projector display and a
      pinch holds the left button, so pinching a title bar drags a window and
      pinching an edge resizes it, as with a mouse.
    - Two hands pinching on a window: spreading them scales it, moving them
      moves it.

    Off until enabled. Only hands count (the mouse on the projector page is
    the real mouse already). The button is released whenever the hand that
    holds it goes, and on disable. Moving the real mouse pauses control for
    `yield_time` seconds, so the person at the computer can always take over.
    """

    def __init__(self, make_input: Callable[[], Any], yield_time: float = 1.5, user_move_px: float = 25,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._make_input = make_input
        self.yield_time = yield_time
        self.user_move_px = user_move_px
        self.clock = clock
        self._lock = threading.Lock()
        self._io: Any = None
        self._display: dict[str, Any] | None = None
        self._projector = (1, 1)
        self._hands: dict[str, tuple[float, float, bool]] = {}  # source -> x, y, pressed (projector px)
        self.down = False
        self._last_set: tuple[int, int] | None = None
        self._yield_until = 0.0
        self._user_pos: tuple[int, int] | None = None
        self._resize: dict[str, Any] | None = None
        self.last_window: str | None = None

    @property
    def enabled(self) -> bool:
        return self._display is not None

    def enable(self, display: dict[str, Any], projector_size: tuple[int, int]) -> None:
        with self._lock:
            if self._io is None:
                self._io = self._make_input()
            self._display = display
            self._projector = projector_size
            self._hands.clear()
            self._last_set = None
            self._resize = None

    def disable(self) -> None:
        with self._lock:
            self._release()
            self._display = None
            self._hands.clear()
            self._resize = None

    def _release(self) -> None:
        if self.down and self._io is not None:
            self._io.button(False)
        self.down = False

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        d = self._display
        return (round(d["left"] + x * d["width"] / self._projector[0]),
                round(d["top"] + y * d["height"] / self._projector[1]))

    def handle(self, event: Any) -> None:
        if not event.source.startswith("shadow"):
            return
        with self._lock:
            if self._display is None:
                return
            if event.visible:
                self._hands[event.source] = (event.x, event.y, event.pressed)
            else:
                self._hands.pop(event.source, None)
            pinching = [h for h in self._hands.values() if h[2]]
            if len(pinching) >= 2:
                self._two_hands(pinching[:2])
                return
            self._resize = None
            # The hand that pinches drives the cursor; otherwise the first hand.
            src = next((s for s, h in self._hands.items() if h[2]), None) or \
                ("shadow" if "shadow" in self._hands else next(iter(self._hands), None))
            if src is None:
                self._release()
                return
            x, y, pressed = self._hands[src]
            self._one_hand(self.to_screen(x, y), pressed)

    def _one_hand(self, pos: tuple[int, int], pressed: bool) -> None:
        io, now = self._io, self.clock()
        if self._user_pos is not None and now >= self._yield_until:
            self._user_pos = self._last_set = None  # the person let go: the hand takes over again
        if not self.down and self._last_set is not None:
            cur = io.cursor()
            if now < self._yield_until:
                if cur != self._user_pos:  # still using the real mouse
                    self._user_pos = cur
                    self._yield_until = now + self.yield_time
                return
            if math.dist(cur, self._last_set) > self.user_move_px:
                self._user_pos = cur
                self._yield_until = now + self.yield_time
                return
        io.move(*pos)
        self._last_set = pos
        if pressed and not self.down:
            io.button(True)
            self.down = True
        elif not pressed and self.down:
            io.button(False)
            self.down = False

    def _two_hands(self, hands: list[tuple[float, float, bool]]) -> None:
        (ax, ay), (bx, by) = self.to_screen(*hands[0][:2]), self.to_screen(*hands[1][:2])
        mid, dist = ((ax + bx) / 2, (ay + by) / 2), max(math.dist((ax, ay), (bx, by)), 1.0)
        if self._resize is None:
            self._release()  # one-hand dragging stops when the second hand joins
            hwnd = self._io.window_at(round(mid[0]), round(mid[1]))
            if hwnd is None:
                self._resize = {"hwnd": None}
                return
            self._resize = {"hwnd": hwnd, "rect": self._io.window_rect(hwnd), "mid": mid, "dist": dist, "last": None}
            self.last_window = self._io.window_title(hwnd) or "a window"
            return
        r = self._resize
        if r["hwnd"] is None:
            return
        x0, y0, w0, h0 = r["rect"]
        k = min(max(dist / r["dist"], 0.25), 4.0)
        w, h = max(round(w0 * k), 200), max(round(h0 * k), 150)
        cx = x0 + w0 / 2 + mid[0] - r["mid"][0]
        cy = y0 + h0 / 2 + mid[1] - r["mid"][1]
        rect = (round(cx - w / 2), round(cy - h / 2), w, h)
        if r["last"] is None or max(abs(a - b) for a, b in zip(rect, r["last"])) >= 2:
            self._io.set_window_rect(r["hwnd"], rect)
            r["last"] = rect

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "button_down": self.down,
            "scaling": self.last_window if self._resize and self._resize.get("hwnd") else None,
            "yielding": self.enabled and self.clock() < self._yield_until,
            "display": None if self._display is None else self._display.get("label"),
        }
