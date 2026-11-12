"""What's playing right now (Spotify, a browser, any player), from Windows.

Windows keeps one "current media session" for its volume pop-up and lock
screen; this reads its title, artist, play state, cover art and how far into
the song it is, plus the speakers' master volume. Read-only: pressing play,
skip or volume goes through actions.py as media keys.

The cover is projected onto the desk, where anything dark looks like shadow
to the camera. So it is washed out towards white first (wash_art): its darkest
pixel still gets ART_FLOOR of the full light, well above the shadow threshold
(ShadowSettings.threshold, 0.6).
"""

import asyncio
import datetime as dt
import hashlib
import logging
import threading
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Windows' GlobalSystemMediaTransportControlsSessionPlaybackStatus values.
_STATUS = {4: "playing", 5: "paused", 3: "stopped"}

ART_SIZE = 256      # px, square
ART_FLOOR = 0.78    # the darkest the projected cover may get, as a share of white
MAX_ART_BYTES = 8_000_000
READ_TIMEOUT = 10.0  # s: a Windows call that hasn't answered by then is given up on


def wash_art(raw: bytes, size: int = ART_SIZE, floor: float = ART_FLOOR) -> bytes | None:
    """The cover as a square JPEG, faded towards white so no part of it reads as
    shadow; None if it isn't an image."""
    if not raw or len(raw) > MAX_ART_BYTES:
        return None
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    side = min(h, w)  # centre square: covers with a border or video stills
    img = img[(h - side) // 2:(h - side) // 2 + side, (w - side) // 2:(w - side) // 2 + side]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    washed = 255 * floor + img.astype(np.float32) * (1 - floor)
    ok, jpg = cv2.imencode(".jpg", np.clip(washed, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return jpg.tobytes() if ok else None


def _app_name(aumid: str) -> str:
    """"SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify" -> "Spotify"; "chrome.exe" -> "chrome"."""
    name = aumid.split("!")[-1] if "!" in aumid else aumid
    name = name.rsplit("\\", 1)[-1]
    return name[:-4] if name.lower().endswith(".exe") else name


def _seconds(span: Any) -> float:
    """A WinRT TimeSpan (a timedelta, or a count of 100 ns ticks) in seconds."""
    if isinstance(span, dt.timedelta):
        return span.total_seconds()
    duration = getattr(span, "duration", span)  # older bindings wrap the ticks
    return float(duration) / 10_000_000


def timeline(props: Any) -> dict[str, float] | None:
    """Where the song was (position, s) at a moment (position_at, epoch s) and how
    long it is (duration, s); None if the player doesn't say (many browser videos).
    The pages carry the position on from there while it plays, so it only changes
    here on a seek, a pause or a new song."""
    try:
        start, end = _seconds(props.start_time), _seconds(props.end_time)
        position = _seconds(props.position) - start
        updated = props.last_updated_time
        at = updated.timestamp() if isinstance(updated, dt.datetime) else None
    except (AttributeError, TypeError, ValueError, OverflowError, OSError):
        return None
    duration = end - start
    if duration <= 1 or at is None or at <= 0:
        return None
    return {"position": round(min(max(position, 0.0), duration), 2), "duration": round(duration, 2),
            "position_at": round(at, 2)}


def read_volume() -> dict[str, Any] | None:
    """The default speakers' master volume (0-1) and mute, or None if unreadable.

    Core Audio is COM. Call this from a thread of its own, never the one running
    the WinRT reads: once COM audio objects have been used on that thread, its
    next WinRT call (the cover art, say) never finishes.
    """
    started = False
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        comtypes.CoInitialize()  # this thread's own COM
        started = True
        endpoint = AudioUtilities.GetSpeakers().EndpointVolume
        return {"level": round(float(endpoint.GetMasterVolumeLevelScalar()), 2), "muted": bool(endpoint.GetMute())}
    except Exception:  # no speakers, pycaw missing, a COM hiccup
        return None
    finally:
        if started:
            comtypes.CoUninitialize()


class WindowsMediaReader:
    """Reads the current media session through WinRT. Raises ImportError off Windows."""

    def __init__(self) -> None:
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager

        self._manager_type = GlobalSystemMediaTransportControlsSessionManager
        self._manager = None
        self._loop = asyncio.new_event_loop()
        self._art_key: tuple[str, str, str] | None = None
        self._art: bytes | None = None
        self._art_tries = 0

    async def _read_art(self, props: Any) -> bytes | None:
        from winrt.windows.storage.streams import Buffer, InputStreamOptions

        if props.thumbnail is None:
            return None
        stream = await props.thumbnail.open_read_async()
        size = min(int(stream.size), MAX_ART_BYTES)
        if not size:
            return None
        return bytes(await stream.read_async(Buffer(size), size, InputStreamOptions.READ_AHEAD))

    async def _read(self) -> dict[str, Any] | None:
        if self._manager is None:
            self._manager = await self._manager_type.request_async()
        session = self._manager.get_current_session()
        if session is None:
            return None
        props = await session.try_get_media_properties_async()
        status = _STATUS.get(int(session.get_playback_info().playback_status), "stopped")
        if not props.title:
            return None
        # The cover is read once per song (players sometimes add it a moment after the title).
        key = (props.title, props.artist or "", props.album_title or "")
        if key != self._art_key:
            self._art_key, self._art, self._art_tries = key, None, 0
        if self._art is None and self._art_tries < 5:
            self._art_tries += 1
            try:
                self._art = await self._read_art(props)
            except OSError:
                self._art = None
        return {"title": props.title, "artist": props.artist or "", "album": props.album_title or "",
                "status": status, "app": _app_name(session.source_app_user_model_id or ""), "_art": self._art,
                "timeline": timeline(session.get_timeline_properties()),
                "volume": await asyncio.to_thread(read_volume)}

    def __call__(self) -> dict[str, Any] | None:
        # A stuck Windows call must not freeze the widget: give up and let the next poll try again.
        return self._loop.run_until_complete(asyncio.wait_for(self._read(), READ_TIMEOUT))


class NowPlaying:
    """Polls a reader every `interval` seconds and reports changes (often enough that
    the volume indicator keeps up with the volume buttons)."""

    def __init__(self, on_change: Callable[[dict[str, Any] | None], None],
                 reader: Callable[[], dict[str, Any] | None] | None = None, interval: float = 0.75) -> None:
        self.on_change = on_change
        self.interval = interval
        self.current: dict[str, Any] | None = None
        self.available = True
        self.error: str | None = None
        self._reader = reader
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.art: bytes | None = None   # the washed-out cover, served at /api/now-playing/art
        self._raw_art: bytes | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="now-playing", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def poll(self) -> None:
        """Read once and report if anything changed."""
        try:
            info = self._reader()
            self.error = None
        except Exception as exc:  # the player went away mid-read, a WinRT hiccup
            info, self.error = None, f"couldn't read what's playing ({type(exc).__name__})"
        if info is not None:
            info = dict(info)
            raw = info.pop("_art", None)
            if raw != self._raw_art:
                self._raw_art = raw
                self.art = wash_art(raw) if raw else None
            # The pages fetch the picture by this name; it changes with the picture.
            info["art"] = hashlib.sha1(self.art).hexdigest()[:12] if self.art else None
        if info != self.current:
            self.current = info
            self.on_change(info)

    def _run(self) -> None:
        if self._reader is None:
            try:
                self._reader = WindowsMediaReader()
            except Exception as exc:  # not Windows, or the WinRT packages are missing
                self.available = False
                self.error = f"now playing isn't available here ({type(exc).__name__})"
                log.info(self.error)
                return
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.interval)

    def status(self) -> dict[str, Any]:
        return {"available": self.available, "playing": self.current, "error": self.error}
