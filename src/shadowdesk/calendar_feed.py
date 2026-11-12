"""Today's and upcoming calendar events, kept up to date for the ticker.

Three sources, read-only:
- Google sign-in (google_calendar.py), read every minute: the preferred one.
- An Apps Script web app (static/calendar-script.gs) the user deploys under
  their own Google account, for accounts (school, work) that block sign-in
  from other apps. Live, with every event's own colour. Its address is as
  secret as the iCal one and kept the same way.
- A calendar's secret iCal address. Google Calendar gives every calendar one
  (Settings, the calendar, Integrate calendar, "Secret address in iCal
  format"), but Google only refreshes it every few hours. Anyone holding it
  can read the calendar, so it's treated like a password: kept only in
  data/settings.json, never logged, and shown to pages only as its host name.
"""

import datetime as dt
import json
import logging
import re
import threading
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import icalendar
import recurring_ical_events

log = logging.getLogger(__name__)

MAX_BYTES = 5_000_000


class CalendarError(ValueError):
    """A calendar address or feed is unusable."""


def check_url(url: Any) -> str:
    """A tidy https:// address (webcal:// links are accepted and converted)."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2000:
        raise CalendarError("paste the calendar's secret address in iCal format")
    url = url.strip()
    if url.startswith("webcal://"):
        url = "https://" + url[len("webcal://"):]
    parts = urlparse(url)
    if parts.scheme != "https" or not parts.netloc:
        raise CalendarError("the calendar address must start with https:// (or webcal://)")
    return url


# Google Calendar's colours, by the names it shows when you pick one.
GOOGLE_COLORS = {
    "tomato": "#d50000", "flamingo": "#e67c73", "tangerine": "#f4511e", "banana": "#f6bf26",
    "sage": "#33b679", "basil": "#0b8043", "peacock": "#039be5", "blueberry": "#3f51b5",
    "lavender": "#7986cb", "grape": "#8e24aa", "graphite": "#616161",
}
# The colours the ticker draws events in: the user's own shades of Google's palette.
PALETTE = {
    "radicchio": "#c05476", "tomato": "#da5234", "pumpkin": "#dd7835", "banana": "#e7ba51",
    "sage": "#55b080", "peacock": "#4b99d2", "blueberry": "#6e72c3", "graphite": "#7c7c7c",
}
# Google's event colours (as GOOGLE_COLORS names them) -> the palette colour that stands in for each.
_EVENT_SHADE = {
    "tomato": "tomato", "flamingo": "radicchio", "tangerine": "pumpkin", "banana": "banana",
    "sage": "sage", "basil": "sage", "peacock": "peacock", "blueberry": "blueberry",
    "lavender": "blueberry", "grape": "radicchio", "graphite": "graphite",
}
_EVENT_SHADE_BY_HEX = {GOOGLE_COLORS[name]: PALETTE[shade] for name, shade in _EVENT_SHADE.items()}


def event_color(value: Any) -> str | None:
    """An event's colour in the palette: Google's event colours map to their stand-ins,
    any other colour (a calendar's own) to the nearest palette colour."""
    color = check_color(value)
    if color is None:
        return None
    if color in _EVENT_SHADE_BY_HEX:
        return _EVENT_SHADE_BY_HEX[color]
    if color in PALETTE.values() or not color.startswith("#"):
        return color
    rgb = _rgb(color)
    return min(PALETTE.values(), key=lambda p: sum((a - b) ** 2 for a, b in zip(rgb, _rgb(p))))


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


_COLOR = re.compile(r"#[0-9a-fA-F]{8}|#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3}|[a-zA-Z]{3,20}")


def check_color(value: Any) -> str | None:
    """A colour the pages can use as-is (#hex or a CSS colour name), or None."""
    if not isinstance(value, str) or not _COLOR.fullmatch(value.strip()):
        return None
    value = value.strip().lower()
    if len(value) == 9 and value.startswith("#"):
        value = value[:7]  # Apple's #rrggbbaa: drop the alpha
    return GOOGLE_COLORS.get(value, value)


def is_script_url(url: str | None) -> bool:
    """An Apps Script web app address: https://script.google.com/macros/s/…/exec, or the
    /a/macros/<domain>/s/…/exec form a school or work account deploys under."""
    if not url:
        return False
    parts = urlparse(url)
    return (parts.netloc == "script.google.com" and parts.path.endswith("/exec")
            and re.match(r"/(a/macros/[^/]+|macros)/s/", parts.path) is not None)


def mask_url(url: str | None) -> str | None:
    """Enough to recognise which calendar it is, without giving the secret away."""
    return None if not url else f"{urlparse(url).netloc}/…"


def _as_datetime(value: Any, tz: dt.tzinfo) -> tuple[dt.datetime, bool]:
    """An event time as an aware datetime, and whether it was a whole day."""
    if isinstance(value, dt.datetime):
        return (value if value.tzinfo else value.replace(tzinfo=tz)), False
    return dt.datetime.combine(value, dt.time.min, tzinfo=tz), True


def make_event(title: str, start: dt.datetime, end: dt.datetime, all_day: bool,
               now: dt.datetime, today: dt.datetime, tz: dt.tzinfo,
               location: Any = None, color: Any = None) -> dict[str, Any] | None:
    """One event as the pages show it; None if it finished before today."""
    if end <= today:
        return None
    return {
        "title": str(title)[:120],
        "location": " ".join(str(location or "").split())[:120],
        "color": event_color(color),
        "start": start.astimezone(tz).isoformat(),
        "end": end.astimezone(tz).isoformat(),
        "all_day": all_day,
        "done": end <= now,
        "today": start.astimezone(tz).date() <= today.date(),
    }


def parse_events(ics: bytes, now: dt.datetime, tz: dt.tzinfo | None = None,
                 days: int = 2, limit: int = 40) -> list[dict[str, Any]]:
    """Today's events (including ones already over, marked "done") and those in
    the next `days`, in order. Repeating events are expanded. Times are given
    in `tz` (local by default).
    """
    tz = tz or dt.datetime.now().astimezone().tzinfo
    today = now.astimezone(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        cal = icalendar.Calendar.from_ical(ics)
        found = recurring_ical_events.of(cal).between(today, now + dt.timedelta(days=days))
    except Exception as exc:  # a malformed feed
        raise CalendarError(f"the calendar feed couldn't be read ({exc})") from exc
    # A colour for the whole calendar, if the feed has one (Google's doesn't).
    cal_color = check_color(str(cal.get("COLOR") or cal.get("X-APPLE-CALENDAR-COLOR") or ""))
    events = []
    for ev in found:
        if ev.get("DTSTART") is None:
            continue
        start, all_day = _as_datetime(ev["DTSTART"].dt, tz)
        if ev.get("DTEND") is not None:
            end, _ = _as_datetime(ev["DTEND"].dt, tz)
        else:
            end = start + (dt.timedelta(days=1) if all_day else dt.timedelta(0))
        made = make_event(ev.get("SUMMARY") or "(no title)", start, end, all_day, now, today, tz,
                          location=ev.get("LOCATION"), color=str(ev.get("COLOR") or "") or cal_color)
        if made is not None:
            events.append(made)
    events.sort(key=lambda e: (e["start"], not e["all_day"]))
    return events[:limit]


def parse_script(data: bytes, now: dt.datetime, tz: dt.tzinfo | None = None,
                 limit: int = 40) -> list[dict[str, Any]]:
    """Events from ShadowDesk's Apps Script (calendar-script.gs): today's and the
    next two days', each with its calendar's or its own colour."""
    tz = tz or dt.datetime.now().astimezone().tzinfo
    today = now.astimezone(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        body = json.loads(data)
    except ValueError:
        if data.lstrip()[:1] == b"<":  # a Google sign-in or error page instead of the events
            raise CalendarError("the script answered with a web page: deploy it as a web app with "
                                "\"Who has access: Anyone\" (your school may not allow that)") from None
        raise CalendarError("the script's answer isn't the events (is it ShadowDesk's script?)") from None
    if not isinstance(body, dict) or not isinstance(body.get("events"), list):
        raise CalendarError(str(body.get("error"))[:200] if isinstance(body, dict) and body.get("error")
                            else "the script's answer isn't the events (is it ShadowDesk's script?)")
    events = []
    for ev in body["events"]:
        try:
            all_day = bool(ev.get("all_day"))
            if all_day:
                start = dt.datetime.combine(dt.date.fromisoformat(ev["start"]), dt.time.min, tzinfo=tz)
                end = dt.datetime.combine(dt.date.fromisoformat(ev.get("end") or ev["start"]), dt.time.min, tzinfo=tz)
            else:
                start = dt.datetime.fromisoformat(ev["start"].replace("Z", "+00:00"))
                end = dt.datetime.fromisoformat((ev.get("end") or ev["start"]).replace("Z", "+00:00"))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue  # one odd event shouldn't hide the rest
        made = make_event(ev.get("title") or "(no title)", start, end, all_day, now, today, tz,
                          location=ev.get("location"), color=ev.get("color"))
        if made is not None:
            events.append(made)
    events.sort(key=lambda e: (e["start"], not e["all_day"]))
    return events[:limit]


def fetch_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ShadowDesk calendar"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise CalendarError("the calendar feed is too big")
    return data


class CalendarFeed:
    """Re-reads the calendar on a background thread: every `google_interval`
    seconds when signed in to Google, every `interval` for an iCal address."""

    def __init__(self, get_url: Callable[[], str | None], on_update: Callable[[dict[str, Any]], None],
                 fetch: Callable[[str], bytes] = fetch_url, interval: float = 300.0,
                 now: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone(),
                 google: Any = None, google_interval: float = 60.0,
                 get_color: Callable[[], str | None] = lambda: None) -> None:
        self.google = google
        self.get_color = get_color
        self.google_interval = google_interval
        self.get_url = get_url
        self.on_update = on_update
        self.fetch = fetch
        self.interval = interval
        self.now = now
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.events: list[dict[str, Any]] = []
        self.error: str | None = None
        self.updated: str | None = None
        self._sent = self.status()  # pages get this in their greeting

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="calendar", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def refresh(self) -> None:
        """Read the calendar again now (after the address changed)."""
        self._wake.set()

    def refresh_now(self) -> None:
        """Read it on this thread (tests, and the first read after connecting)."""
        url = self.get_url()
        if self.google is not None and self.google.signed_in():
            try:
                self.events = self.google.events(self.now())
                self.error = None
                self.updated = self.now().isoformat(timespec="seconds")
            except Exception as exc:
                self.error = str(exc) if type(exc).__name__ == "GoogleError" else \
                    f"couldn't read Google Calendar ({type(exc).__name__})"
                log.warning("google calendar read failed: %s", self.error)
        elif not url:
            self.events, self.error, self.updated = [], None, None
        else:
            try:
                data = self.fetch(url)
                self.events = parse_script(data, self.now()) if is_script_url(url) else parse_events(data, self.now())
                self.error = None
                self.updated = self.now().isoformat(timespec="seconds")
            except Exception as exc:
                # Never echo the address: errors from urllib can contain it.
                self.error = str(exc).replace(url, "the calendar address") if isinstance(exc, CalendarError) \
                    else f"couldn't reach the calendar ({type(exc).__name__})"
                log.warning("calendar read failed: %s", self.error)
        status = self.status()
        if status != self._sent:  # only tell the pages when something changed
            self._sent = status
            self.on_update(status)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh_now()
            live = (self.google is not None and self.google.signed_in()) or is_script_url(self.get_url())
            self._wake.wait(self.google_interval if live else self.interval)
            self._wake.clear()

    def status(self) -> dict[str, Any]:
        url = self.get_url()
        google = self.google.status() if self.google is not None else {"configured": False, "signed_in": False, "account": None}
        source = "google" if google["signed_in"] else "script" if is_script_url(url) else "ical" if url else None
        # "color" is the one picked on the Elements page, for events that don't bring their own.
        return {"connected": source is not None, "source": source, "address": mask_url(url),
                "color": self.get_color(), "google": google, "events": self.events, "error": self.error, "updated": self.updated}
