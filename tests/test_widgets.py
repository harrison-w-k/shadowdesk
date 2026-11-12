"""Widgets: the calendar feed, now playing, and widget elements."""

import datetime as dt
import json

import pytest

from shadowdesk.calendar_feed import CalendarError, CalendarFeed, check_url, mask_url, parse_events
from shadowdesk.media import NowPlaying, _app_name
from shadowdesk.zones import ZoneError, parse_zone

TZ = dt.timezone(dt.timedelta(hours=-8))
NOW = dt.datetime(2026, 11, 5, 9, 0, tzinfo=TZ)  # a Thursday morning

ICS = b"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//test//EN
BEGIN:VEVENT
UID:1
SUMMARY:Standup
DTSTART:20261105T093000
DTEND:20261105T094500
RRULE:FREQ=WEEKLY;BYDAY=TH
END:VEVENT
BEGIN:VEVENT
UID:2
SUMMARY:Breakfast (already over)
DTSTART:20261105T070000
DTEND:20261105T080000
END:VEVENT
BEGIN:VEVENT
UID:3
SUMMARY:Holiday
DTSTART;VALUE=DATE:20261106
DTEND;VALUE=DATE:20261107
END:VEVENT
BEGIN:VEVENT
UID:4
SUMMARY:Next month
DTSTART:20261205T100000
DTEND:20261205T110000
END:VEVENT
END:VCALENDAR
"""


# ---- calendar ----

def test_todays_events_and_tomorrows_in_order():
    events = parse_events(ICS, NOW, tz=TZ)
    assert [e["title"] for e in events] == ["Breakfast (already over)", "Standup", "Holiday"]
    assert [e["done"] for e in events] == [True, False, False]
    assert [e["today"] for e in events] == [True, True, False]
    assert events[1]["start"].startswith("2026-11-05T09:30")
    assert events[2]["all_day"] is True


def test_weekly_events_repeat():
    later = parse_events(ICS, NOW + dt.timedelta(days=7), tz=TZ)
    standup = next(e for e in later if e["title"] == "Standup")
    assert standup["start"].startswith("2026-11-12") and standup["today"]


def test_an_event_under_way_still_shows():
    events = parse_events(ICS, NOW.replace(hour=9, minute=40), tz=TZ)
    standup = next(e for e in events if e["title"] == "Standup")
    assert standup["done"] is False


def test_broken_feed_fails_clearly():
    with pytest.raises(CalendarError, match="couldn't be read"):
        parse_events(b"this is not a calendar", NOW, tz=TZ)


@pytest.mark.parametrize("url, expected", [
    ("https://calendar.google.com/calendar/ical/x/private-abc/basic.ics", None),
    ("webcal://calendar.google.com/a.ics", "https://calendar.google.com/a.ics"),
])
def test_addresses_are_tidied(url, expected):
    assert check_url(url) == (expected or url)


@pytest.mark.parametrize("bad", ["", "http://calendar.google.com/a.ics", "calendar.google.com", None])
def test_bad_addresses_are_refused(bad):
    with pytest.raises(CalendarError):
        check_url(bad)


def test_the_secret_address_is_never_shown():
    url = "https://calendar.google.com/calendar/ical/me/private-SECRET123/basic.ics"
    assert mask_url(url) == "calendar.google.com/…"

    def failing(u):
        raise CalendarError(f"bad response from {u}")

    updates = []
    feed = CalendarFeed(lambda: url, updates.append, fetch=failing, now=lambda: NOW)
    feed.refresh_now()
    assert "SECRET123" not in str(updates[-1]) and "SECRET123" not in str(feed.status())
    assert updates[-1]["error"]


def test_feed_reads_and_reports():
    updates = []
    feed = CalendarFeed(lambda: "https://x/a.ics", updates.append, fetch=lambda u: ICS, now=lambda: NOW)
    feed.refresh_now()
    st = updates[-1]
    assert st["connected"] and st["error"] is None and "Standup" in [e["title"] for e in st["events"]]


def test_no_address_means_not_connected():
    feed = CalendarFeed(lambda: None, lambda st: None, fetch=lambda u: pytest.fail("fetched"))
    feed.refresh_now()
    st = feed.status()
    assert st["connected"] is False and st["source"] is None and st["events"] == [] and st["address"] is None


# ---- now playing ----

def test_now_playing_reports_only_changes():
    seen = []
    songs = iter([{"title": "A", "artist": "X", "status": "playing"}] * 2 + [None])
    np_ = NowPlaying(seen.append, reader=lambda: next(songs))
    np_.poll(); np_.poll(); np_.poll()
    assert seen == [{"title": "A", "artist": "X", "status": "playing", "art": None}, None]


def test_now_playing_survives_a_reader_hiccup():
    def boom():
        raise OSError("player went away")

    seen = []
    np_ = NowPlaying(seen.append, reader=boom)
    np_.current = {"title": "A"}
    np_.poll()
    assert seen == [None] and "couldn't read" in np_.status()["error"]


@pytest.mark.parametrize("aumid, name", [
    ("SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", "Spotify"),
    ("chrome.exe", "chrome"),
    ("C:\\\\Apps\\\\vlc.exe", "vlc"),
])
def test_app_names_are_readable(aumid, name):
    assert _app_name(aumid) == name


# ---- widget elements ----

SIZE = (1920, 1080)
BASE = {"id": "w", "label": "", "x": 100, "y": 100, "w": 300, "h": 120}


def test_clock_needs_no_action():
    z = parse_zone({**BASE, "widget": "clock"}, SIZE)
    assert z.widget == "clock" and z.action is None


def test_flip_clock_needs_no_action_and_defaults_to_12_hour():
    z = parse_zone({**BASE, "widget": "flip_clock"}, SIZE)
    assert z.widget == "flip_clock" and z.action is None and z.options == {"hour24": False}


def test_now_playing_can_press_play_pause():
    z = parse_zone({**BASE, "widget": "now_playing", "action": {"type": "media", "key": "play_pause"}}, SIZE)
    assert z.action == {"type": "media", "key": "play_pause"}


def test_volume_bars_are_their_own_widget_with_nothing_to_set():
    z = parse_zone({**BASE, "widget": "bars"}, SIZE)
    assert z.widget == "bars" and z.action is None and z.options == {}
    with pytest.raises(ZoneError, match="unknown bars option"):
        parse_zone({**BASE, "widget": "bars", "options": {"colour": True}}, SIZE)


def test_now_playing_no_longer_takes_a_bars_setting():
    with pytest.raises(ZoneError, match="unknown now_playing option 'bars'"):
        parse_zone({**BASE, "widget": "now_playing", "options": {"bars": False},
                    "action": {"type": "media", "key": "play_pause"}}, SIZE)


def test_unknown_widget_is_refused():
    with pytest.raises(ZoneError, match="unknown widget 'stocks'"):
        parse_zone({**BASE, "widget": "stocks"}, SIZE)


def test_a_button_still_needs_an_action():
    with pytest.raises(ZoneError, match="action must be an object"):
        parse_zone(BASE, SIZE)


# ---- ticker colours and locations ----

COLOURED = rb"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//t//EN
X-APPLE-CALENDAR-COLOR:#33B679FF
BEGIN:VEVENT
UID:a
SUMMARY:Lecture
LOCATION:Dwinelle Hall\, Room 155
DTSTART:20261105T180000Z
DTEND:20261105T190000Z
END:VEVENT
BEGIN:VEVENT
UID:b
SUMMARY:Lab
COLOR:tomato
DTSTART:20261105T200000Z
DTEND:20261105T210000Z
END:VEVENT
END:VCALENDAR
"""


def test_events_carry_location_and_colour():
    lecture, lab = parse_events(COLOURED, NOW, TZ)
    assert lecture["location"] == "Dwinelle Hall, Room 155"
    assert lecture["color"] == "#55b080"  # the calendar's colour (Sage), alpha dropped
    assert lab["color"] == "#da5234" and lab["location"] == ""  # Google's name for it (Tomato)


def test_events_without_colour_have_none():
    assert all(e["color"] is None for e in parse_events(ICS, NOW, TZ))


@pytest.mark.parametrize("value, expected", [
    ("#039BE5", "#039be5"), ("#abc", "#abc"), ("Peacock", "#039be5"), ("teal", "teal"),
    ("red;background:url(x)", None), ("#12", None), ("", None), (None, None), (5, None),
])
def test_colours_are_checked(value, expected):
    from shadowdesk.calendar_feed import check_color
    assert check_color(value) == expected


# ---- cover art ----

def _png(img):
    import cv2
    return cv2.imencode(".png", img)[1].tobytes()


def test_cover_is_squared_and_faded():
    import cv2
    import numpy as np
    from shadowdesk.media import ART_FLOOR, wash_art
    cover = np.zeros((300, 500, 3), np.uint8)  # a black, wide cover
    out = cv2.imdecode(np.frombuffer(wash_art(_png(cover)), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == (256, 256, 3)
    assert out.min() >= 255 * ART_FLOOR - 3  # JPEG wobble


def test_a_black_cover_is_never_shadow():
    """Projected, the faded cover gets far more light than the shadow threshold."""
    import cv2
    import numpy as np
    from shadowdesk.media import wash_art
    from shadowdesk.shadow import ShadowSettings, darkening_mask
    cover = np.zeros((256, 256, 3), np.uint8)
    cover[64:192, 64:192] = 40  # dark with a little detail
    shown = cv2.imdecode(np.frombuffer(wash_art(_png(cover)), np.uint8), cv2.IMREAD_GRAYSCALE)
    desk = np.full_like(shown, 255)  # what the camera expects there: white
    s = ShadowSettings()
    assert darkening_mask(shown, desk, s.threshold, s.min_light).max() == 0


def test_not_an_image_gives_no_cover():
    from shadowdesk.media import wash_art
    assert wash_art(b"not a picture") is None and wash_art(b"") is None


def test_now_playing_names_the_cover_without_sending_it():
    import numpy as np
    sent = []
    cover = _png(np.full((64, 64, 3), 120, np.uint8))
    song = {"title": "Song", "artist": "Band", "album": "", "status": "playing", "app": "Spotify", "_art": cover}
    np_ = NowPlaying(sent.append, reader=lambda: song)
    np_.poll()
    info = sent[-1]
    assert "_art" not in info and isinstance(info["art"], str) and np_.art[:2] == b"\xff\xd8"  # a JPEG
    np_.poll()
    assert len(sent) == 1  # nothing changed, nothing sent
    song = {**song, "_art": None}
    np_.poll()
    assert sent[-1]["art"] is None and np_.art is None


# ---- Apps Script feed ----

SCRIPT_URL = "https://script.google.com/macros/s/AKfycbSECRET/exec"
SCRIPT = json.dumps({"shadowdesk": 1, "events": [
    {"title": "Lecture", "location": "Wheeler", "all_day": False, "color": "#7986cb",
     "start": "2026-11-05T17:00:00.000Z", "end": "2026-11-05T18:00:00.000Z"},
    {"title": "Holiday", "location": "", "all_day": True, "color": "#0B8043", "start": "2026-11-05", "end": "2026-11-06"},
    {"title": "Lab", "location": "Soda 273", "all_day": False, "color": "#d50000",
     "start": "2026-11-05T21:00:00.000Z", "end": "2026-11-05T22:00:00.000Z"},
    {"title": "Broken", "start": "not a time"},
    {"title": "Yesterday", "all_day": False, "start": "2026-11-04T17:00:00.000Z", "end": "2026-11-04T18:00:00.000Z"},
]}).encode()


def test_script_events_keep_each_colour():
    from shadowdesk.calendar_feed import parse_script
    events = parse_script(SCRIPT, NOW, TZ)
    assert [(e["title"], e["color"]) for e in events] == [
        ("Holiday", "#55b080"), ("Lecture", "#6e72c3"), ("Lab", "#da5234")]  # Basil, Lavender, Tomato
    lecture = events[1]
    assert lecture["start"] == "2026-11-05T09:00:00-08:00" and lecture["location"] == "Wheeler"
    assert events[0]["all_day"]


def test_script_behind_a_sign_in_page_says_so():
    from shadowdesk.calendar_feed import parse_script
    with pytest.raises(CalendarError, match="Who has access: Anyone"):
        parse_script(b"<!DOCTYPE html><html>Sign in</html>", NOW, TZ)
    with pytest.raises(CalendarError, match="isn't the events"):
        parse_script(b'{"hello": 1}', NOW, TZ)


def test_feed_reads_the_script_every_minute():
    from shadowdesk.calendar_feed import is_script_url
    assert is_script_url(SCRIPT_URL) and not is_script_url("https://calendar.google.com/x/basic.ics")
    assert is_script_url("https://script.google.com/a/macros/berkeley.edu/s/AKfycbSECRET/exec")
    assert check_url(SCRIPT_URL) == SCRIPT_URL
    feed = CalendarFeed(get_url=lambda: SCRIPT_URL, on_update=lambda st: None, fetch=lambda u: SCRIPT, now=lambda: NOW)
    feed.refresh_now()
    st = feed.status()
    assert st["source"] == "script" and st["address"] == "script.google.com/…" and st["error"] is None
    assert "SECRET" not in json.dumps(st)
    assert {e["color"] for e in st["events"]} == {"#55b080", "#6e72c3", "#da5234"}


# ---- now playing: song position and volume ----

def test_timeline_from_winrt_timespans():
    import datetime as dt
    from types import SimpleNamespace
    from shadowdesk.media import timeline

    at = dt.datetime(2026, 11, 5, 12, 0, tzinfo=dt.timezone.utc)
    props = SimpleNamespace(start_time=dt.timedelta(0), end_time=dt.timedelta(minutes=3, seconds=30),
                            position=dt.timedelta(seconds=75), last_updated_time=at)
    assert timeline(props) == {"position": 75.0, "duration": 210.0, "position_at": at.timestamp()}
    # 100 ns ticks (older bindings) work too, and a position past the end is held at the end
    ticks = SimpleNamespace(start_time=0, end_time=2_100_000_000, position=9_999_999_999, last_updated_time=at)
    assert timeline(ticks)["position"] == 210.0


def test_timeline_none_when_the_player_gives_no_length():
    import datetime as dt
    from types import SimpleNamespace
    from shadowdesk.media import timeline

    at = dt.datetime(2026, 11, 5, tzinfo=dt.timezone.utc)
    assert timeline(SimpleNamespace(start_time=dt.timedelta(0), end_time=dt.timedelta(0),
                                    position=dt.timedelta(0), last_updated_time=at)) is None
    assert timeline(SimpleNamespace()) is None


def test_volume_and_timeline_changes_are_broadcast():
    from shadowdesk.media import NowPlaying

    seen = []
    info = {"title": "Song", "artist": "A", "album": "", "status": "playing", "app": "Spotify",
            "timeline": {"position": 10.0, "duration": 200.0, "position_at": 1.0},
            "volume": {"level": 0.5, "muted": False}}
    np_ = NowPlaying(seen.append, reader=lambda: dict(info))
    np_.poll()
    info["volume"] = {"level": 0.56, "muted": False}
    np_.poll()
    np_.poll()  # nothing changed: no broadcast
    assert [s["volume"]["level"] for s in seen] == [0.5, 0.56]
    assert seen[-1]["timeline"]["duration"] == 200.0


def test_event_colours_use_the_palette():
    from shadowdesk.calendar_feed import PALETTE, event_color
    # Google's event colours, as the Apps Script sends them, become their palette stand-ins
    assert event_color("#e67c73") == PALETTE["radicchio"] and event_color("#f4511e") == PALETTE["pumpkin"]
    assert event_color("#d50000") == PALETTE["tomato"] and event_color("#616161") == PALETTE["graphite"]
    assert event_color("banana") == PALETTE["banana"]
    # a calendar's own colour goes to the nearest palette colour; palette colours stay put
    assert event_color("#F83A22") == PALETTE["tomato"] and event_color("#4b99d2") == PALETTE["peacock"]
    assert event_color(None) is None and event_color("not a colour!") is None


# ---- a stuck Windows call must not freeze now playing ----

from shadowdesk.media import WindowsMediaReader as RealReader  # the conftest swaps the module's copy for a stub


def test_a_hung_windows_read_is_given_up_on(monkeypatch):
    import asyncio

    import shadowdesk.media as media

    async def never():
        await asyncio.sleep(3600)  # what a WinRT await that never completes looks like

    monkeypatch.setattr(media, "READ_TIMEOUT", 0.05)
    reader = object.__new__(RealReader)
    reader._loop = asyncio.new_event_loop()
    reader._read = never
    with pytest.raises(TimeoutError):
        reader()
    reader._loop.close()
