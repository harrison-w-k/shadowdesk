"""Weather widget data, shadow map for the glass ball, and widget options. All offline."""

import base64

import numpy as np
import pytest
from tests.test_server import local_client

from shadowdesk.server import create_app
from shadowdesk.shadow import shadow_grid
from shadowdesk.weather import WeatherError, WeatherFeed, describe, geocode, parse_forecast
from shadowdesk.zones import ZoneError, parse_zone

FORECAST = {
    "current": {"time": "2026-11-05T22:15", "temperature_2m": 12.34, "weather_code": 2, "is_day": 0},
    "hourly": {
        "time": [f"2026-11-05T{h:02d}:00" for h in range(20, 24)] + [f"2026-11-06T{h:02d}:00" for h in range(0, 6)],
        "temperature_2m": [14, 13, 12.5, 12, 11, 10.6, 10, 9.5, 9, 9],
        "weather_code": [0, 1, 2, 3, 61, 61, 71, 95, 45, 0],
        "is_day": [0] * 10,
    },
    "daily": {
        "time": ["2026-11-05", "2026-11-06", "2026-11-07", "2026-11-08", "2026-11-09", "2026-11-10"],
        "weather_code": [2, 61, 3, 0, 71, 95],
        "temperature_2m_max": [17.2, 15, 16, 18, 9, 12],
        "temperature_2m_min": [8.1, 9, 7, 6, 1, 4],
    },
}
GEO = {"results": [
    {"name": "Paris", "latitude": 33.66, "longitude": -95.55, "admin1": "Texas", "country": "United States", "country_code": "US"},
    {"name": "Paris", "latitude": 48.85, "longitude": 2.35, "admin1": "Île-de-France", "country": "France", "country_code": "FR"},
]}


def fake_fetch(calls=None):
    def fetch(url):
        if calls is not None:
            calls.append(url)
        if "geocoding" in url:
            return GEO if "Paris" in url else {"results": []}
        return FORECAST
    return fetch


def test_codes_become_icons_and_words():
    assert describe(0) == ("clear", "Sunny")
    assert describe(0, is_day=False) == ("clear_night", "Clear")
    assert describe(63)[0] == "rain" and describe(75)[0] == "snow" and describe(96)[0] == "storm"
    assert describe(None)[0] == "cloudy"


def test_forecast_keeps_the_next_hours_and_days():
    f = parse_forecast(FORECAST)
    assert f["current"] == {"temp": 12.3, "kind": "partly_night", "text": "Partly cloudy", "hi": 17.2, "lo": 8.1}
    # only hours after now (22:15), six of them
    assert [h["hour"] for h in f["hourly"]] == [23, 0, 1, 2, 3, 4]
    assert [d["date"] for d in f["daily"]] == ["2026-11-06", "2026-11-07", "2026-11-08", "2026-11-09", "2026-11-10"]


def test_a_garbled_forecast_is_an_error():
    with pytest.raises(WeatherError):
        parse_forecast({"current": {}})


def test_geocode_uses_the_hint_after_the_comma():
    place = geocode("Paris, France", fake_fetch())
    assert place == {"name": "Paris, Île-de-France", "lat": 48.85, "lon": 2.35}
    assert geocode("Paris", fake_fetch())["lat"] == 33.66  # no hint: the first match
    with pytest.raises(WeatherError, match="couldn't find"):
        geocode("Nowhereville", fake_fetch())
    with pytest.raises(WeatherError):
        geocode("   ", fake_fetch())


def test_feed_reports_only_changes_and_survives_going_offline():
    sent = []
    place = {"name": "Berkeley", "lat": 37.87, "lon": -122.27}
    online = [True]

    def fetch(url):
        if not online[0]:
            raise OSError("offline")
        return FORECAST

    feed = WeatherFeed(lambda: place, sent.append, fetch=fetch)
    feed.refresh_now()
    feed.refresh_now()
    assert len(sent) == 1 and sent[0]["place"] == "Berkeley" and sent[0]["current"]["temp"] == 12.3
    online[0] = False
    feed.refresh_now()
    assert sent[-1]["error"].startswith("couldn't reach") and sent[-1]["current"] is not None  # keeps the last forecast


def test_weather_api_sets_and_clears_the_place(camera, tmp_path):
    calls = []
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, weather_fetch=fake_fetch(calls))
    with local_client(app) as c:
        assert c.get("/api/weather").json()["configured"] is False
        assert c.put("/api/weather", json={"place": "Nowhereville"}).status_code == 400
        st = c.put("/api/weather", json={"place": "Paris, France"}).json()
        assert st["place"] == "Paris, Île-de-France" and st["current"]["kind"] == "partly_night"
        assert "latitude=48.85" in calls[-1]
        assert c.put("/api/weather", json={"place": None}).json()["configured"] is False


# ---- the glass ball's shadow map ----

def unpack(grid):
    bits = np.unpackbits(np.frombuffer(base64.b64decode(grid["bits"]), np.uint8))
    return bits[:grid["cols"] * grid["rows"]].reshape(grid["rows"], grid["cols"])


def test_shadow_grid_marks_where_the_shadow_is():
    mask = np.zeros((270, 480), np.uint8)
    mask[100:200, 300:400] = 255  # a hand's shadow, right of centre
    grid = shadow_grid(mask, mask.shape)
    assert (grid["cols"], grid["rows"]) == (64, 36)
    cells = unpack(grid)
    assert cells[20, 46] and not cells[5, 5] and not cells[20, 10]
    assert not unpack(shadow_grid(None, (270, 480))).any()


def test_tracker_sends_a_shadow_map_only_when_it_changes():
    from shadowdesk.tracking import ShadowTracker

    sent = []
    t = ShadowTracker(camera=None, get_calibration=lambda: None, emit=lambda e: None, emit_shadow=sent.append)
    mask = np.zeros((270, 480), np.uint8)
    t._send_shadow(mask, mask.shape, 0.0)
    t._send_shadow(mask, mask.shape, 1.0)  # same picture: not sent again
    mask[0:50, 0:50] = 255
    t._send_shadow(mask, mask.shape, 1.01)  # too soon after the last one
    t._send_shadow(mask, mask.shape, 2.0)
    assert len(sent) == 2 and unpack(sent[1])[0, 0]


# ---- widget options ----

BASE = {"id": "w", "label": "", "x": 100, "y": 100, "w": 300, "h": 300}


def test_widget_options_are_filled_with_defaults():
    z = parse_zone({**BASE, "widget": "weather"}, (1920, 1080))
    assert z.options == {"units": "f", "forecast": True}
    z = parse_zone({**BASE, "widget": "ball", "options": {"tint": "rose"}}, (1920, 1080))
    assert z.options == {"tint": "rose"}
    assert parse_zone({**BASE, "action": {"type": "media", "key": "mute"}}, (1920, 1080)).options is None


@pytest.mark.parametrize("options, message", [
    ({"colour": "red"}, "unknown clock option 'colour'"),
    ({"seconds": "yes"}, "seconds must be true or false"),
    ("big", "options must be an object"),
])
def test_bad_widget_options_are_refused(options, message):
    with pytest.raises(ZoneError, match=message):
        parse_zone({**BASE, "widget": "clock", "options": options}, (1920, 1080))


def test_units_must_be_a_known_choice():
    with pytest.raises(ZoneError, match="units must be one of f, c"):
        parse_zone({**BASE, "widget": "weather", "options": {"units": "k"}}, (1920, 1080))


def geo_fetch(url):
    """A geocoder that only knows bare town names, like the real one."""
    from urllib.parse import parse_qs, urlparse

    name = parse_qs(urlparse(url).query)["name"][0]
    towns = {"Berkeley": [
        {"name": "Berkeley", "latitude": 37.87, "longitude": -122.27, "admin1": "California", "country": "United States", "country_code": "US"},
        {"name": "Berkeley", "latitude": 51.69, "longitude": -2.46, "admin1": "England", "country": "United Kingdom", "country_code": "GB"},
    ], "Paris": GEO["results"]}
    match = [v for k, v in towns.items() if k.lower() == name.lower()]  # it ignores case
    return {"results": match[0]} if match else {}


@pytest.mark.parametrize("query, lat", [
    ("Berkeley", 37.87), ("Berkeley CA", 37.87), ("Berkeley CA USA", 37.87), ("berkeley, california", 37.87),
    ("Berkeley UK", 51.69), ("Berkeley, England", 51.69), ("Paris TX", 33.66), ("Paris France", 48.85),
])
def test_geocode_understands_the_usual_ways_of_writing_a_place(query, lat):
    assert geocode(query, geo_fetch)["lat"] == lat


def test_the_ball_roams_and_is_never_pressed_or_dragged():
    from shadowdesk.zones import parse_scene

    scene = parse_scene({"zones": [
        {**BASE, "id": "ball", "w": 110, "h": 110, "widget": "ball"},
        {**BASE, "id": "play", "x": 600, "action": {"type": "media", "key": "play_pause"}},
    ]}, (1920, 1080))
    assert [z.id for z in scene.pressable()] == ["play"]
