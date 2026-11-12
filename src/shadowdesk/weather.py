"""The weather for one place, from Open-Meteo (free, no account or API key).

The place is typed on the Elements page ("Berkeley", "London, UK") and looked
up once with Open-Meteo's geocoder; its name and coordinates are kept in
data/settings.json as "weather_place". A background thread re-reads the
forecast every `interval` seconds and tells the pages when it changed.

Temperatures are sent in °C; each weather widget converts to its own units.
"""

import json
import logging
import re
import threading
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

log = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
HOURS = 6   # hourly forecast entries sent to the pages
DAYS = 5    # daily forecast entries after today


class WeatherError(ValueError):
    """The place can't be found, or the forecast can't be read."""


def fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ShadowDesk"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read(2_000_000))


# WMO weather codes (what Open-Meteo reports) -> (icon kind, words).
def describe(code: Any, is_day: bool = True) -> tuple[str, str]:
    c = int(code) if isinstance(code, (int, float)) and not isinstance(code, bool) else -1
    if c == 0:
        return ("clear" if is_day else "clear_night"), ("Sunny" if is_day else "Clear")
    if c in (1, 2):
        return ("partly" if is_day else "partly_night"), ("Mostly sunny" if c == 1 and is_day else
                                                          "Mostly clear" if c == 1 else "Partly cloudy")
    if c == 3:
        return "cloudy", "Cloudy"
    if c in (45, 48):
        return "fog", "Fog"
    if 51 <= c <= 57:
        return "rain", "Drizzle"
    if 61 <= c <= 67 or 80 <= c <= 82:
        return "rain", "Heavy rain" if c in (65, 67, 82) else "Rain"
    if 71 <= c <= 77 or c in (85, 86):
        return "snow", "Snow"
    if 95 <= c <= 99:
        return "storm", "Thunderstorms"
    return "cloudy", "—"


def check_place(place: Any) -> dict[str, Any]:
    """A saved place: {"name", "lat", "lon"}; WeatherError if it's malformed."""
    if not isinstance(place, dict) or not isinstance(place.get("name"), str):
        raise WeatherError("the weather place must have a name")
    lat, lon = place.get("lat"), place.get("lon")
    for v, lo, hi in ((lat, -90, 90), (lon, -180, 180)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise WeatherError("the weather place has bad coordinates; set it again")
    return {"name": place["name"][:80], "lat": float(lat), "lon": float(lon)}


US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "dc": "district of columbia", "fl": "florida", "ga": "georgia",
    "hi": "hawaii", "id": "idaho", "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas",
    "ky": "kentucky", "la": "louisiana", "me": "maine", "md": "maryland", "ma": "massachusetts",
    "mi": "michigan", "mn": "minnesota", "ms": "mississippi", "mo": "missouri", "mt": "montana",
    "ne": "nebraska", "nv": "nevada", "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico",
    "ny": "new york", "nc": "north carolina", "nd": "north dakota", "oh": "ohio", "ok": "oklahoma",
    "or": "oregon", "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina", "sd": "south dakota",
    "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington",
    "wv": "west virginia", "wi": "wisconsin", "wy": "wyoming",
}
COUNTRY_ALIASES = {"usa": "us", "america": "us", "uk": "gb", "britain": "gb"}  # what people type -> ISO code
MAX_LOOKUPS = 3 # names tried per search ("Berkeley CA USA", "Berkeley CA", "Berkeley")


def _hint_score(result: dict[str, Any], hint: list[str]) -> int:
    """How many of the extra words ("CA", "USA", "France") fit this match."""
    where = " ".join(str(result.get(k, "")) for k in ("admin1", "admin2", "country")).lower()
    code = str(result.get("country_code", "")).lower()
    score = 0
    for word in hint:
        if COUNTRY_ALIASES.get(word, word) == code \
                or (code == "us" and US_STATES.get(word) == str(result.get("admin1", "")).lower()) \
                or (len(word) > 2 and word in where):
            score += 1
    return score


def geocode(query: Any, fetch: Callable[[str], Any] = fetch_json) -> dict[str, Any]:
    """"Berkeley", "Berkeley CA", "Paris, France" or "94720" -> {"name", "lat", "lon"};
    WeatherError if not found."""
    if not isinstance(query, str) or not query.strip() or len(query) > 100:
        raise WeatherError("type a town or city, like Berkeley or Paris, France")
    # The geocoder matches a place name (or postcode) only. So the name is the part
    # before a comma, or, without one, the longest run of leading words it knows;
    # the words left over pick between the matches.
    head, comma, tail = query.partition(",")
    head_words = head.split()
    tail_words = re.findall(r"[\w.]+", tail.lower().replace(".", ""))
    cuts = [len(head_words)] if comma else list(range(len(head_words), 0, -1))[:MAX_LOOKUPS]
    for n in cuts:
        name = " ".join(head_words[:n])
        try:
            data = fetch(f"{GEOCODE_URL}?{urlencode({'name': name, 'count': 10, 'language': 'en'})}")
        except Exception as exc:
            raise WeatherError(f"couldn't reach the weather service ({type(exc).__name__})") from exc
        results = data.get("results") if isinstance(data, dict) else None
        if not results:
            continue
        hint = [w.lower().strip(".") for w in head_words[n:]] + tail_words
        best = max(results, key=lambda r: _hint_score(r, hint))  # ties: the geocoder's order (biggest first)
        region = best.get("admin1") or best.get("country") or ""
        label = f"{best.get('name', name)}, {region}" if region and region != best.get("name") else best.get("name", name)
        return check_place({"name": label, "lat": best.get("latitude"), "lon": best.get("longitude")})
    raise WeatherError(f"couldn't find {query.strip()!r}; try just the town, like Berkeley")


def forecast_url(place: dict[str, Any]) -> str:
    return FORECAST_URL + "?" + urlencode({
        "latitude": place["lat"], "longitude": place["lon"], "timezone": "auto", "forecast_days": DAYS + 1,
        "current": "temperature_2m,weather_code,is_day",
        "hourly": "temperature_2m,weather_code,is_day",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min",
    })


def parse_forecast(data: Any) -> dict[str, Any]:
    """Open-Meteo's answer -> what the pages show: now, the next hours and days."""
    try:
        cur, hourly, daily = data["current"], data["hourly"], data["daily"]
        now = cur["time"]  # local time at the place, "2026-11-05T22:15"
        kind, text = describe(cur["weather_code"], bool(cur.get("is_day", 1)))
        current = {"temp": round(float(cur["temperature_2m"]), 1), "kind": kind, "text": text}
        hours = []
        for t, temp, code, day in zip(hourly["time"], hourly["temperature_2m"], hourly["weather_code"],
                                      hourly.get("is_day", [1] * len(hourly["time"]))):
            if t > now and temp is not None:
                hours.append({"hour": int(t[11:13]), "temp": round(float(temp), 1), "kind": describe(code, bool(day))[0]})
                if len(hours) == HOURS:
                    break
        days = [{"date": d, "hi": round(float(hi), 1), "lo": round(float(lo), 1), "kind": describe(code)[0]}
                for d, code, hi, lo in zip(daily["time"], daily["weather_code"],
                                           daily["temperature_2m_max"], daily["temperature_2m_min"])
                if hi is not None and lo is not None]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise WeatherError(f"the weather service sent something unexpected ({type(exc).__name__})") from exc
    if not days:
        raise WeatherError("the weather service sent no forecast")
    today = days[0]
    current.update(hi=today["hi"], lo=today["lo"])
    return {"current": current, "hourly": hours, "daily": days[1:DAYS + 1]}


class WeatherFeed:
    """Re-reads the forecast on a background thread every `interval` seconds."""

    def __init__(self, get_place: Callable[[], Any], on_update: Callable[[dict[str, Any]], None],
                 fetch: Callable[[str], Any] = fetch_json, interval: float = 900.0) -> None:
        self.get_place = get_place
        self.on_update = on_update
        self.fetch = fetch
        self.interval = interval
        self.forecast: dict[str, Any] | None = None
        self.error: str | None = None
        self._for: Any = None  # the place the forecast is for
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sent = self.status()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="weather", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _place(self) -> dict[str, Any] | None:
        raw = self.get_place()
        return check_place(raw) if raw is not None else None

    def refresh_now(self) -> None:
        """Read the forecast on this thread (tests, and right after the place changes)."""
        try:
            place = self._place()
            if place is None:
                self.forecast, self.error = None, None
            else:
                if place != self._for:
                    self.forecast = None  # never show another place's weather
                self.forecast = parse_forecast(self.fetch(forecast_url(place)))
                self._for, self.error = place, None
        except WeatherError as exc:
            self.error = str(exc)
        except Exception as exc:  # offline, a timeout, the service down
            self.error = f"couldn't reach the weather service ({type(exc).__name__})"
        if self.error:
            log.warning("weather read failed: %s", self.error)
        status = self.status()
        if status != self._sent:
            self._sent = status
            self.on_update(status)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh_now()
            self._wake.wait(self.interval if self.error is None else min(self.interval, 120))
            self._wake.clear()

    def status(self) -> dict[str, Any]:
        try:
            place = self._place()
        except WeatherError as exc:
            place, self.error = None, str(exc)
        return {"configured": place is not None, "place": place["name"] if place else None,
                "error": self.error, **(self.forecast or {"current": None, "hourly": [], "daily": []})}
