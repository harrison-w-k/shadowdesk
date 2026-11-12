import base64
import datetime as dt
import hashlib
import json
import urllib.parse

import pytest

from shadowdesk.calendar_feed import CalendarFeed
from shadowdesk.camera import CameraManager
from shadowdesk.google_calendar import (
    AUTH_URL, REVOKE_URL, SCOPE, SIGN_IN_TIMEOUT, TOKEN_URL, GoogleCalendar, GoogleError, parse_client,
)
from shadowdesk.server import create_app
from tests.conftest import fake_factory
from tests.test_server import local_client

CID = "123-abc.apps.googleusercontent.com"
SECRET = "GOCSPX-very-secret"
TZ = dt.timezone(dt.timedelta(hours=-8))
NOW = dt.datetime(2026, 11, 5, 12, 0, tzinfo=TZ)


class FakeGoogle:
    """Answers like Google's token, revoke and Calendar endpoints, and remembers each request."""

    def __init__(self):
        self.calls = []
        self.refresh_error = None
        self.calendars = [{"id": "me@example.com", "primary": True, "selected": True},
                          {"id": "team#holiday@group.v.calendar.google.com", "selected": True},
                          {"id": "hidden@example.com", "selected": False}]
        self.events = {
            "me@example.com": [
                {"summary": "Standup", "start": {"dateTime": "2026-11-05T09:00:00-08:00"},
                 "end": {"dateTime": "2026-11-05T09:15:00-08:00"}},
                {"summary": "Lunch", "start": {"dateTime": "2026-11-05T13:00:00-08:00"},
                 "end": {"dateTime": "2026-11-05T14:00:00-08:00"}},
                {"summary": "Cancelled", "status": "cancelled", "start": {"dateTime": "2026-11-05T15:00:00-08:00"},
                 "end": {"dateTime": "2026-11-05T16:00:00-08:00"}},
                {"summary": "Declined", "attendees": [{"email": "me@example.com", "self": True,
                                                        "responseStatus": "declined"}],
                 "start": {"dateTime": "2026-11-05T16:00:00-08:00"}, "end": {"dateTime": "2026-11-05T17:00:00-08:00"}},
            ],
            "team#holiday@group.v.calendar.google.com": [
                {"summary": "Holiday", "start": {"date": "2026-11-05"}, "end": {"date": "2026-11-06"}},
            ],
            "hidden@example.com": [
                {"summary": "Hidden", "start": {"dateTime": "2026-11-05T10:00:00-08:00"},
                 "end": {"dateTime": "2026-11-05T11:00:00-08:00"}},
            ],
        }

    def __call__(self, method, url, form=None, headers=None):
        self.calls.append((method, url, form, headers))
        if url == TOKEN_URL and form["grant_type"] == "authorization_code":
            return {"access_token": "AT1", "refresh_token": "RT1", "expires_in": 3600}
        if url == TOKEN_URL and form["grant_type"] == "refresh_token":
            if self.refresh_error:
                raise GoogleError(self.refresh_error)
            return {"access_token": "AT2", "expires_in": 3600}
        if url == REVOKE_URL:
            return {}
        path = urllib.parse.urlparse(url).path
        if path.endswith("/users/me/calendarList"):
            return {"items": self.calendars}
        if path.endswith("/events"):
            cal = urllib.parse.unquote(path.split("/calendars/")[1].removesuffix("/events"))
            return {"items": self.events.get(cal, [])}
        raise AssertionError(f"unexpected request {method} {url}")


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def fake():
    return FakeGoogle()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def google(tmp_path, fake, clock):
    g = GoogleCalendar(tmp_path, http=fake, clock=clock)
    g.save_client({"client_id": CID, "client_secret": SECRET})
    return g


def sign_in(g):
    q = urllib.parse.parse_qs(urllib.parse.urlparse(g.start("http://127.0.0.1:8000/cb")).query)
    g.finish(q["state"][0], "CODE")
    return q


# ---- the client ----

def test_client_from_fields_or_the_downloaded_json():
    assert parse_client({"client_id": f" {CID} ", "client_secret": SECRET}) == (CID, SECRET)
    blob = json.dumps({"installed": {"client_id": CID, "client_secret": SECRET, "project_id": "x"}})
    assert parse_client({"json": blob}) == (CID, SECRET)


@pytest.mark.parametrize("bad", [
    {"client_id": "nope", "client_secret": SECRET},
    {"client_id": CID, "client_secret": ""},
    {"json": "{not json"},
    "just a string",
])
def test_bad_clients_are_refused(bad):
    with pytest.raises(GoogleError):
        parse_client(bad)


def test_start_needs_a_client(tmp_path, fake):
    with pytest.raises(GoogleError, match="client first"):
        GoogleCalendar(tmp_path, http=fake).start("http://127.0.0.1:8000/cb")


# ---- signing in ----

def test_start_asks_for_lasting_read_only_access_with_pkce(google):
    url = google.start("http://127.0.0.1:8000/cb")
    assert url.startswith(AUTH_URL + "?")
    q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
    assert q["client_id"] == CID and q["scope"] == SCOPE and q["redirect_uri"] == "http://127.0.0.1:8000/cb"
    assert q["access_type"] == "offline" and q["prompt"] == "consent" and q["response_type"] == "code"
    assert q["code_challenge_method"] == "S256" and len(q["state"]) >= 24
    assert SECRET not in url


def test_finish_swaps_the_code_with_the_matching_verifier(google, fake, tmp_path):
    q = sign_in(google)
    _, url, form, _ = fake.calls[-1]
    assert url == TOKEN_URL and form["code"] == "CODE" and form["redirect_uri"] == "http://127.0.0.1:8000/cb"
    challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
    assert challenge == q["code_challenge"][0]
    assert google.signed_in()
    assert json.loads((tmp_path / "google_token.json").read_text())["refresh_token"] == "RT1"


def test_finish_refuses_a_sign_in_it_didnt_start(google):
    with pytest.raises(GoogleError, match="wasn't started here"):
        google.finish("made-up-state", "CODE")
    assert not google.signed_in()


def test_a_state_works_only_once(google):
    q = sign_in(google)
    with pytest.raises(GoogleError):
        google.finish(q["state"][0], "CODE")


def test_a_slow_sign_in_expires(google, clock):
    url = google.start("http://127.0.0.1:8000/cb")
    state = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0]
    clock.t += SIGN_IN_TIMEOUT + 1
    with pytest.raises(GoogleError, match="took too long"):
        google.finish(state, "CODE")


def test_sign_in_without_lasting_access_is_refused(google, fake):
    fake_call = fake.__call__

    def no_refresh(method, url, form=None, headers=None):
        out = fake_call(method, url, form, headers)
        return {k: v for k, v in out.items() if k != "refresh_token"}

    google.http = no_refresh
    with pytest.raises(GoogleError, match="lasting access"):
        sign_in(google)
    assert not google.signed_in()


# ---- tokens ----

def test_access_token_is_reused_then_refreshed(google, fake, clock):
    sign_in(google)
    google.events(NOW, TZ)
    assert all(c[3]["Authorization"] == "Bearer AT1" for c in fake.calls if c[0] == "GET")
    clock.t += 3600
    fake.calls.clear()
    google.events(NOW, TZ)
    assert fake.calls[0][1] == TOKEN_URL and fake.calls[0][2]["refresh_token"] == "RT1"
    assert all(c[3]["Authorization"] == "Bearer AT2" for c in fake.calls if c[0] == "GET")
    assert google.signed_in()  # Google didn't send a new refresh token, so the old one is kept


def test_a_revoked_sign_in_is_forgotten(google, fake, clock):
    sign_in(google)
    clock.t += 3600
    fake.refresh_error = "Google said: Token has been expired or revoked."
    with pytest.raises(GoogleError, match="sign in again"):
        google.events(NOW, TZ)
    assert not google.signed_in()


def test_sign_out_revokes_and_forgets(google, fake, tmp_path):
    sign_in(google)
    google.sign_out()
    assert fake.calls[-1][1] == REVOKE_URL and fake.calls[-1][2] == {"token": "RT1"}
    assert not (tmp_path / "google_token.json").exists()
    assert google.status() == {"configured": True, "signed_in": False, "account": None}


# ---- events ----

def test_events_from_every_shown_calendar(google, fake):
    sign_in(google)
    events = google.events(NOW, TZ)
    assert [e["title"] for e in events] == ["Holiday", "Standup", "Lunch"]
    holiday, standup, lunch = events
    assert holiday["all_day"] and holiday["today"] and not holiday["done"]
    assert standup["done"] and not lunch["done"]
    assert lunch["start"] == "2026-11-05T13:00:00-08:00"
    assert google.status()["account"] == "me@example.com"
    # the calendar ID with a "#" is sent escaped, and the hidden calendar isn't read
    urls = [c[1] for c in fake.calls if c[0] == "GET"]
    assert any("team%23holiday" in u for u in urls) and not any("hidden" in u for u in urls)


def test_the_feed_prefers_google(google, tmp_path):
    sign_in(google)
    seen = []
    feed = CalendarFeed(get_url=lambda: "https://example.com/cal.ics", on_update=seen.append,
                        fetch=lambda u: (_ for _ in ()).throw(AssertionError("iCal read")),
                        now=lambda: NOW, google=google)
    feed.refresh_now()
    st = feed.status()
    assert st["source"] == "google" and st["connected"] and st["error"] is None
    assert [e["title"] for e in st["events"]] == ["Holiday", "Standup", "Lunch"]
    assert "RT1" not in json.dumps(st) and "AT1" not in json.dumps(st) and SECRET not in json.dumps(st)


# ---- server ----

@pytest.fixture
def app_client(tmp_path, fake):
    camera = CameraManager(fake_factory(available=(0,)))
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, google_http=fake)
    with local_client(app) as c:
        yield c
    camera.close()


def test_google_sign_in_through_the_server(app_client, fake):
    c = app_client
    assert c.post("/api/google/start").status_code == 409  # no client yet
    assert c.put("/api/google/client", json={"client_id": "nope", "client_secret": "x"}).status_code == 400
    st = c.put("/api/google/client", json={"client_id": CID, "client_secret": SECRET}).json()
    assert st["google"] == {"configured": True, "signed_in": False, "account": None}
    assert SECRET not in json.dumps(st)

    url = c.post("/api/google/start").json()["url"]
    q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
    assert q["redirect_uri"] == "http://127.0.0.1:8000/api/google/callback"
    done = c.get("/api/google/callback", params={"state": q["state"], "code": "CODE"})
    assert done.status_code == 200 and "Signed in" in done.text

    st = c.get("/api/calendar").json()
    assert st["source"] == "google" and st["google"]["signed_in"]
    for secret in (SECRET, "RT1", "AT1"):
        assert secret not in json.dumps(st)

    st = c.post("/api/google/sign-out").json()
    assert st["source"] is None and not st["google"]["signed_in"]


def test_callback_with_a_wrong_state_fails(app_client):
    app_client.put("/api/google/client", json={"client_id": CID, "client_secret": SECRET})
    r = app_client.get("/api/google/callback", params={"state": "made-up", "code": "CODE"})
    assert r.status_code == 400 and "start it again" in r.text


def test_callback_error_text_cant_escape_the_page(app_client):
    r = app_client.get("/api/google/callback", params={"error": "</script><script>alert(1)</script>"})
    assert r.status_code == 400
    assert "<script>alert" not in r.text
    assert r.text.count("</script>") == 1
    assert "\\u003c/script\\u003e" in r.text


def test_google_endpoints_refuse_other_sites(app_client):
    r = app_client.post("/api/google/start", headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = app_client.put("/api/google/client", json={"client_id": CID, "client_secret": SECRET},
                       headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_google_events_bring_colour_and_location(google, fake):
    fake.calendars[1]["backgroundColor"] = "#9fe1e7"
    fake.events["me@example.com"][1].update(colorId="11", location="Café  Strada\n Berkeley")
    sign_in(google)
    holiday, standup, lunch = google.events(NOW, TZ)
    assert lunch["color"] == "#da5234" and lunch["location"] == "Café Strada Berkeley"  # Tomato, in the palette
    assert holiday["color"] == "#4b99d2"  # its calendar's colour, as the nearest palette colour
    assert standup["color"] is None and standup["location"] == ""


def test_ticker_colour_is_saved_and_checked(app_client, tmp_path):
    assert app_client.get("/api/calendar").json()["color"] is None
    assert app_client.put("/api/calendar/color", json={"color": "red;x"}).status_code == 400
    assert app_client.put("/api/calendar/color", json={"color": "#039BE5"}).json()["color"] == "#039be5"
    assert json.loads((tmp_path / "settings.json").read_text())["calendar_color"] == "#039be5"
    assert app_client.put("/api/calendar/color", json={"color": None}).json()["color"] is None
    r = app_client.put("/api/calendar/color", json={"color": "#039be5"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
