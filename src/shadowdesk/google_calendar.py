"""Google Calendar through Google sign-in: read-only, refreshed every minute.

You create an OAuth client ("Desktop app") in Google Cloud once. ShadowDesk
signs you in through your browser with it (PKCE, with a one-time state value
so only a sign-in ShadowDesk started can finish), keeps the refresh token in
data/google_token.json, and reads events from the Calendar API. No secret is
ever sent to the pages; signing out revokes the token with Google.
"""

import base64
import datetime as dt
import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

SCOPE = "https://www.googleapis.com/auth/calendar.readonly"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
API = "https://www.googleapis.com/calendar/v3"
SIGN_IN_TIMEOUT = 600  # seconds a started sign-in stays valid
MAX_CALENDARS = 10
# Event colours by colorId, as Google Calendar shows them (Lavender, Sage, Grape, ...).
EVENT_COLORS = {"1": "#7986cb", "2": "#33b679", "3": "#8e24aa", "4": "#e67c73", "5": "#f6bf26", "6": "#f4511e",
                "7": "#039be5", "8": "#616161", "9": "#3f51b5", "10": "#0b8043", "11": "#d50000"}


class GoogleError(RuntimeError):
    """Signing in or reading the calendar didn't work."""


Http = Callable[[str, str, dict[str, str] | None, dict[str, str] | None], dict[str, Any]]


def http_json(method: str, url: str, form: dict[str, str] | None = None,
              headers: dict[str, str] | None = None) -> dict[str, Any]:
    """One HTTPS request; the JSON answer, or GoogleError with Google's reason."""
    body = urllib.parse.urlencode(form).encode() if form is not None else None
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            info = json.loads(exc.read() or b"{}")
        except ValueError:
            info = {}
        err = info.get("error")
        reason = info.get("error_description") or (err.get("message") if isinstance(err, dict) else err) or exc.reason
        raise GoogleError(f"Google said: {reason}") from exc
    except OSError as exc:
        raise GoogleError(f"couldn't reach Google ({type(exc).__name__})") from exc
    return json.loads(raw) if raw else {}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def parse_client(data: Any) -> tuple[str, str]:
    """Client ID and secret from fields, or from the JSON file Google lets you download."""
    if isinstance(data, dict) and isinstance(data.get("json"), str):
        try:
            blob = json.loads(data["json"])
        except ValueError as exc:
            raise GoogleError("that isn't the JSON file Google gave you") from exc
        data = blob.get("installed") or blob.get("web") or blob
    if not isinstance(data, dict):
        raise GoogleError("give the client ID and client secret")
    cid, secret = str(data.get("client_id") or "").strip(), str(data.get("client_secret") or "").strip()
    if not cid.endswith(".apps.googleusercontent.com") or len(cid) > 200:
        raise GoogleError("the client ID ends in .apps.googleusercontent.com")
    if not secret or len(secret) > 200:
        raise GoogleError("the client secret is missing")
    return cid, secret


def _write_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


class GoogleCalendar:
    def __init__(self, data_dir: Path, http: Http = http_json, clock: Callable[[], float] = time.time) -> None:
        self.client_path = data_dir / "google_client.json"
        self.token_path = data_dir / "google_token.json"
        self.http = http
        self.clock = clock
        self._pending: dict[str, tuple[str, str, float]] = {}  # state -> verifier, redirect uri, started
        self.account: str | None = None

    # ---- stored client and token ----

    def _client(self) -> tuple[str, str]:
        try:
            c = json.loads(self.client_path.read_text(encoding="utf-8"))
            return c["client_id"], c["client_secret"]
        except (OSError, ValueError, KeyError) as exc:
            raise GoogleError("set up the Google client first") from exc

    def _token(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.token_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def configured(self) -> bool:
        return self.client_path.exists()

    def signed_in(self) -> bool:
        tok = self._token()
        return bool(tok and tok.get("refresh_token"))

    def save_client(self, data: Any) -> None:
        cid, secret = parse_client(data)
        _write_private(self.client_path, {"client_id": cid, "client_secret": secret})

    # ---- signing in ----

    def start(self, redirect_uri: str) -> str:
        """The Google page to send the browser to."""
        cid, _ = self._client()
        now = self.clock()
        self._pending = {s: p for s, p in self._pending.items() if now - p[2] < SIGN_IN_TIMEOUT}
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)
        self._pending[state] = (verifier, redirect_uri, now)
        query = {
            "client_id": cid, "redirect_uri": redirect_uri, "response_type": "code", "scope": SCOPE,
            "access_type": "offline", "prompt": "consent", "state": state,
            "code_challenge": _b64(hashlib.sha256(verifier.encode()).digest()), "code_challenge_method": "S256",
        }
        return f"{AUTH_URL}?{urllib.parse.urlencode(query)}"

    def finish(self, state: str, code: str) -> None:
        """Google sent the browser back: swap the code for tokens."""
        pending = self._pending.pop(state, None)
        if pending is None or self.clock() - pending[2] > SIGN_IN_TIMEOUT:
            raise GoogleError("this sign-in wasn't started here or took too long; start it again")
        verifier, redirect_uri, _ = pending
        cid, secret = self._client()
        tok = self.http("POST", TOKEN_URL, {
            "code": code, "client_id": cid, "client_secret": secret, "redirect_uri": redirect_uri,
            "grant_type": "authorization_code", "code_verifier": verifier,
        }, None)
        if not tok.get("refresh_token"):
            raise GoogleError("Google didn't grant lasting access; sign in again and allow it")
        self._store(tok, tok["refresh_token"])

    def _store(self, tok: dict[str, Any], refresh: str) -> None:
        _write_private(self.token_path, {
            "refresh_token": refresh, "access_token": tok.get("access_token"),
            "expires_at": self.clock() + float(tok.get("expires_in", 0)),
        })

    def _access_token(self) -> str:
        tok = self._token()
        if not tok or not tok.get("refresh_token"):
            raise GoogleError("not signed in to Google")
        if tok.get("access_token") and tok.get("expires_at", 0) - 60 > self.clock():
            return tok["access_token"]
        cid, secret = self._client()
        try:
            fresh = self.http("POST", TOKEN_URL, {
                "client_id": cid, "client_secret": secret, "refresh_token": tok["refresh_token"],
                "grant_type": "refresh_token",
            }, None)
        except GoogleError as exc:
            if "invalid_grant" in str(exc) or "expired or revoked" in str(exc).lower():
                self.token_path.unlink(missing_ok=True)
                raise GoogleError("Google sign-in expired or was revoked; sign in again") from exc
            raise
        self._store(fresh, fresh.get("refresh_token") or tok["refresh_token"])
        return fresh["access_token"]

    def sign_out(self) -> None:
        tok = self._token()
        if tok and tok.get("refresh_token"):
            try:
                self.http("POST", REVOKE_URL, {"token": tok["refresh_token"]}, None)
            except GoogleError:
                pass  # forget it here anyway
        self.token_path.unlink(missing_ok=True)
        self.account = None

    # ---- reading events ----

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        return self.http("GET", url, None, {"Authorization": f"Bearer {self._access_token()}"})

    def events(self, now: dt.datetime, tz: dt.tzinfo | None = None, days: int = 2) -> list[dict[str, Any]]:
        """Today's and the next `days` days' events from every calendar shown in Google Calendar."""
        from shadowdesk.calendar_feed import make_event

        tz = tz or dt.datetime.now().astimezone().tzinfo
        today = now.astimezone(tz).replace(hour=0, minute=0, second=0, microsecond=0)
        cals = self._get("/users/me/calendarList", {"minAccessRole": "reader"}).get("items", [])
        shown = [c for c in cals if c.get("selected") or c.get("primary")][:MAX_CALENDARS]
        self.account = next((c.get("id") for c in cals if c.get("primary")), self.account)
        events = []
        for cal in shown:
            items = self._get(f"/calendars/{urllib.parse.quote(cal['id'], safe='')}/events", {
                "timeMin": today.isoformat(), "timeMax": (now + dt.timedelta(days=days)).isoformat(),
                "singleEvents": "true", "orderBy": "startTime", "maxResults": "50",
            }).get("items", [])
            for ev in items:
                if ev.get("status") == "cancelled":
                    continue
                me = next((a for a in ev.get("attendees", []) if a.get("self")), None)
                if me and me.get("responseStatus") == "declined":
                    continue
                start, end = ev.get("start", {}), ev.get("end", {})
                if "date" in start:
                    s = dt.datetime.combine(dt.date.fromisoformat(start["date"]), dt.time.min, tzinfo=tz)
                    e = dt.datetime.combine(dt.date.fromisoformat(end.get("date", start["date"])), dt.time.min, tzinfo=tz)
                    all_day = True
                elif "dateTime" in start:
                    s = dt.datetime.fromisoformat(start["dateTime"])
                    e = dt.datetime.fromisoformat(end.get("dateTime", start["dateTime"]))
                    all_day = False
                else:
                    continue
                color = EVENT_COLORS.get(str(ev.get("colorId"))) or cal.get("backgroundColor")
                ev_dict = make_event(ev.get("summary") or "(no title)", s, e, all_day, now, today, tz,
                                     location=ev.get("location"), color=color)
                if ev_dict is not None:
                    events.append(ev_dict)
        events.sort(key=lambda e: (e["start"], not e["all_day"]))
        return events[:40]

    def status(self) -> dict[str, Any]:
        return {"configured": self.configured(), "signed_in": self.signed_in(), "account": self.account}
