"""Smart-device actions, drawn zones, the timer and the volume slider."""

import http.server
import threading
import time

import pytest

from shadowdesk.actions import ActionError, _call_address, perform, set_master_volume
from shadowdesk.zones import ZoneError, parse_zone, validate_action
from tests.test_server import camera, connect, drain_until, dry_client  # noqa: F401  (fixtures)

SIZE = (1280, 720)
TRIANGLE = [[0, 1], [1, 1], [0.5, 0]]  # points up, in a 300 x 300 rectangle at 100, 100


def zone(**over):
    z = {"id": "z", "label": "Lamp", "x": 100, "y": 100, "w": 300, "h": 300, "repeat": None, "icon": None,
         "action": {"type": "media", "key": "play_pause"}}
    z.update(over)
    return z


def widget(kind, **over):
    return zone(id=kind, label="", action=None, widget=kind, options={}, **over)


# ---- drawn zones ----

def test_a_drawn_zone_only_counts_inside_its_outline():
    z = parse_zone(zone(shape=TRIANGLE), SIZE)
    assert z.contains(250, 350)            # the base of the triangle
    assert z.contains(250, 150)            # near the tip
    assert not z.contains(110, 120)        # in the rectangle's corner, outside the triangle
    assert not z.contains(450, 350)        # outside the rectangle


def test_leaving_a_drawn_zone_needs_a_margin():
    z = parse_zone(zone(shape=TRIANGLE), SIZE)
    assert not z.contains(225, 130)
    assert z.contains(225, 130, margin=12)  # just outside the left edge, within the margin
    assert not z.contains(110, 120, margin=12)


def test_the_outline_moves_with_the_rectangle():
    z = parse_zone(zone(shape=TRIANGLE, x=400), SIZE)
    assert z.contains(550, 350) and not z.contains(250, 350)


def test_a_drawn_zone_has_no_grip():
    assert not parse_zone(zone(shape=TRIANGLE), SIZE).in_grip(105, 105)
    assert parse_zone(zone(), SIZE).in_grip(105, 105)


@pytest.mark.parametrize("shape", [[[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 0]], [[0, 0], [1, 1], ["a", 0]],
                                   [[0, 0], [1, 1], [0, 1, 1]], "triangle", [[0, 0], [1, 1], [True, 0]],
                                   [[0.5, 0.5]] * 65])
def test_bad_shapes_are_refused(shape):
    with pytest.raises(ZoneError, match="shape must be 3 to 64 points"):
        parse_zone(zone(shape=shape), SIZE)


# ---- talking to things in the room ----

def test_address_actions_need_a_web_address():
    assert validate_action({"type": "http_get", "url": "http://192.168.1.50/relay/0?turn=toggle"})["type"] == "http_get"
    for bad in ("ftp://lamp", "lamp.local", "", None):
        with pytest.raises(ZoneError, match="full http:// or https:// address"):
            validate_action({"type": "http_post", "url": bad})


def test_address_actions_honour_dry_run():
    result = perform({"type": "http_post", "url": "http://192.0.2.1/on"}, dry_run=True)
    assert result == "dry run: POST http://192.0.2.1/on"


class _Lamp(http.server.BaseHTTPRequestHandler):
    calls: list[tuple[str, str]] = []

    def _answer(self):
        _Lamp.calls.append((self.command, self.path))
        self.send_response(500 if self.path == "/broken" else 200)
        self.end_headers()
        self.wfile.write(b"ok")

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


@pytest.fixture
def lamp():
    _Lamp.calls = []
    server = http.server.HTTPServer(("127.0.0.1", 0), _Lamp)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_the_device_is_called_with_the_right_method(lamp):
    perform({"type": "http_get", "url": f"{lamp}/on"}, dry_run=False)
    perform({"type": "http_post", "url": f"{lamp}/off"}, dry_run=False)
    assert _Lamp.calls == [("GET", "/on"), ("POST", "/off")]


def test_a_device_that_fails_or_is_missing_is_reported(lamp):
    with pytest.raises(ActionError, match="answered 500"):
        _call_address("GET", f"{lamp}/broken")
    with pytest.raises(ActionError, match="couldn't reach"):
        _call_address("GET", "http://127.0.0.1:1/")


def test_the_volume_honours_dry_run():
    assert set_master_volume(1.7, dry_run=True) == "dry run: volume 100%"


# ---- the slider ----

def test_slider_level_runs_along_the_track_between_the_grips():
    z = parse_zone(widget("volume", x=100, y=100, w=600, h=130), SIZE)
    assert z.slider_level(0) == 0 and z.slider_level(5000) == 1
    assert z.slider_level(400) == pytest.approx(0.5, abs=0.01)


def test_pinching_the_slider_sets_the_volume(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [widget("volume", x=100, y=100, w=600, h=130)]})
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 400, "y": 170})
    page.send_json({"type": "sim_pointer", "x": 400, "y": 170, "pressed": True})
    assert drain_until(page, "volume")["level"] == 0.5
    time.sleep(0.1)  # the slider sets the volume at most about 12 times a second
    page.send_json({"type": "sim_pointer", "x": 5000, "y": 170, "pressed": True})  # dragging past the end holds it at full
    assert drain_until(page, "volume")["level"] == 1.0


# ---- the timer ----

def timer_zone(minutes="5"):
    return {**widget("timer", x=100, y=100, w=240, h=240), "options": {"minutes": minutes}}


def press(page, x=300, y=300):
    page.send_json({"type": "sim_pointer", "x": x, "y": y, "pressed": False})
    page.send_json({"type": "sim_pointer", "x": x, "y": y, "pressed": True})


def test_the_timer_starts_pauses_and_restarts(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [timer_zone()]})
    page, _ = connect(dry_client, "setup")
    press(page)
    started = drain_until(page, "timer")
    assert started["total"] == 300 and started["running"] and started["left"] <= 300
    assert started["elapsed"] >= 0.0
    time.sleep(0.05)
    press(page)
    paused = drain_until(page, "timer")
    assert not paused["running"] and 0 < paused["left"] < 300
    assert paused["elapsed"] > 0.0
    press(page)
    assert drain_until(page, "timer")["running"]


def test_scene_broadcasts_carry_the_running_timers(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [timer_zone()]})
    other, _ = connect(dry_client, "projector")
    page, _ = connect(dry_client, "setup")
    press(page)
    assert drain_until(page, "timer")["running"]
    dry_client.put("/api/scene", json={"zones": [timer_zone()]})  # any scene broadcast carries the timers
    msg = drain_until(other, "scene", limit=40)
    assert msg["timers"]["timer"]["running"] and msg["timers"]["timer"]["total"] == 300


def test_changing_the_length_resets_the_timer(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [timer_zone("5")]})
    page, _ = connect(dry_client, "setup")
    press(page)
    assert drain_until(page, "timer")["running"]
    dry_client.put("/api/scene", json={"zones": [timer_zone("10")]})
    timers = drain_until(page, "scene")["timers"]["timer"]
    assert timers == {"id": "timer", "total": 600, "left": 600.0, "elapsed": 0.0, "rings": 0, "running": False}


def test_bad_timer_lengths_are_refused():
    with pytest.raises(ZoneError, match="minutes must be one of"):
        parse_zone({**timer_zone(), "options": {"minutes": "7"}}, SIZE)


def test_stopwatch_reset_resets_elapsed_time(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [timer_zone("5")]})
    page, _ = connect(dry_client, "setup")
    press(page)
    started = drain_until(page, "timer")
    assert started["running"]
    time.sleep(0.05)
    page.send_json({"type": "timer_reset", "id": "timer"})
    reset = drain_until(page, "timer")
    assert not reset["running"] and reset["elapsed"] == 0.0 and reset["left"] == 300.0


# ---- pressing a drawn zone ----

def test_pinching_inside_the_outline_presses_it_and_outside_does_not(dry_client):  # noqa: F811
    dry_client.put("/api/scene", json={"zones": [zone(shape=TRIANGLE)]})
    page, _ = connect(dry_client, "setup")
    press(page, 110, 120)  # the rectangle's corner, outside the triangle
    time.sleep(0.1)
    assert dry_client.get("/api/scene").json()["fired"] == []
    page.send_json({"type": "sim_pointer", "x": 250, "y": 350, "pressed": False})
    page.send_json({"type": "sim_pointer", "x": 250, "y": 350, "pressed": True})
    fired = drain_until(page, "zone", "fired")
    assert fired["id"] == "z" and fired["ok"]
