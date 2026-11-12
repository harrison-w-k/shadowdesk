from contextlib import ExitStack

import cv2
import numpy as np
import pytest
from functools import partial

from fastapi.testclient import TestClient

from shadowdesk.calibration import CalibrationError
from shadowdesk.camera import CameraManager
from shadowdesk.pointer import PointerEvent
from shadowdesk.server import create_app
from shadowdesk.zones import ZoneError
from tests.conftest import fake_factory, wait_for


class LocalClient(TestClient):
    """Talks to the app as http://127.0.0.1:8000, websockets included (the
    plain TestClient sends Host: testserver on websockets, which ShadowDesk refuses)."""

    def websocket_connect(self, url, *args, headers=None, **kwargs):
        return super().websocket_connect(url, *args, headers={"host": "127.0.0.1:8000", **(headers or {})}, **kwargs)


local_client = partial(LocalClient, base_url="http://127.0.0.1:8000")


@pytest.fixture
def camera():
    manager = CameraManager(fake_factory(available=(0,)))
    yield manager
    manager.close()


@pytest.fixture
def client(camera, tmp_path):
    with local_client(create_app((1280, 720), camera=camera, data_dir=tmp_path)) as c:
        with ExitStack() as sockets:
            c.sockets = sockets  # websockets opened by connect(), closed before the app stops
            yield c


def connect(client, role):
    """Open a websocket and consume the greeting (hello, the desk elements, live content, then displays)."""
    ws = client.sockets.enter_context(client.websocket_connect(f"/ws?role={role}"))
    hello = ws.receive_json()
    assert hello["type"] == "hello"
    assert ws.receive_json()["type"] == "scene"
    assert ws.receive_json()["type"] == "calendar"
    assert ws.receive_json()["type"] == "now_playing"
    assert ws.receive_json()["type"] == "weather"
    assert ws.receive_json()["type"] == "displays"
    return ws, hello


DISPLAY = {
    "type": "display_info",
    "window": {"width": 1280, "height": 720},
    "screen": {"width": 1280, "height": 720},
    "dpr": 1,
    "fullscreen": True,
}


# ---- pages and config ----

def test_health(client):
    body = client.get("/api/health").json()
    assert body == {"status": "ok", "clients": 0, "projectors": 0, "camera_open": False,
                    "calibrated": False, "shadow_running": False, "shadow_tracking": False,
                    "shadow_mode": "page", "scene": "default", "elements": 0, "airtouch_running": False}


def test_config_reports_projector_size_and_patterns(client):
    body = client.get("/api/config").json()
    assert body["projector"] == {"width": 1280, "height": 720}
    assert "grid" in body["patterns"] and "corners" in body["patterns"]


@pytest.mark.parametrize("path, marker", [
    ("/projector", 'id="cursors"'), ("/setup", 'id="preview"'),
    ("/calibrate", 'id="overlay"'), ("/shadow", 'id="debug"'),
    ("/airtouch", "/api/airtouch/stream"), ("/", "go-elements"),
])
def test_pages_are_served(client, path, marker):
    response = client.get(path)
    assert response.status_code == 200
    assert marker in response.text


def test_bad_projector_size_fails_loudly(tmp_path):
    with pytest.raises(ValueError):
        create_app((0, 720), data_dir=tmp_path)


def test_page_routes_ignore_query_parameters(client):
    # Nothing in the request may choose which file is served.
    response = client.get("/setup?page=../../pyproject.toml&filename=x")
    assert 'id="preview"' in response.text


@pytest.mark.parametrize("path", ["/elements", "/", "/static/ui.js", "/static/ui.css", "/static/icons.js"])
def test_pages_and_shared_files_are_never_used_stale(client, path):
    # A new page with an old cached ui.js breaks the page, so the browser must always check.
    assert client.get(path).headers["cache-control"] == "no-cache"


# ---- websocket: pointer ----

def test_sim_pointer_is_broadcast_to_all_pages(client):
    sender, hello = connect(client, "projector")
    watcher, _ = connect(client, "setup")
    assert hello["projector"] == {"width": 1280, "height": 720}

    sender.send_json({"type": "sim_pointer", "x": 640, "y": 9999})
    expected = {"type": "pointer", "x": 640.0, "y": 720.0, "visible": True, "source": "sim", "pressed": False}
    assert sender.receive_json() == expected
    assert watcher.receive_json() == expected


def test_new_page_gets_last_pointer(client):
    first, _ = connect(client, "setup")
    first.send_json({"type": "sim_pointer", "x": 10, "y": 20})
    first.receive_json()
    with client.websocket_connect("/ws?role=projector") as late:
        assert late.receive_json()["type"] == "hello"
        assert late.receive_json()["type"] == "scene"
        assert late.receive_json()["type"] == "calendar"
        assert late.receive_json()["type"] == "now_playing"
        assert late.receive_json()["type"] == "weather"
        assert late.receive_json()["x"] == 10.0


def test_malformed_message_gets_error_and_connection_survives(client):
    ws, _ = connect(client, "setup")
    ws.send_text("not json")
    assert ws.receive_json()["type"] == "error"
    ws.send_json({"type": "sim_pointer", "x": "left", "y": 1})
    assert ws.receive_json()["type"] == "error"
    ws.send_json({"type": "teleport"})
    assert "unknown message type" in ws.receive_json()["error"]
    ws.send_json({"type": "sim_pointer", "x": 1, "y": 1})
    assert ws.receive_json()["type"] == "pointer"


def test_unknown_role_is_refused(client):
    with client.websocket_connect("/ws?role=spy") as ws:
        assert "unknown role" in ws.receive_json()["error"]


# ---- websocket: patterns and displays ----

def test_pattern_is_broadcast_and_remembered(client):
    setup, _ = connect(client, "setup")
    setup.send_json({"type": "set_pattern", "pattern": "grid"})
    assert setup.receive_json() == {"type": "pattern", "pattern": "grid"}
    _, hello = connect(client, "projector")
    assert hello["pattern"] == "grid"


def test_unknown_pattern_is_rejected(client):
    setup, _ = connect(client, "setup")
    setup.send_json({"type": "set_pattern", "pattern": "plaid"})
    assert "unknown pattern" in setup.receive_json()["error"]


def test_projector_display_info_reaches_setup_page(client):
    setup, _ = connect(client, "setup")
    projector, hello = connect(client, "projector")
    joined = setup.receive_json()
    assert joined == {"type": "displays", "projectors": [{"id": hello["id"]}]}

    projector.send_json(DISPLAY)
    info = setup.receive_json()["projectors"][0]
    assert info["window"] == {"width": 1280.0, "height": 720.0}
    assert info["fullscreen"] is True
    assert client.get("/api/health").json()["projectors"] == 1

    projector.close()
    assert setup.receive_json() == {"type": "displays", "projectors": []}


def test_bad_display_info_is_rejected(client):
    projector, _ = connect(client, "projector")
    projector.send_json({**DISPLAY, "dpr": "big"})
    assert "dpr" in projector.receive_json()["error"]


def test_only_projectors_report_display_info(client):
    setup, _ = connect(client, "setup")
    setup.send_json(DISPLAY)
    assert "only projector pages" in setup.receive_json()["error"]


# ---- camera ----

def test_camera_scan_lists_working_cameras(client):
    found = client.get("/api/cameras").json()
    assert [c["index"] for c in found if c["ok"]] == [0]


def test_camera_open_snapshot_close(client, camera):
    status = client.post("/api/camera/open", json={"index": 0, "width": 320, "height": 240}).json()
    assert status["open"] is True
    assert wait_for(lambda: camera.status()["frames"] > 0)

    snap = client.get("/api/camera/snapshot.jpg")
    assert snap.headers["content-type"] == "image/jpeg"
    image = cv2.imdecode(np.frombuffer(snap.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (240, 320, 3)

    assert client.post("/api/camera/close").json()["open"] is False
    assert client.get("/api/camera/snapshot.jpg").status_code == 503


def test_opening_missing_camera_returns_clear_error(client):
    response = client.post("/api/camera/open", json={"index": 3})
    assert response.status_code == 400
    assert "camera 3 could not be opened" in response.json()["detail"]


def test_open_needs_both_width_and_height(client):
    assert client.post("/api/camera/open", json={"index": 0, "width": 640}).status_code == 400


def test_camera_controls_and_lock(client):
    assert client.get("/api/camera/controls").status_code == 409  # nothing open yet
    client.post("/api/camera/open", json={"index": 0})

    r = client.post("/api/camera/controls", json={"exposure": -5}).json()
    assert r["accepted"] == {"exposure": True} and r["controls"]["exposure"] == -5.0
    assert client.post("/api/camera/controls", json={"zoom": 1}).status_code == 400

    locked = client.post("/api/camera/lock").json()
    assert locked["controls"]["auto_exposure"] == 0.25
    assert client.post("/api/camera/driver-dialog").json() == {"opened": True}


# ---- calibration ----

POINTS = [[60, 50], [580, 45], [590, 430], [50, 440], [320, 240]]


def test_calibration_needs_a_camera_frame(client):
    assert client.post("/api/calibration", json={"camera_points": POINTS}).status_code == 409
    assert client.get("/api/calibration").json() == {"calibrated": False}


def test_calibrate_save_reload_and_map(client, camera, tmp_path):
    client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)

    # A plain grey test frame has no markers to find.
    assert client.post("/api/calibration/detect").status_code == 422

    saved = client.post("/api/calibration", json={"camera_points": POINTS}).json()
    assert saved["calibrated"] is True
    assert saved["camera_size"] == [640, 480] and saved["projector_size"] == [1280, 720]
    assert (tmp_path / "calibration.json").exists()
    assert client.get("/api/health").json()["calibrated"] is True

    # A saved calibration is loaded by the next server start.
    again = create_app((1280, 720), camera=CameraManager(fake_factory()), data_dir=tmp_path)
    with local_client(again) as c2:
        assert c2.get("/api/calibration").json()["calibrated"] is True

    setup, _ = connect(client, "setup")
    mapped = client.post("/api/calibration/map", json={"x": 320, "y": 240}).json()
    assert mapped["inside"] is True
    target = setup.receive_json()
    assert target["type"] == "target" and target["x"] == pytest.approx(mapped["x"])


def test_crossed_handles_get_a_clear_error(client, camera):
    client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)
    crossed = [POINTS[1], POINTS[0], *POINTS[2:]]
    response = client.post("/api/calibration", json={"camera_points": crossed})
    assert response.status_code == 400 and "cross over" in response.json()["detail"]


def test_broken_calibration_file_stops_startup(tmp_path):
    (tmp_path / "calibration.json").write_text("{broken")
    with pytest.raises(CalibrationError, match="delete it and recalibrate"):
        create_app((1280, 720), data_dir=tmp_path)


def test_calibration_for_another_projector_size_is_not_used(client, camera, tmp_path):
    client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)
    client.post("/api/calibration", json={"camera_points": POINTS})
    other = create_app((1920, 1080), camera=CameraManager(fake_factory()), data_dir=tmp_path)
    with local_client(other) as c2:
        assert c2.get("/api/calibration").json()["calibrated"] is False


# ---- shadow pointer ----

def test_shadow_start_refuses_without_calibration(client):
    response = client.post("/api/shadow/start")
    assert response.status_code == 409 and "no calibration" in response.json()["detail"]
    assert client.post("/api/shadow/reference").status_code == 409


def test_shadow_runs_after_calibration(client, camera):
    client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)
    client.post("/api/calibration", json={"camera_points": POINTS})

    assert client.post("/api/shadow/start").json()["running"] is True
    client.post("/api/shadow/reference")
    assert wait_for(lambda: client.get("/api/shadow").json()["has_reference"], timeout=5)

    # A new view (the grid) gets its own reference, taken automatically...
    setup, _ = connect(client, "setup")
    setup.send_json({"type": "set_pattern", "pattern": "grid"})
    setup.receive_json()
    assert client.get("/api/shadow").json()["has_reference"] is False
    assert wait_for(lambda: client.get("/api/shadow").json()["has_reference"], timeout=5)
    # ...and going back to live restores live's reference straight away.
    setup.send_json({"type": "set_pattern", "pattern": "live"})
    setup.receive_json()
    assert client.get("/api/shadow").json()["has_reference"] is True

    r = client.post("/api/shadow/settings", json={"threshold": 0.5}).json()
    assert r["settings"]["threshold"] == 0.5
    assert client.post("/api/shadow/settings", json={"threshold": 9}).status_code == 400
    assert client.post("/api/shadow/stop").json()["running"] is False


# ---- applications on the projector (screen mode) ----

FAKE_SCREENS = [
    {"index": 1, "left": 0, "top": 0, "width": 2560, "height": 1600, "primary": True, "name": "Laptop", "model": "SDC"},
    {"index": 2, "left": 2560, "top": 0, "width": 1280, "height": 720, "primary": False, "name": "Projector", "model": "WSX"},
    {"index": 3, "left": -1920, "top": 0, "width": 1920, "height": 1080, "primary": False, "name": "Monitor", "model": "HPN"},
]


def fake_grabber(index):
    def make():
        import time as _time
        return lambda: (_time.sleep(0.01), np.full((720, 1280, 3), 230, np.uint8))[1]
    return make


@pytest.fixture
def screen_client(camera, tmp_path):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path,
                     screen_lister=lambda: FAKE_SCREENS, grabber_factory=fake_grabber)
    with local_client(app) as c:
        yield c


def test_screens_suggest_the_projector(screen_client):
    body = screen_client.get("/api/screens").json()
    assert body["suggested"] == 2 and len(body["screens"]) == 3


def test_switch_to_screen_mode_and_back(screen_client):
    st = screen_client.post("/api/shadow/mode", json={"mode": "screen"}).json()
    assert st["mode"] == "screen" and st["screen"]["description"] == "display 2 (WSX)"
    assert st["has_reference"] is False  # the light hasn't been measured
    assert screen_client.post("/api/shadow/mode", json={"mode": "page"}).json()["mode"] == "page"


def test_wrong_size_display_is_refused(screen_client):
    r = screen_client.post("/api/shadow/mode", json={"mode": "screen", "screen": 3})
    assert r.status_code == 409 and "display 3 is 1920x1080" in r.json()["detail"]


def test_unknown_mode_is_refused(screen_client):
    assert screen_client.post("/api/shadow/mode", json={"mode": "hologram"}).status_code == 400


def test_measuring_light_needs_screen_mode(screen_client, camera):
    screen_client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)
    screen_client.post("/api/calibration", json={"camera_points": POINTS})
    r = screen_client.post("/api/shadow/light")
    assert r.status_code == 409 and "Windows apps mode" in r.json()["detail"]


def test_light_patterns_are_accepted_but_not_offered(client):
    assert not any(p.startswith("light-") for p in client.get("/api/config").json()["patterns"])
    setup, hello = connect(client, "setup")
    assert hello["light_colours"]["red"] == "#ff0000"
    setup.send_json({"type": "set_pattern", "pattern": "light-grey128"})
    assert setup.receive_json() == {"type": "pattern", "pattern": "light-grey128"}


def test_broken_light_file_stops_startup(tmp_path):
    (tmp_path / "light.npz").write_bytes(b"not a light model")
    with pytest.raises(CalibrationError, match="measure again"):
        create_app((1280, 720), data_dir=tmp_path)


# ---- elements on the desk ----

PLAY = {"id": "play", "label": "Play", "x": 100, "y": 100, "w": 200, "h": 150,
        "action": {"type": "media", "key": "play_pause"}, "repeat": None}


@pytest.fixture
def dry_client(camera, tmp_path):
    with local_client(create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True)) as c:
        with ExitStack() as sockets:
            c.sockets = sockets
            yield c


def test_empty_desk_by_default(dry_client):
    body = dry_client.get("/api/scene").json()
    assert body["zones"] == [] and body["dry_run"] is True
    assert "media" in body["actions"]


def test_saving_elements_reaches_the_projector(dry_client, tmp_path):
    projector, _ = connect(dry_client, "projector")
    r = dry_client.put("/api/scene", json={"hold": 0.3, "zones": [PLAY]})
    assert r.status_code == 200 and r.json()["zones"][0]["id"] == "play"
    assert (tmp_path / "scenes" / "default.json").exists()
    msg = projector.receive_json()
    assert msg["type"] == "scene" and msg["hold"] == 0.3 and msg["zones"][0]["label"] == "Play"


def test_invalid_elements_are_refused(dry_client):
    bad = {**PLAY, "action": {"type": "launch_rockets"}}
    r = dry_client.put("/api/scene", json={"zones": [bad]})
    assert r.status_code == 400 and "unknown action type" in r.json()["detail"]
    assert dry_client.get("/api/scene").json()["zones"] == []


def test_resting_the_pointer_on_an_element_presses_it(dry_client):
    import time as _time

    dry_client.put("/api/scene", json={"hold": 0.05, "press": "touch", "zones": [PLAY]})
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 150, "y": 150})
    assert page.receive_json()["type"] == "pointer"
    assert page.receive_json() == {"type": "zone", "id": "play", "state": "enter", "hold": 0.05}
    _time.sleep(0.08)
    page.send_json({"type": "sim_pointer", "x": 152, "y": 150})
    assert page.receive_json()["type"] == "pointer"
    fired = page.receive_json()
    assert fired["type"] == "zone" and fired["state"] == "fired" and fired["ok"] is True
    assert fired["result"] == "dry run: media key play_pause"
    assert dry_client.get("/api/scene").json()["fired"][0]["id"] == "play"


def test_test_button_presses_now(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    r = dry_client.post("/api/scene/test/play").json()
    assert r["ok"] and r["source"] == "test"
    assert dry_client.post("/api/scene/test/nope").status_code == 404


def test_media_preset(dry_client):
    zones = dry_client.get("/api/scene/presets/media").json()["zones"]
    assert dry_client.put("/api/scene", json={"zones": zones}).status_code == 200


def test_changing_elements_retakes_the_reference(dry_client, camera):
    dry_client.post("/api/camera/open", json={"index": 0})
    assert wait_for(lambda: camera.status()["frames"] > 0)
    dry_client.post("/api/calibration", json={"camera_points": POINTS})
    dry_client.post("/api/shadow/start")
    dry_client.post("/api/shadow/reference")
    assert wait_for(lambda: dry_client.get("/api/shadow").json()["has_reference"], timeout=5)
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    status = dry_client.get("/api/shadow").json()
    assert status["has_reference"] is False and "elements changed" in status["note"]
    dry_client.post("/api/shadow/stop")


def test_broken_scene_file_stops_startup(tmp_path):
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "default.json").write_text("{nope")
    with pytest.raises(ZoneError, match="not a valid scene"):
        create_app((1280, 720), data_dir=tmp_path)


# ---- only ShadowDesk's own pages may drive it ----

def test_other_websites_cannot_connect_to_the_pointer(dry_client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with dry_client.websocket_connect("/ws?role=setup", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()


def test_our_own_pages_can_connect(dry_client):
    with dry_client.websocket_connect("/ws?role=setup", headers={"origin": "http://127.0.0.1:8000"}) as ws:
        assert ws.receive_json()["type"] == "hello"


def test_other_websites_cannot_change_or_fire_elements(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    evil = {"origin": "https://evil.example"}
    assert dry_client.put("/api/scene", json={"zones": []}, headers=evil).status_code == 403
    assert dry_client.post("/api/scene/test/play", headers=evil).status_code == 403
    assert dry_client.get("/api/scene").json()["zones"][0]["id"] == "play"


def test_dns_rebinding_host_is_refused(dry_client):
    assert dry_client.get("/api/health", headers={"host": "evil.example:8000"}).status_code == 403


def test_bind_address_is_allowed_too():
    from shadowdesk.__main__ import allowed_hosts

    assert "192.168.1.20" in allowed_hosts("192.168.1.20")
    assert allowed_hosts("0.0.0.0") == ("127.0.0.1", "localhost", "[::1]")


# ---- scenes ----

def test_starts_on_the_default_scene(dry_client):
    body = dry_client.get("/api/scene").json()
    assert body["name"] == "default" and body["scenes"] == ["default"]
    assert body["actions"]["scene"]["options"] == {"default": "default"}


def test_new_scene_becomes_active_and_is_remembered(dry_client, camera, tmp_path):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    body = dry_client.post("/api/scenes", json={"name": "Music"}).json()
    assert body["name"] == "Music" and body["zones"] == [] and body["scenes"] == ["default", "Music"]
    # Restarting comes back to the scene that was active.
    again = create_app((1280, 720), camera=CameraManager(fake_factory()), data_dir=tmp_path)
    with local_client(again) as c2:
        assert c2.get("/api/scene").json()["name"] == "Music"


def test_copying_a_scene(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    body = dry_client.post("/api/scenes", json={"name": "work", "copy_current": True}).json()
    assert [z["id"] for z in body["zones"]] == ["play"]


def test_scene_names_are_checked(dry_client):
    assert dry_client.post("/api/scenes", json={"name": "../secrets"}).status_code == 400
    dry_client.post("/api/scenes", json={"name": "Music"})
    r = dry_client.post("/api/scenes", json={"name": "music"})  # same file on Windows
    assert r.status_code == 409 and "'Music'" in r.json()["detail"]


def test_switching_scenes_reaches_the_projector(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    dry_client.post("/api/scenes", json={"name": "Music"})
    projector, _ = connect(dry_client, "projector")
    dry_client.post("/api/scenes/activate", json={"name": "default"})
    msg = projector.receive_json()
    assert msg["type"] == "scene" and msg["name"] == "default" and msg["zones"][0]["id"] == "play"
    assert dry_client.post("/api/scenes/activate", json={"name": "nope"}).status_code == 404


def test_an_element_can_switch_scenes(dry_client):
    dry_client.post("/api/scenes", json={"name": "Music"})
    dry_client.post("/api/scenes/activate", json={"name": "default"})
    to_music = {**PLAY, "id": "go", "action": {"type": "scene", "scene": "Music"}}
    dry_client.put("/api/scene", json={"zones": [to_music]})
    r = dry_client.post("/api/scene/test/go").json()
    assert r["ok"] and r["result"] == "switched to scene Music"  # happens even in dry run
    assert dry_client.get("/api/scene").json()["name"] == "Music"


def test_switching_to_a_deleted_scene_fails_clearly(dry_client):
    # (also: the unsaved default scene must still be there to come back to)
    dry_client.post("/api/scenes", json={"name": "Gone"})
    dry_client.post("/api/scenes/activate", json={"name": "default"})
    dry_client.put("/api/scene", json={"zones": [{**PLAY, "action": {"type": "scene", "scene": "Gone"}}]})
    assert dry_client.delete("/api/scenes/Gone").status_code == 200
    r = dry_client.post("/api/scene/test/play").json()
    assert r["ok"] is False and "no scene 'Gone'" in r["result"]


def test_the_active_scene_cannot_be_deleted(dry_client):
    r = dry_client.delete("/api/scenes/default")
    assert r.status_code == 409 and "switch to another scene" in r.json()["detail"]


def test_broken_settings_file_stops_startup(tmp_path):
    from shadowdesk.settings import SettingsError

    (tmp_path / "settings.json").write_text("{nope")
    with pytest.raises(SettingsError, match="not valid JSON"):
        create_app((1280, 720), data_dir=tmp_path)



# ---- pinch: press and drag ----

def drain_until(ws, kind, state=None, limit=10):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind and (state is None or msg.get("state") == state):
            return msg
    raise AssertionError(f"no {kind} {state}")


def test_pinch_on_an_element_presses_it(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})  # pinch is the default
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 220, "y": 200})
    page.send_json({"type": "sim_pointer", "x": 220, "y": 200, "pressed": True})
    fired = drain_until(page, "zone", "fired")
    assert fired["id"] == "play" and fired["result"] == "dry run: media key play_pause"


def test_pinch_mode_does_not_press_on_rest(dry_client):
    import time as _time

    dry_client.put("/api/scene", json={"hold": 0.05, "zones": [PLAY]})
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 220, "y": 200})
    _time.sleep(0.1)
    page.send_json({"type": "sim_pointer", "x": 221, "y": 200})
    _time.sleep(0.1)
    assert dry_client.get("/api/scene").json()["fired"] == []


def test_pinching_the_grip_drags_the_element_and_saves(dry_client, tmp_path):
    dry_client.put("/api/scene", json={"zones": [PLAY]})  # at 100,100 200x150, grip 48 px
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 110, "y": 110, "pressed": True})
    assert drain_until(page, "zone", "grab")["id"] == "play"
    page.send_json({"type": "sim_pointer", "x": 410, "y": 310, "pressed": True})
    moved = drain_until(page, "zone_move")
    assert (moved["x"], moved["y"]) == (400, 300)
    page.send_json({"type": "sim_pointer", "x": 410, "y": 310, "pressed": False})
    drain_until(page, "zone", "drop")
    saved = dry_client.get("/api/scene").json()["zones"][0]
    assert (saved["x"], saved["y"]) == (400, 300)
    assert '"x": 400' in (tmp_path / "scenes" / "default.json").read_text()
    assert dry_client.get("/api/scene").json()["fired"] == []  # grabbing isn't pressing


def test_dragged_element_stays_on_the_desk(dry_client):
    dry_client.put("/api/scene", json={"zones": [PLAY]})
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 110, "y": 110, "pressed": True})
    page.send_json({"type": "sim_pointer", "x": 5000, "y": -50, "pressed": True})
    moved = drain_until(page, "zone_move")
    assert (moved["x"], moved["y"]) == (1280 - 200, 0)


def test_bad_press_mode_is_refused(dry_client):
    r = dry_client.put("/api/scene", json={"press": "stare", "zones": []})
    assert r.status_code == 400 and "press must be one of" in r.json()["detail"]


# ---- hands working Windows (apps mode) ----

def test_window_control_needs_apps_mode(dry_client):
    r = dry_client.post("/api/desk-control", json={"enabled": True})
    assert r.status_code == 409 and "Windows apps mode" in r.json()["detail"]


def test_window_control_switches_on_in_apps_mode(camera, tmp_path):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True,
                     screen_lister=lambda: FAKE_SCREENS, grabber_factory=fake_grabber)
    with local_client(app) as c:
        c.post("/api/shadow/mode", json={"mode": "screen"})
        st = c.post("/api/desk-control", json={"enabled": True}).json()
        assert st["enabled"] is True and st["display"] == "display 2 (WSX)"
        assert c.get("/api/shadow").json()["desk_control"]["enabled"] is True
        c.post("/api/shadow/mode", json={"mode": "page"})  # leaving apps mode switches it off
        assert c.get("/api/shadow").json()["desk_control"]["enabled"] is False


def test_hidden_elements_are_not_pressed_in_apps_mode(camera, tmp_path):
    import asyncio

    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True,
                     screen_lister=lambda: FAKE_SCREENS, grabber_factory=fake_grabber)
    with local_client(app) as c:
        c.put("/api/scene", json={"zones": [PLAY]})
        c.post("/api/shadow/mode", json={"mode": "screen"})
        tracker = app.state.tracker
        # A hand pinching right on the element, while apps cover the desk.
        for pressed in (False, True, True, False):
            tracker.emit(PointerEvent(x=220, y=200, visible=True, source="shadow", pressed=pressed))
        import time as _time
        _time.sleep(0.2)
        assert c.get("/api/scene").json()["fired"] == []


# ---- widgets: calendar and now playing ----

CAL = (b"BEGIN:VCALENDAR\nVERSION:2.0\nPRODID:-//t//EN\nBEGIN:VEVENT\nUID:1\nSUMMARY:Far future\n"
       b"DTSTART:29990101T100000Z\nDTEND:29990101T110000Z\nEND:VEVENT\nEND:VCALENDAR\n")


def test_connect_and_disconnect_the_calendar(camera, tmp_path):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, calendar_fetch=lambda u: CAL)
    with local_client(app) as c:
        assert c.get("/api/calendar").json()["connected"] is False
        assert c.put("/api/calendar", json={"url": "ftp://nope"}).status_code == 400
        url = "https://calendar.google.com/calendar/ical/me/private-SECRET/basic.ics"
        st = c.put("/api/calendar", json={"url": url}).json()
        assert st["connected"] and st["error"] is None and st["address"] == "calendar.google.com/…"
        assert "SECRET" not in str(st)
        assert '"calendar_url"' in (tmp_path / "settings.json").read_text()  # kept only on this computer
        assert c.put("/api/calendar", json={"url": None}).json()["connected"] is False


def test_widget_without_action_never_presses(dry_client):
    clock = {"id": "clock", "label": "", "x": 100, "y": 100, "w": 300, "h": 120, "widget": "clock"}
    dry_client.put("/api/scene", json={"zones": [clock]})
    page, _ = connect(dry_client, "setup")
    page.send_json({"type": "sim_pointer", "x": 300, "y": 150, "pressed": True})
    page.receive_json()
    import time as _time
    _time.sleep(0.1)
    assert dry_client.get("/api/scene").json()["fired"] == []


def test_now_playing_reaches_the_pages(camera, tmp_path):
    song = {"title": "Song", "artist": "Band", "album": "", "status": "playing", "app": "Spotify"}
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, media_reader=lambda: song)
    with local_client(app) as c:
        assert wait_for(lambda: c.get("/api/now-playing").json()["playing"] == {**song, "art": None})


def test_cover_art_is_served(camera, tmp_path):
    import numpy as np
    cover = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))[1].tobytes()
    song = {"title": "Song", "artist": "Band", "album": "", "status": "playing", "app": "Spotify", "_art": cover}
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, media_reader=lambda: song)
    with local_client(app) as c:
        assert wait_for(lambda: c.get("/api/now-playing").json()["playing"] is not None)
        art_id = c.get("/api/now-playing").json()["playing"]["art"]
        r = c.get(f"/api/now-playing/art?v={art_id}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_no_cover_is_404(dry_client):
    assert dry_client.get("/api/now-playing/art").status_code == 404
