import threading
import time

import numpy as np
import pytest

from shadowdesk.airtouch import AirTouch, SwipeDetector
from shadowdesk.camera import CameraError

W, H, FPS = 320, 240, 20


def frame(x, y, size=60, bg=40):
    f = np.full((H, W, 3), bg, np.uint8)
    f[int(y):int(y) + size, int(x):int(x) + size] = 230
    return f


def run(detector, path, start=10.0):
    """Feed a hand's path (one position per frame); return every gesture seen."""
    seen = []
    for i, (x, y) in enumerate(path):
        g = detector.update(start + i / FPS, frame(x, y))
        if g:
            seen.append(g)
    return seen


def line(a, b, frames):
    return [(a[0] + (b[0] - a[0]) * i / (frames - 1), a[1] + (b[1] - a[1]) * i / (frames - 1)) for i in range(frames)]


def test_a_fast_swipe_across_the_picture_is_seen_in_each_direction():
    # The picture is a mirror: a hand going left to right on the raw frame is the person's LEFT.
    assert run(SwipeDetector(), line((10, 90), (250, 90), 9)) == ["swipe_left"]
    assert run(SwipeDetector(), line((250, 90), (10, 90), 9)) == ["swipe_right"]
    assert run(SwipeDetector(), line((130, 10), (130, 170), 9)) == ["swipe_down"]
    assert run(SwipeDetector(), line((130, 170), (130, 10), 9)) == ["swipe_up"]


def test_a_slow_movement_is_not_a_swipe():
    assert run(SwipeDetector(), line((10, 90), (250, 90), 40)) == []  # two seconds across


def test_a_short_movement_is_not_a_swipe():
    assert run(SwipeDetector(), line((100, 90), (160, 90), 8)) == []


def test_a_diagonal_wobble_is_not_a_swipe():
    assert run(SwipeDetector(), line((10, 10), (230, 180), 9)) == []


def test_the_whole_picture_changing_is_not_a_swipe():
    d = SwipeDetector()
    seen = [d.update(10 + i / FPS, np.full((H, W, 3), 40 + 150 * (i % 2), np.uint8)) for i in range(12)]
    assert seen == [None] * 12  # a light switching on, not a hand


def test_a_still_picture_is_quiet():
    d = SwipeDetector()
    assert [d.update(10 + i / FPS, frame(100, 100)) for i in range(20)] == [None] * 20


def test_one_swipe_does_not_fire_twice_but_the_next_one_after_the_pause_does():
    d = SwipeDetector()
    assert run(d, line((10, 90), (250, 90), 9)) == ["swipe_left"]
    assert run(d, line((250, 90), (10, 90), 9), start=10.5) == []        # inside the cooldown
    for t in (12.0, 12.2):  # the hand leaves the picture, then comes back
        d.update(t, np.full((H, W, 3), 40, np.uint8))
    assert run(d, line((250, 90), (10, 90), 9), start=12.5) == ["swipe_right"]


# ---- the webcam thread ----

class FakeCam:
    def __init__(self, frames):
        self.frames, self.released = list(frames), False

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


def wait_for(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_the_runner_reports_swipes_and_lets_the_webcam_go():
    cam = FakeCam(frame(x, 90) for x, _ in line((10, 90), (250, 90), 9))
    clock = iter(10 + i / FPS for i in range(1000))
    seen = []
    air = AirTouch(seen.append, source_factory=lambda i, w, h: cam, clock=lambda: next(clock))
    air.FRAME_PAUSE = 0
    air.start(1)
    assert wait_for(lambda: seen)
    assert seen == ["swipe_left"] and air.status()["last"]["gesture"] == "swipe_left"
    air.stop()
    assert cam.released and not air.running


def test_the_runner_shares_the_webcam_picture_mirrored_with_the_hands_path():
    import cv2

    # a hand drifting slowly back and forth near the raw frame's left edge: tracked, never a swipe
    drift = [100 + 6 * (i % 8) if (i // 8) % 2 == 0 else 142 - 6 * (i % 8) for i in range(3000)]
    cam = FakeCam(frame(x, 90) for x in drift)
    clock = iter(10 + i / FPS for i in range(100000))
    seen = []
    air = AirTouch(seen.append, source_factory=lambda i, w, h: cam, clock=lambda: next(clock))
    air.FRAME_PAUSE = 0.005
    assert air.jpeg() == (0, None) and air.frame_id() == 0  # nothing before it starts
    air.start(0)
    assert wait_for(lambda: air.frame_id() > 20)
    frame_id, data = air.jpeg()
    assert frame_id > 20
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).astype(int)
    assert picture.shape == (H, W, 3)
    # mirrored: the hand, between x 100 and 202 on the raw frame, shows between 118 and 220; never at the far left
    assert picture[120, 60].mean() < 100 and picture[120, 118:220].mean() > 100
    # its path is drawn on in light blue (BGR 255, 211, 143), which nothing grey can be
    blue = (picture[:, :, 0] - picture[:, :, 2]) > 60
    assert blue[:, 110:230].any() and not blue[:, :100].any()
    assert seen == []
    air.stop()
    assert air.jpeg() == (0, None)  # the webcam is let go, so there is no picture
    air.stop()
    assert air.jpeg() == (0, None)  # the webcam is let go, so there is no picture


def test_a_webcam_that_will_not_open_is_reported():
    def refuse(i, w, h):
        raise CameraError("camera 3 could not be opened")

    air = AirTouch(lambda g: None, source_factory=refuse)
    air.start(3)
    assert wait_for(lambda: air.status()["error"])
    assert "could not be opened" in air.status()["error"] and not air.running


def test_a_webcam_that_stops_is_reported():
    air = AirTouch(lambda g: None, source_factory=lambda i, w, h: FakeCam([]))
    air.start(0)
    assert wait_for(lambda: air.status()["error"], timeout=5)
    assert "stopped delivering frames" in air.status()["error"]
    air.stop()


# ---- through the server ----

from contextlib import ExitStack  # noqa: E402

from shadowdesk.server import create_app  # noqa: E402
from tests.test_server import camera, connect, drain_until, local_client  # noqa: E402,F401

SWIPE_FRAMES = [frame(x, 90) for x, _ in line((10, 90), (250, 90), 9)]  # the person's left


def make_client(camera, tmp_path, source):
    app = create_app((1280, 720), camera=camera, data_dir=tmp_path, dry_run=True, airtouch_source=source)
    return local_client(app)


@pytest.fixture
def air_client(camera, tmp_path):
    cams = []

    def source(index, w, h):
        cams.append(index)
        return FakeCam(SWIPE_FRAMES + [frame(10, 90)] * 400)

    with make_client(camera, tmp_path, source) as c:
        with ExitStack() as sockets:
            c.sockets, c.cams = sockets, cams
            yield c


BIND = {"enabled": True, "camera": 2, "bindings": {"swipe_left": {"type": "media", "key": "next"}, "swipe_up": None}}


def test_airtouch_is_off_until_asked(air_client):
    body = air_client.get("/api/airtouch").json()
    assert body["enabled"] is False and body["running"] is False and body["bindings"] == {}
    assert set(body["gestures"]) == {"swipe_left", "swipe_right", "swipe_up", "swipe_down"}
    assert air_client.cams == []


@pytest.mark.parametrize("bad, message", [
    ({"enabled": "yes"}, "enabled must be true or false"),
    ({"camera": 99}, "camera must be a number"),
    ({"bindings": {"wave": None}}, "only these gestures"),
    ({"bindings": {"swipe_left": {"type": "launch_rockets"}}}, "unknown action type"),
])
def test_bad_airtouch_settings_are_refused(air_client, bad, message):
    r = air_client.put("/api/airtouch", json={**BIND, **bad})
    assert r.status_code == 400 and message in r.json()["detail"]


def test_a_swipe_runs_its_bound_action(air_client):
    page, _ = connect(air_client, "setup")
    body = air_client.put("/api/airtouch", json=BIND).json()
    assert body["enabled"] and body["camera"] == 2 and body["bindings"] == {"swipe_left": {"type": "media", "key": "next"}}
    seen = drain_until(page, "airtouch", limit=200)
    assert seen["gesture"] == "swipe_left" and seen["ok"] is True and seen["result"] == "dry run: media key next"
    assert air_client.cams == [2]
    fired = air_client.get("/api/scene").json()["fired"]
    assert fired[-1]["id"] == "airtouch-swipe_left" and fired[-1]["label"] == "Swipe left" and fired[-1]["source"] == "airtouch"


def test_a_swipe_with_nothing_bound_is_only_reported(air_client):
    page, _ = connect(air_client, "setup")
    air_client.put("/api/airtouch", json={"enabled": True, "camera": 1, "bindings": {}})
    seen = drain_until(page, "airtouch", limit=200)
    assert seen["gesture"] == "swipe_left" and seen["ok"] is None
    assert air_client.get("/api/scene").json()["fired"] == []


def test_turning_airtouch_off_lets_the_webcam_go(air_client):
    air_client.put("/api/airtouch", json=BIND)
    assert wait_for(lambda: air_client.get("/api/airtouch").json()["running"])
    air_client.put("/api/airtouch", json={**BIND, "enabled": False})
    assert air_client.get("/api/airtouch").json()["running"] is False


class StuckCam:
    """A webcam whose read never comes back (the driver stopped answering) until released."""

    def __init__(self):
        self.released = threading.Event()
        self.description = "camera 1 (Test WebCam)"

    def read(self):
        self.released.wait()
        return False, None

    def release(self):
        self.released.set()


def test_a_webcam_that_stops_answering_is_reported_and_let_go():
    cam = StuckCam()
    air = AirTouch(lambda g: None, source_factory=lambda i, w, h: cam)
    air.STALL_AFTER = 0.3
    air.start(1)
    assert wait_for(lambda: air.status()["error"])
    status = air.status()
    assert status["running"] and "Test WebCam" in status["error"] and "isn't sending pictures" in status["error"]
    air.stop()  # the read is stuck, so stopping must release the webcam to end it
    assert cam.released.is_set() and not air.running


def test_webcams_are_listed_by_name_without_opening_them(air_client, monkeypatch):
    import shadowdesk.server as server

    monkeypatch.setattr(server, "camera_names", lambda: ["UVC Camera", "USB2.0 FHD UVC WebCam"])
    assert air_client.get("/api/cameras/names").json() == [
        {"index": 0, "name": "UVC Camera"}, {"index": 1, "name": "USB2.0 FHD UVC WebCam"}]
    assert air_client.cams == []  # nothing was opened to find out


def test_airtouch_will_not_take_the_desk_camera(air_client):
    air_client.post("/api/camera/open", json={"index": 0})
    r = air_client.put("/api/airtouch", json={**BIND, "camera": 0})
    assert r.status_code == 409 and "desk camera" in r.json()["detail"]
    assert air_client.cams == [] and air_client.get("/api/airtouch").json()["enabled"] is False
