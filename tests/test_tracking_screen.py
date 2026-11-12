"""The tracker with applications on the projector (screen mode)."""

import time

import numpy as np
import pytest

from shadowdesk.camera import CameraManager
from shadowdesk.screen import ScreenCapture
from shadowdesk.shadow import LIGHT_LEVELS
from shadowdesk.tracking import ShadowTracker, TrackingError
from tests.conftest import wait_for
from tests.light_sim import app_screen, camera_sees, hand_shadow, solid, true_model
from tests.test_tracking import identity_calibration

CAM = (480, 270)  # camera image == detection image, to keep the sums simple


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeScreen(ScreenCapture):
    """A screen capture fed by the test instead of a thread."""

    def __init__(self, clock) -> None:
        super().__init__(lambda: None, size=CAM, clock=clock, description="display 2")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def bgr(gray: np.ndarray) -> np.ndarray:
    g = np.clip(gray, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=2)


@pytest.fixture
def setup():
    clock = Clock()
    events = []
    cal = identity_calibration(CAM)
    tracker = ShadowTracker(CameraManager(), lambda: cal, events.append, clock=clock)
    tracker.update_settings({"finger_width": 80})  # 20 px at detection scale
    tracker.require_open_hand = False  # these tests are about the prediction, not how a hand starts
    screen = FakeScreen(clock)
    tracker.set_mode("screen", screen)
    return tracker, screen, clock, events, cal


def test_screen_mode_needs_the_light_measured(setup):
    tracker, screen, clock, events, cal = setup
    screen.add(app_screen())
    assert tracker.process(bgr(camera_sees(app_screen(), hand_shadow())), cal) is None
    assert tracker.status()["has_reference"] is False


def test_dark_windows_are_not_a_hand(setup):
    tracker, screen, clock, events, cal = setup
    tracker.set_light(true_model())
    screen.add(app_screen())
    det = tracker.process(bgr(camera_sees(app_screen())), cal)
    assert det.tip is None and events == []


def test_the_hand_drives_the_pointer_over_apps(setup):
    tracker, screen, clock, events, cal = setup
    tracker.set_light(true_model())
    screen.add(app_screen())
    tracker.process(bgr(camera_sees(app_screen(), hand_shadow())), cal)
    assert events[-1].visible
    assert (events[-1].x, events[-1].y) == pytest.approx((520, 480), abs=12)  # (130, 120) x 4


def test_content_change_during_camera_lag_is_not_shadow(setup):
    """The screen turned dark a moment ago, but the camera still shows it light,
    or the other way round. Neither is a shadow."""
    tracker, screen, clock, events, cal = setup
    tracker.set_light(true_model())
    light, dark = solid((235, 235, 235)), app_screen()
    screen.add(light, t=clock.t - 0.2)
    screen.add(dark, t=clock.t - 0.05)
    assert tracker.process(bgr(camera_sees(light)), cal).tip is None
    assert tracker.process(bgr(camera_sees(dark)), cal).tip is None


def test_pattern_changes_dont_nag_in_screen_mode(setup):
    tracker, *_ = setup
    tracker.detector.set_reference(camera_sees(solid((235, 235, 235))))
    tracker.set_view(("grid", "default"))
    assert tracker.status()["note"] is None


# ---- measuring the light ----

class LightRig:
    """A projector showing whatever measure_light asks for, seen by a fake camera."""

    def __init__(self, page_on_top=True) -> None:
        self.shown = "white"
        self.page_on_top = page_on_top
        self.screen = FakeScreen(time.monotonic)
        self.saved = []
        self.restored = False

    def show(self, name: str) -> None:
        self.shown = name
        self.screen.add(solid(LIGHT_LEVELS[name]) if self.page_on_top else app_screen())

    def restore(self) -> None:
        self.restored = True

    def factory(self, index, width, height):
        rig = self

        class Source:
            description = "fake camera"

            def read(self):
                time.sleep(0.003)
                return True, bgr(camera_sees(solid(LIGHT_LEVELS[rig.shown])))

            def set_control(self, name, value):
                return False

            def get_control(self, name):
                return None

            def open_driver_dialog(self):
                return False

            def release(self):
                pass

        return Source()


def measuring_tracker(rig):
    camera = CameraManager(rig.factory)
    camera.open(0)
    wait_for(lambda: camera.status()["width"])
    cal = identity_calibration(CAM)
    tracker = ShadowTracker(camera, lambda: cal, lambda e: None, save_light=rig.saved.append)
    tracker.light_settle = 0.02
    tracker.screen_timeout = 0.5
    tracker.set_mode("screen", rig.screen)
    return tracker, camera


def test_measure_light_end_to_end():
    rig = LightRig()
    tracker, camera = measuring_tracker(rig)
    try:
        tracker.measure_light(rig.show, rig.restore)
        assert wait_for(lambda: not tracker.status()["light"]["busy"], timeout=10)
        light = tracker.status()["light"]
        assert light["error"] is None and light["measured"] is True
        assert rig.saved and rig.restored
        error = np.abs(tracker.light.predict(app_screen()) - camera_sees(app_screen()))
        assert error.max() < 8
    finally:
        camera.close()


def test_measure_light_refuses_when_the_page_isnt_on_top():
    rig = LightRig(page_on_top=False)
    tracker, camera = measuring_tracker(rig)
    try:
        tracker.measure_light(rig.show, rig.restore)
        assert wait_for(lambda: not tracker.status()["light"]["busy"], timeout=5)
        assert "isn't showing the ShadowDesk page" in tracker.status()["light"]["error"]
        assert tracker.light is None and rig.restored
    finally:
        camera.close()


def test_measure_light_needs_screen_mode():
    cal = identity_calibration(CAM)
    tracker = ShadowTracker(CameraManager(), lambda: cal, lambda e: None)
    with pytest.raises(TrackingError, match="Windows apps mode"):
        tracker.measure_light(lambda n: None, lambda: None)
