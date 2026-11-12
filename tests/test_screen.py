import time

import numpy as np

from shadowdesk.screen import ScreenCapture, pick_projector_screen
from tests.conftest import wait_for

SCREENS = [
    {"index": 1, "width": 2560, "height": 1600, "primary": True},
    {"index": 2, "width": 1920, "height": 1080, "primary": False},
    {"index": 3, "width": 1280, "height": 720, "primary": False},
]


def test_picks_the_one_display_at_projector_size():
    assert pick_projector_screen(SCREENS, 1920, 1080) == 2


def test_two_candidates_means_the_user_must_choose():
    both = SCREENS + [{"index": 4, "width": 1920, "height": 1080, "primary": False}]
    assert pick_projector_screen(both, 1920, 1080) is None


def test_the_main_screen_is_never_picked():
    assert pick_projector_screen(SCREENS, 2560, 1600) is None


def test_frames_are_resized_and_kept_for_a_window():
    cap = ScreenCapture(lambda: None, size=(48, 27), keep=1.0)
    for i in range(5):
        cap.add(np.full((1080, 1920, 3), i * 10, np.uint8), t=10 + i * 0.1)
    assert cap.latest().shape == (27, 48, 3)
    recent = cap.frames_since(10.25)
    # The frame on screen at 10.25 (captured at 10.2) plus the later ones.
    assert [int(img[0, 0, 0]) for _, img in recent] == [20, 30, 40]
    cap.add(np.zeros((1080, 1920, 3), np.uint8), t=12)
    assert len(cap.frames_since(0)) == 1  # older than `keep` seconds are dropped


def test_capture_thread_grabs_frames():
    def make():
        return lambda: (time.sleep(0.005), np.full((108, 192, 3), 200, np.uint8))[1]

    cap = ScreenCapture(make, size=(48, 27))
    cap.start()
    try:
        assert wait_for(lambda: cap.latest() is not None)
    finally:
        cap.stop()
    assert not cap.running


def test_capture_failure_is_reported():
    def make():
        def grab():
            raise OSError("display unplugged")
        return grab

    cap = ScreenCapture(make, size=(48, 27), description="display 2")
    cap.start()
    assert wait_for(lambda: cap.error is not None)
    assert "display 2" in cap.error and "unplugged" in cap.error
