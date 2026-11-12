import numpy as np
import pytest

from shadowdesk.calibration import compute_calibration, marker_points
from shadowdesk.camera import CameraManager
from shadowdesk.tracking import REFERENCE_FRAMES, ShadowTracker, TrackingError
from tests.conftest import fake_factory

PROJ = (1920, 1080)


def identity_calibration(camera_size=PROJ):
    """Camera pixels == projector pixels (scaled if the camera is smaller)."""
    sx, sy = camera_size[0] / PROJ[0], camera_size[1] / PROJ[1]
    pts = marker_points(*PROJ)
    return compute_calibration(pts * [sx, sy], pts, camera_size, PROJ)


def lit():
    return np.full((1080, 1920, 3), 200, np.uint8)


def hand():
    f = lit()
    f[600:, 800:1044] = 80   # arm from the bottom edge
    f[320:600, 907:937] = 80  # finger, 30 px wide; tip near (922, 320)
    return f


@pytest.fixture
def tracker():
    events = []
    cal = identity_calibration()
    t = ShadowTracker(CameraManager(fake_factory()), lambda: cal, events.append, clock=iter(range(10_000)).__next__)
    t.events = events
    t.require_open_hand = False  # these tests are about the pointer, not how a hand starts
    t.cal = cal
    return t


def capture(tracker):
    tracker.capture_reference()
    for _ in range(REFERENCE_FRAMES):
        tracker.process(lit(), tracker.cal)
    assert tracker.detector.reference is not None


def test_no_pointer_until_a_reference_exists(tracker):
    assert tracker.process(hand(), tracker.cal) is None
    assert tracker.events == []


def test_shadow_drives_the_pointer_in_projector_pixels(tracker):
    capture(tracker)
    tracker.process(hand(), tracker.cal)
    event = tracker.events[-1]
    assert event.visible and event.source == "shadow"
    assert (event.x, event.y) == pytest.approx((922, 320), abs=8)


def test_pointer_hides_when_the_shadow_leaves(tracker):
    capture(tracker)
    tracker.process(hand(), tracker.cal)
    tracker.process(lit(), tracker.cal)
    assert tracker.events[-1].visible is False
    tracker.process(lit(), tracker.cal)
    assert sum(not e.visible for e in tracker.events) == 1  # hidden once, not every frame


def test_each_view_keeps_its_own_reference(tracker):
    tracker.set_view(("live", "music"))
    capture(tracker)
    music_ref = tracker.detector.reference
    tracker.set_view(("live", "work"))
    assert tracker.detector.reference is None  # a new view: no reference yet
    tracker.set_view(("live", "music"))
    assert tracker.detector.reference is music_ref  # restored instantly


def test_a_new_view_takes_its_reference_by_itself(tracker):
    tracker.set_view(("live", "work"))
    for _ in range(REFERENCE_FRAMES + 2):  # the fake clock passes the settle time at once
        tracker.process(lit(), tracker.cal)
    assert tracker.detector.reference is not None
    tracker.process(hand(), tracker.cal)
    assert tracker.events[-1].visible


def test_editing_elements_retakes_only_that_view(tracker):
    tracker.set_view(("live", "a"))
    capture(tracker)
    tracker.set_view(("live", "b"))
    capture(tracker)
    tracker.forget_references("the desk elements changed", current_only=True)
    assert tracker.detector.reference is None and "elements changed" in tracker.status()["note"]
    tracker.set_view(("live", "a"))
    assert tracker.detector.reference is not None


def test_reference_heals_where_a_hand_was_captured(tracker):
    tracker.capture_reference()
    for _ in range(REFERENCE_FRAMES):
        tracker.process(hand(), tracker.cal)  # oops: a hand was over the desk
    tracker.process(hand(), tracker.cal)
    assert not tracker.events  # the hand is part of the reference, so it's invisible
    for _ in range(15):
        tracker.process(lit(), tracker.cal)  # hand gone: those spots look brighter
    tracker.process(hand(), tracker.cal)
    assert tracker.events[-1].visible  # healed: the hand shows up again
    assert (tracker.events[-1].x, tracker.events[-1].y) == pytest.approx((922, 320), abs=8)


def test_settings_are_validated(tracker):
    tracker.update_settings({"threshold": 0.5, "beta": 0.02})
    assert tracker.detector.settings.threshold == 0.5 and tracker.filter.beta == 0.02
    with pytest.raises(ValueError, match="between"):
        tracker.update_settings({"threshold": 3})
    with pytest.raises(ValueError, match="unknown"):
        tracker.update_settings({"zoom": 1})


def test_start_needs_calibration_and_camera():
    camera = CameraManager(fake_factory())
    t = ShadowTracker(camera, lambda: None, lambda e: None)
    with pytest.raises(TrackingError, match="no calibration"):
        t.start()
    cal = identity_calibration((640, 480))
    t = ShadowTracker(camera, lambda: cal, lambda e: None)
    with pytest.raises(TrackingError, match="no camera is open"):
        t.start()
    camera.open(0, 320, 240)
    try:
        with pytest.raises(TrackingError, match="calibrated at 640x480"):
            from tests.conftest import wait_for
            wait_for(lambda: camera.status()["width"])
            t.start()
    finally:
        camera.close()



def two_hands():
    f = lit()
    for x0 in (300, 1300):
        f[600:, x0:x0 + 244] = 80
        f[320:600, x0 + 107:x0 + 137] = 80   # finger, tip near (x0 + 122, 320)
    return f


def test_only_one_hand_is_followed(tracker):
    capture(tracker)
    tracker.process(two_hands(), tracker.cal)
    assert {e.source for e in tracker.events if e.visible} == {"shadow"}  # no second pointer
    assert len(tracker._last["hands"]) == 1  # what status() reports while running


def hands_of_widths(left, right):
    f = lit()
    for x0, width in ((300, left), (1300, right)):
        if width:
            f[600:, x0:x0 + width] = 80
            f[320:600, x0 + width // 2 - 15:x0 + width // 2 + 15] = 80   # finger, tip near (x0 + width / 2, 320)
    return f


def test_the_followed_hand_is_kept_when_the_other_hand_is_bigger(tracker):
    capture(tracker)
    tracker.process(hands_of_widths(244, 0), tracker.cal)           # the left hand arrives first
    tracker.process(hands_of_widths(244, 320), tracker.cal)         # a bigger right hand joins
    visible = [e for e in tracker.events if e.visible]
    assert {e.source for e in visible} == {"shadow"}
    assert visible[-1].x == pytest.approx(422, abs=15)              # still the left hand, not the right (1460)


def test_the_followed_hand_keeps_its_pointer(tracker):
    capture(tracker)
    tracker.process(two_hands(), tracker.cal)
    first = {e.source: e.x for e in tracker.events if e.visible}
    tracker.events.clear()
    tracker.process(two_hands(), tracker.cal)
    again = {e.source: e.x for e in tracker.events if e.visible}
    assert first == pytest.approx(again, abs=2)


def test_ring_pinch_presses_the_left_button(tracker):
    import cv2

    def pinch_frame():
        f = lit()
        f[600:, 800:1044] = 80
        cv2.circle(f, (900, 440), 150, (80, 80, 80), 40)  # thumb-index ring
        return f

    capture(tracker)
    for _ in range(3):
        tracker.process(hand(), tracker.cal)
    assert tracker.events[-1].pressed is False
    for _ in range(3):
        tracker.process(pinch_frame(), tracker.cal)
    assert tracker.events[-1].pressed is True
    for _ in range(3):
        tracker.process(hand(), tracker.cal)
    assert tracker.events[-1].pressed is False



# ---- starting on an open hand, and learning the desk ----

def open_hand():
    """Palm from the bottom with four fingers spread up and a thumb out."""
    import cv2

    f = lit()
    cv2.rectangle(f, (760, 640), (1080, 1080), (80, 80, 80), -1)
    for x in (790, 870, 950, 1030):
        cv2.rectangle(f, (x - 15, 360), (x + 15, 640), (80, 80, 80), -1)
    cv2.rectangle(f, (560, 700), (760, 730), (80, 80, 80), -1)
    return f


@pytest.fixture
def strict(tracker):
    tracker.require_open_hand = True
    capture(tracker)
    return tracker


def test_a_pointing_shape_alone_never_starts_a_pointer(strict):
    for _ in range(5):
        strict.process(hand(), strict.cal)
    assert strict.events == []
    assert strict._last["waiting_for_open_hand"] == 1


def test_an_open_hand_starts_it_then_any_gesture_follows(strict):
    strict.process(open_hand(), strict.cal)
    assert strict.events and strict.events[-1].visible
    strict.events.clear()
    for _ in range(3):
        strict.process(hand(), strict.cal)  # now just pointing: still followed
    assert strict.events and strict.events[-1].visible


def test_a_brief_dropout_keeps_the_lock(strict):
    strict.process(open_hand(), strict.cal)
    for _ in range(3):
        strict.process(lit(), strict.cal)   # hand lost for a moment
    strict.events.clear()
    strict.process(hand(), strict.cal)
    assert strict.events and strict.events[-1].visible


def test_a_long_absence_needs_an_open_hand_again(strict):
    from shadowdesk.tracking import LOCK_GRACE

    strict.process(open_hand(), strict.cal)
    for _ in range(LOCK_GRACE + 2):
        strict.process(lit(), strict.cal)
    strict.events.clear()
    strict.process(hand(), strict.cal)
    assert not any(e.visible for e in strict.events)


def test_a_window_put_on_the_desk_is_learned(tracker):
    from shadowdesk.tracking import ABSORB_FRAMES

    capture(tracker)
    desk_with_window = lit()
    desk_with_window[100:500, 1200:1800] = 60      # a dark window appears and stays put
    for _ in range(ABSORB_FRAMES + 2):
        tracker.process(desk_with_window, tracker.cal)
    det = tracker.process(desk_with_window, tracker.cal)
    assert not (det.mask[25:125, 300:450] > 0).any()   # no longer reads as shadow


def test_a_followed_hand_held_still_is_never_learned(tracker):
    from shadowdesk.tracking import ABSORB_FRAMES

    capture(tracker)
    for _ in range(ABSORB_FRAMES + 5):
        tracker.process(hand(), tracker.cal)
    assert tracker.events[-1].visible
    assert (tracker.process(hand(), tracker.cal).tip is not None)


def c_hand_frame():
    """An arm from the bottom ending in a thick ring that is open to the right."""
    import cv2

    f = lit()
    f[560:, 800:1100] = 80
    cv2.ellipse(f, (950, 400), (200, 200), 0, 40, 320, (80, 80, 80), 100)
    return f


def test_a_c_hand_starts_a_pointer_at_a_tip_of_the_c_not_its_middle(tracker):
    import math

    tracker.require_open_hand = True  # a new hand must show an open hand or a C to be followed
    capture(tracker)
    tracker.process(c_hand_frame(), tracker.cal)
    event = tracker.events[-1]
    assert event.visible and event.gesture == "c"
    assert math.dist((event.x, event.y), (950, 400)) > 120  # far from the middle of the C
    assert event.x > 1000                                   # on the side the gap faces
