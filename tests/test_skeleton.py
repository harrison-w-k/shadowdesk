import math
import cv2
import numpy as np
import pytest

from shadowdesk.shadow import (
    FingerSkeleton,
    HandSkeleton,
    ShadowDetector,
    ShadowSettings,
    build_skeleton,
    make_reference,
)

H, W = 270, 480
LIT = 200
SHADE = (80, 80, 80)
FINGER = 20


def desk():
    return np.full((H, W, 3), LIT, np.uint8)


def palm(frame):
    cv2.rectangle(frame, (180, 150), (280, H), SHADE, -1)
    return frame


def test_finger_skeleton_joints_and_dict():
    f = FingerSkeleton(tip=(100, 50), dip=(100, 70), pip=(100, 90), mcp=(100, 120), length=70.0, label="index")
    assert f.joints == [(100, 120), (100, 90), (100, 70), (100, 50)]
    d = f.to_dict()
    assert d["tip"] == (100, 50)
    assert d["label"] == "index"
    assert d["length"] == 70.0


def test_hand_skeleton_bones_and_dict():
    f1 = FingerSkeleton(tip=(200, 50), dip=(200, 70), pip=(200, 90), mcp=(200, 120), length=70.0, label="index")
    f2 = FingerSkeleton(tip=(120, 140), dip=(140, 140), pip=(160, 140), mcp=(180, 140), length=60.0, label="thumb")
    skel = HandSkeleton(
        wrist=(230, 270),
        palm=(230, 180),
        palm_radius=40.0,
        fingers=[f1, f2],
        gesture="peace",
        pinch=False,
    )
    bones = skel.bones
    assert len(bones) == 1 + 2 * 4  # wrist-palm + 4 segments per finger = 9 bones
    assert bones[0] == ((230, 270), (230, 180))
    d = skel.to_dict()
    assert d["wrist"] == (230, 270)
    assert d["gesture"] == "peace"
    assert not d["pinch"]
    assert len(d["fingers"]) == 2


def test_single_finger_skeleton():
    f = desk()
    f[80:H, 222:239] = SHADE  # single finger from bottom
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    det = d.detect(f)

    assert det.skeleton is not None
    skel = det.skeleton
    assert len(skel.fingers) == 1
    assert skel.gesture == "point"
    assert skel.fingers[0].label == "index"
    assert skel.fingers[0].tip == pytest.approx((230, 80), abs=3)
    assert skel.wrist[1] == pytest.approx(H - 1, abs=3)


def detect(frame):
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    return d.detect(frame)


def l_shape(mirror=False):
    """Palm from the bottom, index up, thumb out to one side."""
    f = palm(desk())
    cv2.rectangle(f, (222, 60), (238, 150), SHADE, -1)        # index, tip (230, 60)
    if mirror:
        cv2.rectangle(f, (280, 160), (350, 176), SHADE, -1)   # thumb to the right
    else:
        cv2.rectangle(f, (110, 160), (180, 176), SHADE, -1)   # thumb to the left
    return f


def test_thumb_and_index_are_named_and_side_found():
    skel = detect(l_shape()).skeleton
    assert {f.label for f in skel.fingers} == {"thumb", "index"}
    thumb = next(f for f in skel.fingers if f.label == "thumb")
    assert thumb.tip == pytest.approx((110, 168), abs=3)
    # Seen from above with the palm down, the thumb on the left means a right hand.
    assert skel.side == "right"
    assert not skel.pinch and skel.gesture == "two"
    assert 180 <= skel.palm[0] <= 280 and 150 <= skel.palm[1] <= 270


def test_mirrored_hand_is_a_left_hand():
    assert detect(l_shape(mirror=True)).skeleton.side == "left"


def test_joints_sit_along_the_finger():
    index = next(f for f in detect(l_shape()).skeleton.fingers if f.label == "index")
    xs = [j[0] for j in index.joints]
    ys = [j[1] for j in index.joints]
    assert max(xs) - min(xs) < 3            # a straight vertical finger
    assert ys == sorted(ys, reverse=True)   # base, middle joints, tip in order


def test_two_fingers_side_by_side_are_not_a_pinch():
    """Index and middle together: tips close, but no ring. Not a click."""
    f = palm(desk())
    cv2.rectangle(f, (190, 60), (206, 150), SHADE, -1)
    cv2.rectangle(f, (226, 60), (242, 150), SHADE, -1)
    skel = detect(f).skeleton
    assert skel.pinch is False and len(skel.fingers) == 2


def test_ring_of_thumb_and_finger_is_a_pinch():
    f = palm(desk())
    cv2.circle(f, (215, 112), 38, SHADE, 16)   # thumb and index touching, light shining through
    det = detect(f)
    skel = det.skeleton
    assert skel.pinch is True and skel.gesture == "pinch"
    assert skel.pinch_point == pytest.approx((215, 112), abs=3)


def test_gap_between_head_and_arm_is_not_a_pinch():
    f = desk()
    cv2.circle(f, (240, 300), 110, SHADE, -1)
    cv2.rectangle(f, (60, 120), (420, 150), SHADE, -1)
    cv2.rectangle(f, (60, 120), (90, H), SHADE, -1)
    cv2.rectangle(f, (390, 120), (420, H), SHADE, -1)
    det = detect(f)
    assert det.skeleton is None or det.skeleton.pinch is False


def test_open_hand_names_fingers_in_order():
    f = desk()
    cv2.rectangle(f, (200, 160), (280, H), SHADE, -1)
    for x, y in [(140, 185), (190, 80), (232, 66), (268, 80), (300, 105)]:  # thumb .. pinky
        cv2.line(f, (x, y), (240, 190), SHADE, 16)
    skel = detect(f).skeleton
    assert len(skel.fingers) >= 4 and skel.gesture in ("four", "open")
    named = {f.label: f.tip for f in skel.fingers}
    assert named["thumb"][0] < 160
    assert named["index"][0] < named["middle"][0]


def two_hand_frame():
    f = desk()
    for x0 in (60, 320):
        cv2.rectangle(f, (x0, 150), (x0 + 100, H), SHADE, -1)
        cv2.rectangle(f, (x0 + 42, 60), (x0 + 58, 150), SHADE, -1)
    return f


def test_only_one_hand_is_found_by_default():
    assert len(detect(two_hand_frame()).hands) == 1


def test_two_hands_are_both_found_when_asked_for():
    d = ShadowDetector(ShadowSettings(finger_width=FINGER, max_hands=2))
    d.set_reference(make_reference([desk()] * 3))
    det = d.detect(two_hand_frame())
    assert len(det.hands) == 2
    assert sorted(round(h.tip[0]) for h in det.hands) == pytest.approx([110, 370], abs=3)


def long_middle_hand():
    """Thumb out to the left, a short index (tip 194, 90) and a longer middle finger (tip 228, 50)."""
    f = palm(desk())
    cv2.rectangle(f, (110, 160), (180, 176), SHADE, -1)   # thumb
    cv2.rectangle(f, (186, 90), (202, 150), SHADE, -1)    # index
    cv2.rectangle(f, (220, 50), (236, 150), SHADE, -1)    # middle: reaches farther into the desk
    return f


def test_the_index_finger_is_followed_even_when_another_finger_reaches_farther():
    det = detect(long_middle_hand())
    labels = {f.label: f for f in det.skeleton.fingers}
    assert set(labels) == {"thumb", "index", "middle"}
    assert det.tip == pytest.approx(labels["index"].tip)
    assert det.tip == pytest.approx((194, 90), abs=4)


def test_without_an_index_the_farthest_finger_is_followed():
    # a lone finger poking in is labelled the index, and is the one followed
    f = desk()
    cv2.rectangle(f, (222, 60), (238, H), SHADE, -1)
    det = detect(f)
    assert det.tip == pytest.approx((230, 60), abs=4)


# ---- the C hand: thumb and fingers curved round an open space, held sideways ----

def c_hand(opening_deg=0, arm=True):
    """An arm from the bottom edge ending in a thick ring with a gap in it. opening_deg is where the
    gap faces, in image degrees (0 = right, 90 = down, 180 = left, 270 = up)."""
    f = desk()
    if arm:
        cv2.rectangle(f, (215, 150), (285, H), SHADE, -1)
    gap = 40  # half the gap's width, in degrees
    cv2.ellipse(f, (250, 110), (43, 43), 0, opening_deg + gap, opening_deg + 360 - gap, SHADE, 26)
    return f


def test_a_sideways_c_is_recognised():
    for facing in (0, 180):  # opening to the right, or to the left
        hand = detect(c_hand(facing)).hands[0]
        assert hand.skeleton.gesture == "c"
        assert math.dist(hand.tip, (250, 110)) > 30  # an end of the gap, never the middle of the C
        assert (hand.tip[0] - 250) * (1 if facing == 0 else -1) > 15  # on the side the gap faces


@pytest.mark.parametrize("name, frame", [
    ("a C facing forward (a claw, not sideways)", lambda: c_hand(270)),
    ("a ring with no gap", lambda: _closed_ring()),
    ("thumb and index in an L", lambda: l_shape()),
    ("a lone finger", lambda: _lone_finger()),
    ("four spread fingers", lambda: _spread_fingers()),
])
def test_other_shapes_are_not_a_c(name, frame):
    det = detect(frame())
    gestures = [h.skeleton.gesture for h in det.hands]
    assert "c" not in gestures, name


def _closed_ring():
    f = desk()
    cv2.rectangle(f, (215, 150), (285, H), SHADE, -1)
    cv2.circle(f, (250, 110), 43, SHADE, 26)
    return f


def _lone_finger():
    f = desk()
    cv2.rectangle(f, (222, 60), (238, H), SHADE, -1)
    return f


def _spread_fingers():
    f = palm(desk())
    for x0 in (184, 208, 232, 256):
        cv2.rectangle(f, (x0, 60), (x0 + 18, 150), SHADE, -1)
    return f


def detect_any_size(frame):
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([np.full_like(frame, LIT)] * 3))
    return d.detect(frame)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_sideways_means_sideways_to_the_arm_whichever_edge_it_enters_from(turns):
    # turning the picture turns where the arm comes in from, and the gap with it
    c = detect_any_size(np.ascontiguousarray(np.rot90(c_hand(0), turns))).hands[0]
    assert c.skeleton.gesture == "c"
    claw = detect_any_size(np.ascontiguousarray(np.rot90(c_hand(270), turns))).hands
    assert all(h.skeleton.gesture != "c" for h in claw)


def lopsided_c(fat_end_down):
    """A sideways C whose fingers prong (fat) is one end and thumb prong (thin) the other."""
    f = c_hand(0)
    start, stop = (40, 110) if fat_end_down else (250, 320)   # which end of the ring gets the extra thickness
    cv2.ellipse(f, (250, 110), (57, 57), 0, start, stop, SHADE, 26)   # more shadow outside only: the hollow stays
    return f


@pytest.mark.parametrize("fat_end_down", [True, False])
def test_the_c_follows_the_end_of_the_fat_fingers_prong_not_the_thumb(fat_end_down):
    hand = detect(lopsided_c(fat_end_down)).hands[0]
    assert hand.skeleton.gesture == "c"
    assert abs(hand.tip[1] - 110) > 10  # at a prong's end (the gap is only 26 px wide), off the middle row
    assert (hand.tip[1] > 110) == fat_end_down


def test_a_c_with_two_alike_ends_stays_on_the_end_being_followed():
    f = c_hand(0)
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    below = d.detect(f, last_tip=(285, 140)).hands[0].tip
    above = d.detect(f, last_tip=(285, 80)).hands[0].tip
    assert below[1] > 110 > above[1]


# ---- the cursor always follows the index finger ----

def three_fingers_no_thumb():
    """A short index (tip 194, 90), a longer middle finger (tip 228, 50) and a ring finger; no thumb in view."""
    f = palm(desk())
    cv2.rectangle(f, (186, 90), (202, 150), SHADE, -1)
    cv2.rectangle(f, (220, 50), (236, 150), SHADE, -1)
    cv2.rectangle(f, (254, 70), (270, 150), SHADE, -1)
    return f


def test_with_no_thumb_in_view_the_finger_already_followed_is_kept():
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    f = three_fingers_no_thumb()
    assert d.detect(f).tip == pytest.approx((228, 50), abs=4)                  # nothing followed yet: a guess, the longest
    assert d.detect(f, last_tip=(194, 93)).tip == pytest.approx((194, 90), abs=4)  # it was on the index: stay there


def test_a_visible_thumb_makes_the_index_certain_whatever_was_followed():
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    assert d.detect(long_middle_hand(), last_tip=(228, 52)).tip == pytest.approx((194, 90), abs=4)
