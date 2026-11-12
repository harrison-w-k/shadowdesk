import cv2
import numpy as np
import pytest

from shadowdesk.shadow import (
    OneEuroFilter,
    ShadowDetector,
    ShadowSettings,
    colour_change_mask,
    darkening_mask,
    make_reference,
)

H, W = 270, 480
LIT = 200


def desk():
    return np.full((H, W, 3), LIT, np.uint8)


def with_hand(frame, from_edge="bottom", darkness=0.4):
    """Darken an arm plus a narrower finger reaching in from one edge.

    Built for the bottom edge (fingertip at x=230, y=80) and rotated for others.
    """
    f = frame.copy() if from_edge == "bottom" else np.full((H, W, 3), LIT, np.uint8)
    shade = int(LIT * darkness)
    if from_edge == "bottom":
        f[150:, 200:261] = shade   # arm
        f[80:150, 222:239] = shade  # finger
        return f
    if from_edge == "left":
        f[110:171, :200] = shade
        f[132:149, 200:300] = shade  # fingertip at x=299, y=140
        return f
    raise ValueError(from_edge)


FINGER = 20  # finger width in these synthetic frames (detector scale 1)


@pytest.fixture
def detector():
    d = ShadowDetector(ShadowSettings(finger_width=FINGER))
    d.set_reference(make_reference([desk()] * 3))
    return d


def test_fingertip_of_a_hand_from_the_bottom(detector):
    det = detector.detect(with_hand(desk()))
    assert det.edge == "bottom"
    assert det.tip == pytest.approx((230, 80), abs=2)
    assert det.area > 5000


def test_fingertip_of_a_hand_from_the_left(detector):
    det = detector.detect(with_hand(desk(), "left"))
    assert det.edge == "left"
    assert det.tip == pytest.approx((299, 140), abs=2)


def test_no_shadow_means_no_tip(detector):
    det = detector.detect(desk())
    assert det.tip is None and det.area == 0


def test_faint_darkening_is_not_shadow(detector):
    # 75% brightness is above the 0.6 threshold: a dimmer, not a shadow.
    assert detector.detect(with_hand(desk(), darkness=0.75)).tip is None


def test_specks_are_ignored(detector):
    f = desk()
    f[50:53, 50:53] = 20
    assert detector.detect(f).tip is None


def test_unlit_reference_areas_cannot_show_shadow():
    ref = desk()
    ref[:, :240] = 10  # projector leaves the left half black
    d = ShadowDetector()
    d.set_reference(make_reference([ref]))
    f = ref.copy()
    f[100:200, 50:150] = 0
    assert d.detect(f).tip is None


def test_keeps_the_hand_nearest_the_last_tip(detector):
    f = with_hand(desk())
    f[0:60, 410:427] = 60  # a second finger poking in from the top edge
    assert detector.detect(f).tip == pytest.approx((230, 80), abs=2)
    near_corner = detector.detect(f, last_tip=(420, 50))
    assert near_corner.tip[0] > 400


SHADE = (80, 80, 80)


def palm(frame):
    cv2.rectangle(frame, (180, 150), (280, H), SHADE, -1)
    return frame


def l_shape():
    """Palm from the bottom, index pointing up, thumb pointing left."""
    f = palm(desk())
    cv2.rectangle(f, (222, 60), (238, 150), SHADE, -1)   # index, tip (230, 60)
    cv2.rectangle(f, (110, 160), (180, 176), SHADE, -1)  # thumb, tip (110, 168)
    return f


def test_follows_the_finger_reaching_farthest(detector):
    det = detector.detect(l_shape())
    assert det.tip == pytest.approx((230, 60), abs=3)  # the index, not the thumb


def test_head_shadow_is_ignored(detector):
    f = desk()
    cv2.circle(f, (240, 330), 150, SHADE, -1)  # a big round shape from the bottom edge
    det = detector.detect(f)
    assert det.tip is None and det.ignored == 1


def test_hand_is_chosen_over_a_head(detector):
    f = desk()
    cv2.circle(f, (60, 330), 120, SHADE, -1)                 # head, bottom-left
    cv2.rectangle(f, (330, 150), (430, H), SHADE, -1)         # palm
    cv2.rectangle(f, (372, 60), (388, 150), SHADE, -1)        # index, tip (380, 60)
    det = detector.detect(f)
    assert det.tip == pytest.approx((380, 60), abs=3)
    assert det.ignored == 1


def skin_finger(frame):
    f = frame.copy()
    f[80:H, 222:239] = (70, 95, 150)  # BGR skin lit by the projector: dark and reddish
    return f


def test_colour_change_marks_skin_not_shadow():
    ref = desk().astype(np.float32)
    f = with_hand(desk())
    f[0:40, 0:40] = (70, 95, 150)
    changed = colour_change_mask(f, ref, 0.08)
    assert changed[20, 20] and not changed[200, 230]


def test_ignore_hand_drops_the_real_hand(detector):
    f = skin_finger(desk())
    assert detector.detect(f).tip is not None
    detector.settings.ignore_hand = True
    assert detector.detect(f).tip is None


def test_detect_needs_a_reference():
    with pytest.raises(ValueError, match="no reference"):
        ShadowDetector().detect(desk())


def test_mask_size_mismatch_is_an_error():
    with pytest.raises(ValueError, match="differ in size"):
        darkening_mask(np.zeros((10, 10), np.float32), np.zeros((5, 5), np.float32), 0.6, 40)


def test_one_euro_holds_still_input_steady():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    raw, out = [], []
    for i in range(300):
        p = (500 + rng.normal(0, 3), 300 + rng.normal(0, 3))
        raw.append(p[0])
        out.append(f(p, i / 30)[0])
    assert np.std(out[30:]) < np.std(raw[30:]) / 3


def test_one_euro_catches_up_after_a_jump():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    for i in range(30):
        f((100, 100), i / 30)
    for i in range(30, 60):
        x, _ = f((600, 100), i / 30)
    assert x == pytest.approx(600, abs=10)


def test_heal_raises_only_clearly_brighter_spots():
    from shadowdesk.shadow import heal_reference

    ref = np.full((10, 10), 100.0, np.float32)
    now = np.full((10, 10), 102.0, np.float32)  # noise: left alone
    now[0, 0] = 200.0                             # was covered by a hand
    assert heal_reference(ref, now) == 1
    assert ref[0, 0] == pytest.approx(130) and ref[5, 5] == 100
