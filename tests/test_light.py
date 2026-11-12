import numpy as np
import pytest

from shadowdesk.shadow import LightModel, ShadowDetector, ShadowSettings, fit_light_model
from tests.light_sim import (
    BLACK,
    app_screen,
    camera_sees,
    hand_shadow,
    level_captures,
    solid,
)


def detector(model):
    d = ShadowDetector(ShadowSettings(finger_width=20))
    d.black = model.black
    return d


def test_fitted_model_predicts_app_content():
    model, warnings = fit_light_model(level_captures())
    assert warnings == []
    screen = app_screen()
    error = np.abs(model.predict(screen) - camera_sees(screen))
    assert error.max() < 6  # gray levels, out of ~220 for white


def test_response_curve_is_measured_not_assumed_linear():
    model, _ = fit_light_model(level_captures())
    assert model.response[128] == pytest.approx((128 / 255) ** 2.2, abs=0.02)
    assert (np.diff(model.response) >= 0).all()


def test_a_fixed_reference_photo_mistakes_app_content_for_a_hand():
    """The problem: compared with a photo of the plain white desk, the dark
    window and its thin strip look like a shadow with a finger."""
    d = ShadowDetector(ShadowSettings(finger_width=20))
    d.set_reference(camera_sees(solid((235, 235, 235))))
    assert d.detect(camera_sees(app_screen())).tip is not None


def test_predicting_the_desk_ignores_app_content():
    model, _ = fit_light_model(level_captures())
    screen = app_screen()
    det = detector(model).detect(camera_sees(screen), expected=model.predict(screen))
    assert det.tip is None


def test_predicting_the_desk_still_finds_the_hand():
    model, _ = fit_light_model(level_captures())
    screen = app_screen()
    det = detector(model).detect(camera_sees(screen, hand_shadow()), expected=model.predict(screen))
    assert det.tip == pytest.approx((130, 120), abs=3)


def test_model_round_trips_through_bytes():
    model, _ = fit_light_model(level_captures())
    again = LightModel.from_bytes(model.to_bytes())
    assert np.allclose(again.predict(app_screen()), model.predict(app_screen()))


def test_clipped_white_is_warned_about():
    caps = level_captures()
    caps["white"] = np.full_like(caps["white"], 255)
    _, warnings = fit_light_model(caps)
    assert any("clipped" in w for w in warnings)


def test_no_projector_light_fails_loudly():
    caps = {name: np.full((270, 480), 30, np.float32) for name in level_captures()}
    with pytest.raises(ValueError, match="barely lights the desk"):
        fit_light_model(caps)


def test_missing_level_fails_loudly():
    caps = level_captures()
    del caps["red"]
    with pytest.raises(ValueError, match="missing light captures: red"):
        fit_light_model(caps)



def mispredicted(screen, region, factor):
    """What the camera sees when the prediction for `region` is off by `factor`."""
    seen = camera_sees(screen)
    seen[region] = BLACK[region] + (seen[region] - BLACK[region]) * factor
    return seen


def test_half_dark_tabs_are_not_a_hand():
    """A tab strip whose colours the model got wrong: dimmer than predicted, but
    nowhere near as dark as a real shadow, and tab-shaped like fingers."""
    import cv2

    model, _ = fit_light_model(level_captures())
    screen = app_screen()
    tabs = np.zeros(screen.shape[:2], np.uint8)
    cv2.rectangle(tabs, (20, 0), (300, 22), 255, -1)                 # tab strip along the top edge
    for x in (40, 120, 200):
        cv2.rectangle(tabs, (x, 22), (x + 16, 90), 255, -1)          # finger-like tabs
    seen = mispredicted(screen, tabs > 0, 0.5)
    det = detector(model).detect(seen, expected=model.predict(screen))
    assert det.tip is None and det.ignored >= 1


def test_the_real_hand_still_counts_next_to_mispredicted_tabs():
    import cv2

    model, _ = fit_light_model(level_captures())
    screen = app_screen()
    tabs = np.zeros(screen.shape[:2], np.uint8)
    cv2.rectangle(tabs, (300, 0), (470, 22), 255, -1)
    seen = mispredicted(screen, tabs > 0, 0.5)
    seen = np.where(hand_shadow(), BLACK, seen).astype(np.float32)
    det = detector(model).detect(seen, expected=model.predict(screen))
    assert det.tip == pytest.approx((130, 120), abs=3)
