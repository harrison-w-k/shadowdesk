"""How exactly the cursor sits on the fingertip, on simulated shadows with a known tip (tests/accuracy_sim.py).

Before the fingertip was re-measured at full size, the cursor was about 5 px off (RMS) and
trailed a moving finger by about 10 px; these hold it to a fraction of a pixel.
"""

import numpy as np
import pytest

from shadowdesk.shadow import refine_tip
from tests.accuracy_sim import measure_moving, measure_still


@pytest.mark.parametrize("kw", [{}, {"angle_deg": 20.0}, {"width": 22.0}, {"noise": 6.0}])
def test_the_cursor_sits_on_the_fingertip_to_within_half_a_pixel(kw):
    result = measure_still(n=8, **kw)["cursor"]
    assert result["found"] == 8
    assert result["rms"] < 0.5, result          # was 5.3 to 7.1 px
    assert result["jitter_rms"] < 0.2, result   # was 1.1 to 1.7 px


def test_re_measuring_beats_the_coarse_detection_by_ten_times():
    both = measure_still(n=8)
    assert both["cursor"]["rms"] * 10 < both["detected"]["rms"], both


def test_the_cursor_keeps_up_with_a_moving_finger():
    result = measure_moving(speed=600.0)
    assert result["moving_lag_rms"] < 2.5, result   # was 10 px at this speed
    assert result["resting_error_rms"] < 0.5, result


# ---- the sub-pixel fit on its own ----

def capsule_ratio(tip, size=200, width=30.0, drop=0.6):
    """How much light reaches each pixel with a finger shadow (tip at `tip`, pointing up) on it."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = width / 2
    cy = tip[1] + r
    inside = np.where(yy > cy, np.abs(xx - tip[0]) - r, np.hypot(xx - tip[0], yy - cy) - r)
    return (1.0 - drop * np.clip(0.5 - inside, 0.0, 1.0)).astype(np.float32)


@pytest.mark.parametrize("tip", [(100.0, 80.0), (100.37, 80.61), (93.8, 71.25)])
def test_refine_tip_finds_the_edge_to_a_fifth_of_a_pixel(tip):
    got = refine_tip(capsule_ratio(tip), (tip[0] + 2.5, tip[1] + 4.0), (0.05, -1.0), 40.0)
    assert got == pytest.approx(tip, abs=0.2)  # the drawn shape itself is only good to about this


def test_refine_tip_gives_up_when_there_is_no_finger():
    lit = np.ones((200, 200), np.float32)
    assert refine_tip(lit, (100.0, 80.0), (0.0, -1.0), 40.0) is None            # no shadow at all
    assert refine_tip(lit * 0.4, (100.0, 80.0), (0.0, -1.0), 40.0) is None     # all shadow: no edge ahead
    assert refine_tip(lit, (100.0, 80.0), (0.0, 0.0), 40.0) is None             # no direction
