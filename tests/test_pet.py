"""Son floating on the PC desktop: drifting, gliding, staying on screen, napping."""

import math
import random

from shadowdesk.pet import EDGE, MAX_THROW, SLEEP_AFTER, Body, Brain

AREA = (0, 0, 1920, 1040)  # a 1080p screen above a 40 px taskbar
DT = 1 / 60


def fly(body, secs, target=None, area=AREA):
    path = []
    for _ in range(int(secs / DT)):
        body.step(DT, area, target)
        path.append((body.x, body.y))
    return path


def test_there_is_no_gravity_left_alone_he_hovers_in_place():
    body = Body(x=800, y=300)
    fly(body, 5.0)
    assert (body.x, body.y) == (800, 300)


def test_he_drifts_to_a_spot_and_settles_on_it_without_overshooting_far():
    body = Body(x=400, y=400)
    path = fly(body, 15.0, target=(900, 600))
    assert math.hypot(body.x - 900, body.y - 600) < 3
    assert max(x for x, _ in path) < 910  # eases in instead of sailing past


def test_his_speed_changes_gently_every_frame():
    body = Body(x=400, y=400)
    speeds = []
    for target in [(900, 400)] * 120 + [(400, 900)] * 120 + [None] * 120:  # go, turn, stop
        body.step(DT, AREA, target)
        speeds.append((body.vx, body.vy))
    jolts = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(speeds, speeds[1:])]
    assert max(jolts) < 6.0  # px/s per frame (under 0.1 px/frame²): his speed never jumps


def test_thrown_he_sails_on_and_slows_by_himself():
    body = Body(x=300, y=500)
    body.throw(600, 0)
    fly(body, 4.0)
    assert body.x > 450 and abs(body.vx) < 5


def test_a_wild_throw_is_capped_and_he_stays_on_screen():
    body = Body(x=1800, y=100)
    body.throw(90000, -90000)
    assert math.hypot(body.vx, body.vy) <= MAX_THROW + 1e-6
    for x, y in fly(body, 6.0):
        assert 0 <= x <= 1920 and 0 <= y <= 1040


def test_left_alone_he_wanders_and_eventually_naps():
    brain, body = Brain(rng=random.Random(1)), Body(x=900, y=500)
    brain.poke(0.0)
    moods, spots, t = set(), [], 0.0
    while t < SLEEP_AFTER + 30:
        target = brain.think(t, body, AREA)
        if target and target not in spots:
            spots.append(target)
        body.step(0.05, AREA, target)
        moods.add(brain.mood)
        t += 0.05
    assert {"drift", "idle"} <= moods and len(spots) >= 3
    assert all(EDGE <= x <= 1920 - EDGE and EDGE <= y <= 1040 - EDGE for x, y in spots)
    assert brain.mood == "sleep" and brain.think(t, body, AREA) is None
    brain.poke(t)
    assert brain.mood == "idle"
