import pytest

from shadowdesk.pointer import PinchClick, ZoneTrigger, parse_sim_pointer
from shadowdesk.zones import Zone


def test_valid_position_passes_through():
    event = parse_sim_pointer({"type": "sim_pointer", "x": 100, "y": 200.5}, 1920, 1080)
    assert (event.x, event.y, event.visible, event.source) == (100.0, 200.5, True, "sim")


def test_position_is_clamped_to_projector():
    event = parse_sim_pointer({"type": "sim_pointer", "x": -5, "y": 5000}, 1920, 1080)
    assert (event.x, event.y) == (0.0, 1080.0)


def test_hidden_pointer_has_no_position():
    event = parse_sim_pointer({"type": "sim_pointer", "visible": False}, 1920, 1080)
    assert event.visible is False
    assert event.x is None and event.y is None


@pytest.mark.parametrize(
    "msg",
    [
        {"type": "other", "x": 1, "y": 1},
        {"type": "sim_pointer", "x": "1", "y": 1},
        {"type": "sim_pointer", "x": 1},
        {"type": "sim_pointer", "x": True, "y": 1},
        {"type": "sim_pointer", "x": float("nan"), "y": 1},
        {"type": "sim_pointer", "x": 1, "y": 1, "visible": "yes"},
    ],
)
def test_malformed_messages_are_rejected(msg):
    with pytest.raises(ValueError):
        parse_sim_pointer(msg, 1920, 1080)


def zone(zid="play", x=100, y=100, w=200, h=150, repeat=None):
    return Zone(id=zid, label=zid, x=x, y=y, w=w, h=h, action={"type": "media", "key": "play_pause"}, repeat=repeat)


def fires(events):
    return [z.id for kind, z in events if kind == "fire"]


def trigger(*zones, hold=0.25):
    t = ZoneTrigger(hold=hold)
    t.set_zones(list(zones))
    return t


def test_resting_on_an_element_fires_it_once():
    t = trigger(zone())
    assert [k for k, _ in t.update(0.0, 150, 150)] == ["enter"]
    assert fires(t.update(0.1, 152, 150)) == []
    assert fires(t.update(0.3, 151, 151)) == ["play"]
    assert fires(t.update(1.0, 150, 150)) == []  # still held: no second press


def test_sweeping_across_does_not_fire():
    t = trigger(zone())
    events = []
    for i, x in enumerate(range(0, 400, 40)):  # crosses the element in ~0.15 s
        events += t.update(i * 0.03, x, 170)
    assert fires(events) == []


def test_touch_again_to_fire_again():
    t = trigger(zone())
    t.update(0.0, 150, 150)
    assert fires(t.update(0.3, 150, 150)) == ["play"]
    assert [k for k, _ in t.update(0.4, 500, 500)] == ["leave"]
    t.update(0.5, 150, 150)
    assert fires(t.update(0.8, 150, 150)) == ["play"]


def test_repeating_element_keeps_firing_while_held():
    t = trigger(zone("vol", repeat=0.35))
    out = []
    for i in range(12):  # 0.0 .. 1.1 s at 10 fps
        out += fires(t.update(i / 10, 150, 150))
    assert out == ["vol"] * 3  # first at 0.3 s, then every 0.35 s: 0.7, 1.1


def test_jitter_at_the_edge_is_not_a_new_touch():
    t = trigger(zone())
    t.update(0.0, 295, 150)
    t.update(0.3, 295, 150)          # fired
    events = t.update(0.35, 305, 150)  # 5 px outside the edge, inside the 12 px margin
    assert events == []


def test_hidden_pointer_leaves():
    t = trigger(zone())
    t.update(0.0, 150, 150)
    assert [k for k, _ in t.update(0.1, None, None, visible=False)] == ["leave"]
    assert fires(t.update(0.5, None, None, visible=False)) == []


def test_top_element_wins_where_they_overlap():
    t = trigger(zone("under"), zone("over", x=150))
    t.update(0.0, 200, 150)
    assert fires(t.update(0.3, 200, 150)) == ["over"]


def test_deleting_the_touched_element_leaves_it():
    t = trigger(zone())
    t.update(0.0, 150, 150)
    assert [k for k, _ in t.set_zones([])] == ["leave"]
    assert t.update(0.5, 150, 150) == []



def test_mouse_button_is_passed_through():
    event = parse_sim_pointer({"type": "sim_pointer", "x": 5, "y": 5, "pressed": True}, 1920, 1080)
    assert event.pressed is True and event.to_message()["pressed"] is True
    with pytest.raises(ValueError):
        parse_sim_pointer({"type": "sim_pointer", "x": 5, "y": 5, "pressed": 1}, 1920, 1080)


def test_grip_corner_is_not_pressed_by_resting():
    t = trigger(zone())
    t.update(0.0, 110, 110)            # in the grip
    assert fires(t.update(0.5, 110, 110)) == []
    assert fires(t.update(0.6, 250, 200)) == []
    assert fires(t.update(1.0, 250, 200)) == ["play"]


# ---- pinch to click ----

FPS = 20


def feed(clicker, frames, start=0):
    return [clicker.update((start + i) / FPS, tip, pinch) for i, (tip, pinch) in enumerate(frames)]


def test_pinch_presses_where_you_were_pointing():
    clicker = PinchClick(press_frames=2, lookback=0.2)
    pointing = [((500, 300), None)] * 10
    closing = [((490, 310), None), ((480, 320), None), ((470, 330), None)]
    pinched = [((465, 335), (470, 340))] * 2
    out = feed(clicker, pointing + closing + pinched)
    assert out[-1] == ((500, 300), True)
    assert out[-2][1] is False


def test_held_pinch_drags_and_release_lands_where_dragged():
    clicker = PinchClick(release_frames=3)
    feed(clicker, [((500, 300), None)] * 5 + [((500, 300), (480, 320))] * 2)
    assert clicker.update(0.4, (600, 300), (580, 320)) == ((600, 300), True)
    out = [clicker.update(0.45 + i / FPS, (640, 290), None) for i in range(3)]
    assert [p for _, p in out] == [True, True, False]
    assert out[-1][0] == (600, 300)


def test_one_lost_frame_keeps_the_button_down():
    clicker = PinchClick(release_frames=3)
    feed(clicker, [((500, 300), None)] * 5 + [((500, 300), (480, 320))] * 2)
    assert clicker.update(10, (500, 300), None)[1] is True
    assert clicker.update(11, (500, 300), (480, 320))[1] is True
