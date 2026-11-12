"""Hands working the computer's mouse and windows (with a fake mouse and windows)."""

import pytest

from shadowdesk.actions import DeskControl
from shadowdesk.pointer import PointerEvent

DISPLAY = {"left": 2560, "top": 0, "width": 1920, "height": 1080, "label": "display 2"}


class FakeInput:
    def __init__(self) -> None:
        self.pos = (0, 0)
        self.calls: list[tuple] = []
        self.rects = {7: (2700, 100, 800, 600)}

    def cursor(self):
        return self.pos

    def move(self, x, y):
        self.pos = (x, y)
        self.calls.append(("move", x, y))

    def button(self, down):
        self.calls.append(("down" if down else "up",))

    def window_at(self, x, y):
        return 7

    def window_rect(self, hwnd):
        return self.rects[hwnd]

    def set_window_rect(self, hwnd, rect):
        self.rects[hwnd] = rect
        self.calls.append(("rect", rect))

    def window_title(self, hwnd):
        return "Notes"


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def ctl():
    io, clock = FakeInput(), Clock()
    c = DeskControl(lambda: io, clock=clock)
    c.enable(DISPLAY, (1920, 1080))
    c.io, c.clk = io, clock
    return c


def hand(x, y, pressed=False, source="shadow", visible=True):
    return PointerEvent(x=x, y=y, visible=visible, source=source, pressed=pressed)


def test_hand_moves_the_cursor_on_the_projector_display(ctl):
    ctl.handle(hand(100, 50))
    assert ctl.io.calls == [("move", 2660, 50)]


def test_pinch_holds_the_left_button_and_drags(ctl):
    ctl.handle(hand(100, 50))
    ctl.handle(hand(100, 50, pressed=True))
    ctl.handle(hand(400, 300, pressed=True))   # dragging a title bar
    ctl.handle(hand(400, 300))
    assert [c[0] for c in ctl.io.calls] == ["move", "move", "down", "move", "move", "up"]


def test_hand_leaving_releases_the_button(ctl):
    ctl.handle(hand(100, 50, pressed=True))
    ctl.handle(hand(None, None, visible=False))
    assert ctl.io.calls[-1] == ("up",) and not ctl.down


def test_disable_releases_the_button(ctl):
    ctl.handle(hand(100, 50, pressed=True))
    ctl.disable()
    assert ctl.io.calls[-1] == ("up",)
    ctl.handle(hand(200, 50))
    assert ctl.io.calls[-1] == ("up",)  # off: nothing more happens


def test_the_mouse_on_the_projector_page_is_ignored(ctl):
    ctl.handle(hand(100, 50, source="sim"))
    assert ctl.io.calls == []


def test_moving_the_real_mouse_takes_over(ctl):
    ctl.handle(hand(100, 50))
    ctl.io.pos = (100, 900)          # someone grabbed the real mouse
    ctl.handle(hand(110, 50))
    assert len([c for c in ctl.io.calls if c[0] == "move"]) == 1
    assert ctl.status()["yielding"]
    ctl.clk.t = 2.0                  # they let go
    ctl.handle(hand(120, 50))
    assert ctl.io.calls[-1] == ("move", 2680, 50)


def test_two_hands_pinching_scale_and_move_a_window(ctl):
    ctl.handle(hand(500, 400, pressed=True))
    ctl.handle(hand(700, 400, pressed=True, source="shadow2"))   # both pinch: grab the window
    assert ctl.status()["scaling"] == "Notes"
    assert ("up",) in ctl.io.calls                               # one-hand drag let go first
    ctl.handle(hand(400, 400, pressed=True))                      # spread to double the gap
    ctl.handle(hand(800, 400, pressed=True, source="shadow2"))
    x, y, w, h = ctl.io.rects[7]
    assert (w, h) == (1600, 1200)
    assert (x + w / 2, y + h / 2) == (2700 + 400, 100 + 300)      # same centre: hands' middle didn't move


def test_one_hand_letting_go_ends_scaling(ctl):
    ctl.handle(hand(500, 400, pressed=True))
    ctl.handle(hand(700, 400, pressed=True, source="shadow2"))
    ctl.handle(hand(700, 400, pressed=False, source="shadow2"))
    assert ctl.status()["scaling"] is None
