import time

import numpy as np
import pytest

from shadowdesk.camera import CONTROLS, CameraError, CameraManager


class FakeSource:
    """Stands in for a webcam: delivers grey frames and remembers control values."""

    def __init__(self, index, width=None, height=None, fail_after=None, refuse=()):
        self.description = f"fake camera {index}"
        self.width = width or 640
        self.height = height or 480
        self.fail_after = fail_after
        self.refuse = set(refuse)
        self.reads = 0
        self.released = False
        self.controls = {name: 0.0 for name in CONTROLS}

    def read(self):
        time.sleep(0.005)
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            return False, None
        return True, np.full((self.height, self.width, 3), 128, np.uint8)

    def set_control(self, name, value):
        if name in self.refuse:
            return False
        self.controls[name] = float(value)
        return True

    def get_control(self, name):
        return self.controls[name]

    def open_driver_dialog(self):
        return True

    def release(self):
        self.released = True


def fake_factory(available=(0,), **kwargs):
    """A source factory where only the given camera indices exist."""
    made = []

    def factory(index, width, height):
        if index not in available:
            raise CameraError(f"camera {index} could not be opened")
        source = FakeSource(index, width, height, **kwargs)
        made.append(source)
        return source

    factory.made = made
    return factory


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def camera():
    manager = CameraManager(fake_factory(available=(0, 2)))
    yield manager
    manager.close()


@pytest.fixture(autouse=True)
def no_real_media(monkeypatch):
    """Tests never read what's really playing on this computer."""
    import shadowdesk.media

    class Silent:
        def __call__(self):
            return None

    monkeypatch.setattr(shadowdesk.media, "WindowsMediaReader", Silent)
