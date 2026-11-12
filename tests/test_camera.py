import time

import cv2
import numpy as np
import pytest

from shadowdesk.camera import (
    CameraError,
    CameraManager,
    FpsMeter,
    VideoFileSource,
    frame_brightness,
    probe_cameras,
)
from tests.conftest import fake_factory, wait_for


def test_fps_meter_measures_steady_rate():
    meter = FpsMeter(window=2.0)
    for i in range(61):
        meter.tick(i / 30)
    assert meter.fps(2.0) == pytest.approx(30, rel=0.01)


def test_fps_meter_reads_zero_when_frames_stop():
    meter = FpsMeter()
    for i in range(30):
        meter.tick(i / 30)
    assert meter.fps(5.0) == 0.0


def test_frame_brightness():
    frame = np.zeros((40, 40, 3), np.uint8)
    frame[:20] = 255
    b = frame_brightness(frame)
    assert b["mean"] == pytest.approx(127.5, abs=1)
    assert b["clipped"] == pytest.approx(0.5, abs=0.01)


def test_probe_reports_working_and_missing_cameras():
    found = probe_cameras(range(3), fake_factory(available=(1,)))
    assert [c["ok"] for c in found] == [False, True, False]
    assert found[1]["width"] == 640  # probe opens at the camera default
    assert "could not be opened" in found[0]["error"]


def test_open_reads_frames_in_background(camera):
    status = camera.open(0, 320, 240)
    assert status["open"] and status["index"] == 0
    assert wait_for(lambda: camera.status()["frames"] > 5)
    status = camera.status()
    assert (status["width"], status["height"]) == (320, 240)
    assert status["brightness"]["mean"] == 128
    _, data = camera.jpeg()
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (240, 320, 3)


def test_open_missing_camera_fails_loudly(camera):
    with pytest.raises(CameraError, match="camera 1"):
        camera.open(1)
    assert not camera.is_open


def test_close_releases_the_source():
    factory = fake_factory()
    manager = CameraManager(factory)
    manager.open(0)
    manager.close()
    assert factory.made[0].released
    assert not manager.is_open
    assert manager.status()["open"] is False


def test_reopening_releases_the_previous_camera():
    factory = fake_factory(available=(0, 1))
    manager = CameraManager(factory)
    manager.open(0)
    manager.open(1)
    assert factory.made[0].released
    assert manager.status()["index"] == 1
    manager.close()


def test_camera_that_stops_delivering_reports_error():
    manager = CameraManager(fake_factory(fail_after=3))
    manager.open(0)
    assert wait_for(lambda: manager.status()["error"] is not None)
    assert "stopped delivering frames" in manager.status()["error"]
    manager.close()


def test_controls_are_set_and_read_back(camera):
    camera.open(0)
    result = camera.set_controls({"exposure": -6, "auto_wb": 0})
    assert result["accepted"] == {"exposure": True, "auto_wb": True}
    assert result["controls"]["exposure"] == -6.0


def test_refused_control_is_reported():
    manager = CameraManager(fake_factory(refuse={"autofocus"}))
    manager.open(0)
    result = manager.set_controls({"autofocus": 0, "focus": 10})
    assert result["accepted"] == {"autofocus": False, "focus": True}
    manager.close()


def test_unknown_control_is_rejected(camera):
    camera.open(0)
    with pytest.raises(ValueError, match="zoom"):
        camera.set_controls({"zoom": 2})


def test_controls_need_an_open_camera(camera):
    with pytest.raises(CameraError, match="no camera is open"):
        camera.read_controls()


def test_probe_skips_the_open_camera(camera):
    camera.open(0)
    wait_for(lambda: camera.status()["frames"] > 0)
    found = camera.probe(range(3))
    assert found[0]["in_use"] is True
    assert [c["ok"] for c in found] == [True, False, True]


def test_video_file_source_loops(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 100, (64, 48))
    for i in range(3):
        writer.write(np.full((48, 64, 3), i * 80, np.uint8))
    writer.release()

    source = VideoFileSource(path)
    frames = [source.read() for _ in range(5)]
    source.release()
    assert all(ok for ok, _ in frames)
    assert frames[0][1].shape == (48, 64, 3)
    # Frame 4 is the first frame again.
    assert abs(int(frames[3][1].mean()) - int(frames[0][1].mean())) < 5


def test_missing_video_file_fails_loudly(tmp_path):
    with pytest.raises(CameraError, match="could not be opened"):
        VideoFileSource(str(tmp_path / "nope.avi"))


def test_probe_gives_up_on_a_camera_that_hangs():
    def factory(index, width, height):
        if index == 1:
            time.sleep(2)  # like a virtual camera that takes ages to fail
        return fake_factory(available=(0, 1))(index, width, height)

    start = time.monotonic()
    found = probe_cameras(range(2), factory, timeout=0.5)
    assert time.monotonic() - start < 1.5
    assert found[0]["ok"] is True
    assert found[1]["ok"] is False and "no answer within" in found[1]["error"]
