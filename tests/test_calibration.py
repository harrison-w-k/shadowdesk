import json

import cv2
import numpy as np
import pytest

from shadowdesk.calibration import (
    CalibrationError,
    compute_calibration,
    find_markers,
    load_calibration,
    marker_points,
    marker_radius,
    save_calibration,
)

PROJ = (1280, 720)
CAM = (1280, 720)
# Where the projector's corners land in the camera image: a tilted, off-centre view.
CAM_QUAD = np.float32([[210, 130], [1090, 95], [1170, 640], [160, 600]])


def projector_markers_image():
    w, h = PROJ
    img = np.full((h, w, 3), 255, np.uint8)
    r = marker_radius(w, h)
    for x, y in marker_points(w, h):
        cv2.circle(img, (round(x), round(y)), r, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (round(x), round(y)), round(r * 0.12), (255, 255, 255), -1, cv2.LINE_AA)
    return img


def projector_to_camera():
    w, h = PROJ
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(corners, CAM_QUAD)


def camera_view(projector_img):
    """What the camera sees: the projection warped into place on a dim room."""
    warped = cv2.warpPerspective(projector_img, projector_to_camera(), CAM, borderValue=(35, 35, 35))
    noise = np.random.default_rng(0).normal(0, 3, warped.shape)
    return np.clip(warped + noise, 0, 255).astype(np.uint8)


def expected_camera_markers():
    pts = marker_points(*PROJ).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, projector_to_camera()).reshape(-1, 2)


def test_markers_sit_inside_the_projector():
    pts = marker_points(1920, 1080)
    assert pts.shape == (5, 2)
    assert (pts[:, 0] > 0).all() and (pts[:, 0] < 1920).all()
    assert tuple(pts[4]) == (960, 540)


def test_find_markers_in_a_synthetic_camera_frame():
    found = find_markers(camera_view(projector_markers_image()))
    assert found is not None
    assert np.abs(found - expected_camera_markers()).max() < 1.5


def test_find_markers_on_a_blank_frame_returns_none():
    assert find_markers(np.full((720, 1280, 3), 200, np.uint8)) is None


def test_calibration_round_trip_recovers_the_transform():
    cam_pts = find_markers(camera_view(projector_markers_image()))
    cal = compute_calibration(cam_pts, marker_points(*PROJ), CAM, PROJ, camera_index=0)
    assert cal.reprojection_error < 1.0
    # The projector's corners, seen in the camera, map back to the corners.
    back = cal.to_projector(CAM_QUAD)
    assert np.abs(back - [[0, 0], [1280, 0], [1280, 720], [0, 720]]).max() < 3
    assert np.abs(cal.to_camera(back) - CAM_QUAD).max() < 0.01


def test_warp_straightens_the_camera_view():
    cal = compute_calibration(expected_camera_markers(), marker_points(*PROJ), CAM, PROJ)
    straight = cal.warp(camera_view(projector_markers_image()), scale=0.5)
    assert straight.shape == (360, 640, 3)
    # The centre marker is dark at the middle of the straightened image.
    assert straight[180 - 8, 320, 0] < 80


def test_warp_rejects_a_different_camera_resolution():
    cal = compute_calibration(expected_camera_markers(), marker_points(*PROJ), CAM, PROJ)
    with pytest.raises(CalibrationError, match="reopen it at that resolution"):
        cal.warp(np.zeros((480, 640, 3), np.uint8))


def test_crossed_handles_are_rejected():
    pts = expected_camera_markers()
    pts[[0, 1]] = pts[[1, 0]]
    with pytest.raises(CalibrationError, match="cross over"):
        compute_calibration(pts, marker_points(*PROJ), CAM, PROJ)


def test_misplaced_handle_shows_up_in_the_error():
    pts = expected_camera_markers()
    pts[4] += [25, 0]  # centre handle dragged off its marker
    cal = compute_calibration(pts, marker_points(*PROJ), CAM, PROJ)
    assert cal.reprojection_error > 3


def test_wrong_point_count_is_rejected():
    with pytest.raises(CalibrationError, match="3 camera points for 5"):
        compute_calibration([[0, 0], [1, 0], [1, 1]], marker_points(*PROJ), CAM, PROJ)


def test_save_and_load(tmp_path):
    path = tmp_path / "data" / "calibration.json"
    cal = compute_calibration(expected_camera_markers(), marker_points(*PROJ), CAM, PROJ, camera_index=2)
    save_calibration(cal, path)
    loaded = load_calibration(path)
    assert loaded.camera_index == 2
    assert loaded.camera_size == CAM and loaded.projector_size == PROJ
    assert np.allclose(loaded.homography, cal.homography)


def test_missing_file_means_not_calibrated(tmp_path):
    assert load_calibration(tmp_path / "calibration.json") is None


@pytest.mark.parametrize("content", ["not json", "[]", json.dumps({"homography": [[1, 0], [0, 1]]})])
def test_broken_file_fails_loudly(tmp_path, content):
    path = tmp_path / "calibration.json"
    path.write_text(content)
    with pytest.raises(CalibrationError, match="not a valid calibration file"):
        load_calibration(path)
