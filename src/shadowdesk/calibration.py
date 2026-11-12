"""Camera-to-projector calibration.

This is the only place camera pixels become projector pixels. The projector
shows five markers (four near the corners, one in the centre); their positions
in the camera image, found automatically or dragged into place by hand, give a
homography from camera pixels to projector pixels. The centre marker makes the
fit overdetermined, so the reprojection error is a real quality score.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class CalibrationError(ValueError):
    """Calibration points or a calibration file are unusable."""


MARKER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left", "centre")


def marker_radius(width: int, height: int) -> int:
    return round(min(width, height) * 0.06)


def marker_points(width: int, height: int) -> np.ndarray:
    """Marker centres in projector pixels, in MARKER_NAMES order."""
    m = round(marker_radius(width, height) * 1.5)
    return np.array(
        [[m, m], [width - m, m], [width - m, height - m], [m, height - m], [width / 2, height / 2]],
        dtype=np.float64,
    )


def _as_points(points: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must be a list of [x, y] pairs") from exc
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{name} must be finite numbers")
    return arr


@dataclass
class Calibration:
    homography: np.ndarray        # 3x3, camera px -> projector px
    camera_points: np.ndarray     # (N, 2) marker centres seen by the camera
    projector_points: np.ndarray  # (N, 2) where those markers were projected
    camera_size: tuple[int, int]
    projector_size: tuple[int, int]
    camera_index: int | None
    reprojection_error: float     # RMS, projector px

    def to_projector(self, points: Any) -> np.ndarray:
        pts = _as_points(points, "points").reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)

    def to_camera(self, points: Any) -> np.ndarray:
        pts = _as_points(points, "points").reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.linalg.inv(self.homography)).reshape(-1, 2)

    def warp(self, frame: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """The camera frame as seen from the projector, at `scale` x projector size."""
        h, w = frame.shape[:2]
        if (w, h) != self.camera_size:
            raise CalibrationError(
                f"calibrated for a {self.camera_size[0]}x{self.camera_size[1]} camera image, "
                f"but the camera gives {w}x{h}; reopen it at that resolution or recalibrate"
            )
        s = np.diag([scale, scale, 1.0])
        size = (round(self.projector_size[0] * scale), round(self.projector_size[1] * scale))
        return cv2.warpPerspective(frame, s @ self.homography, size, flags=cv2.INTER_LINEAR)

    def to_json(self) -> dict[str, Any]:
        return {
            "homography": self.homography.tolist(),
            "camera_points": self.camera_points.tolist(),
            "projector_points": self.projector_points.tolist(),
            "camera_size": list(self.camera_size),
            "projector_size": list(self.projector_size),
            "camera_index": self.camera_index,
            "reprojection_error": round(self.reprojection_error, 3),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Calibration":
        try:
            homography = np.asarray(data["homography"], dtype=np.float64)
            if homography.shape != (3, 3) or not np.all(np.isfinite(homography)):
                raise CalibrationError("homography must be a 3x3 matrix of numbers")
            camera_size = tuple(int(v) for v in data["camera_size"])
            projector_size = tuple(int(v) for v in data["projector_size"])
            if len(camera_size) != 2 or len(projector_size) != 2:
                raise CalibrationError("camera_size and projector_size must be [width, height]")
            index = data.get("camera_index")
            return cls(
                homography=homography,
                camera_points=_as_points(data["camera_points"], "camera_points"),
                projector_points=_as_points(data["projector_points"], "projector_points"),
                camera_size=camera_size,
                projector_size=projector_size,
                camera_index=None if index is None else int(index),
                reprojection_error=float(data["reprojection_error"]),
            )
        except KeyError as exc:
            raise CalibrationError(f"missing field {exc.args[0]!r}") from exc
        except (TypeError, ValueError) as exc:
            if isinstance(exc, CalibrationError):
                raise
            raise CalibrationError(str(exc)) from exc


def compute_calibration(
    camera_points: Any,
    projector_points: Any,
    camera_size: tuple[int, int],
    projector_size: tuple[int, int],
    camera_index: int | None = None,
) -> Calibration:
    cam = _as_points(camera_points, "camera_points")
    proj = _as_points(projector_points, "projector_points")
    if len(cam) != len(proj):
        raise CalibrationError(f"got {len(cam)} camera points for {len(proj)} markers")
    if len(cam) < 4:
        raise CalibrationError("need at least 4 points")
    # The four corner handles must form a simple quadrilateral; crossed
    # handles (two swapped) give a twisted, useless mapping.
    if not cv2.isContourConvex(cam[:4].astype(np.float32).reshape(-1, 1, 2)):
        raise CalibrationError(
            "the corner handles cross over or fold in: check each numbered handle sits on its matching marker"
        )
    homography, _ = cv2.findHomography(cam, proj, 0)  # least squares over all points
    if homography is None:
        raise CalibrationError("the points are degenerate (three in a line, or two on top of each other)")
    cal = Calibration(
        homography=homography,
        camera_points=cam,
        projector_points=proj,
        camera_size=(int(camera_size[0]), int(camera_size[1])),
        projector_size=(int(projector_size[0]), int(projector_size[1])),
        camera_index=camera_index,
        reprojection_error=0.0,
    )
    residual = cal.to_projector(cam) - proj
    cal.reprojection_error = float(np.sqrt((residual**2).sum(axis=1).mean()))
    return cal


def save_calibration(cal: Calibration, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal.to_json(), indent=2))
    os.replace(tmp, path)


def load_calibration(path: Path) -> Calibration | None:
    """The saved calibration, None if there is none, or CalibrationError if it's broken."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise CalibrationError("expected a JSON object")
        return Calibration.from_json(data)
    except (json.JSONDecodeError, CalibrationError) as exc:
        raise CalibrationError(f"{path} is not a valid calibration file ({exc}); delete it and recalibrate") from exc


def find_markers(frame: np.ndarray) -> np.ndarray | None:
    """Find the five projected markers in a camera frame.

    Returns their centres in MARKER_NAMES order, assuming the camera sees the
    desk the right way up (marker 1 nearest the image's top-left). If the
    camera is rotated or mirrored the handles will be misnumbered, and the page
    offers rotate/mirror buttons to fix that.
    """
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Two-level hierarchy: outer boundaries of dark regions, then their holes.
    # The markers sit inside the lit area, which is itself a hole in the dark
    # room, so RETR_EXTERNAL would miss them; take every outer boundary instead.
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None

    h, w = gray.shape
    min_area = (min(w, h) * 0.01) ** 2
    candidates = []
    for c, (_, _, _, parent) in zip(contours, hierarchy[0]):
        if parent != -1:
            continue  # a hole, e.g. the white aiming dot in a marker
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # the unlit room around the projection touches the border
        perimeter = cv2.arcLength(c, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.6:
            continue
        m = cv2.moments(c)
        candidates.append((area, m["m10"] / m["m00"], m["m01"] / m["m00"]))
    if len(candidates) < 5:
        return None

    candidates.sort(reverse=True)
    top = candidates[:5]
    # Five markers come out roughly the same size; anything else is noise.
    if top[-1][0] < top[0][0] * 0.2:
        return None
    pts = np.array([[cx, cy] for _, cx, cy in top])
    centre_idx = int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
    centre = pts[centre_idx]
    corners = np.delete(pts, centre_idx, axis=0)
    s, d = corners.sum(axis=1), corners[:, 1] - corners[:, 0]
    ordered = [corners[np.argmin(s)], corners[np.argmin(d)], corners[np.argmax(s)], corners[np.argmax(d)]]
    if len({tuple(p) for p in ordered}) != 4:
        return None
    return np.array(ordered + [centre])
