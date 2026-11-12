"""A simulated projector + camera for testing screen mode.

The camera sees: room light + each projector colour channel's contribution,
through a gamma-2.2 projector response. A hand shadow blocks the projector
light, leaving only room light.
"""

import cv2
import numpy as np

from shadowdesk.shadow import LIGHT_LEVELS, LightModel

H, W = 270, 480

xs = np.linspace(0.8, 1.0, W, dtype=np.float32)[None, :].repeat(H, axis=0)  # projector falloff
BLACK = (18 + 6 * xs).astype(np.float32)
GAINS = np.stack([30 * xs, 110 * xs, 60 * xs], axis=2)  # camera gray per projector channel (B, G, R)
RESPONSE = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)


def true_model() -> LightModel:
    return LightModel(BLACK, GAINS, RESPONSE)


def camera_sees(display: np.ndarray, shadow: np.ndarray | None = None) -> np.ndarray:
    """Gray camera image (detection resolution) of the desk showing `display`."""
    img = BLACK + (RESPONSE[display] * GAINS).sum(axis=2)
    if shadow is not None:
        img = np.where(shadow, BLACK, img)
    return img.astype(np.float32)


def solid(bgr) -> np.ndarray:
    return np.full((H, W, 3), bgr, np.uint8)


def level_captures() -> dict[str, np.ndarray]:
    return {name: camera_sees(solid(bgr)) for name, bgr in LIGHT_LEVELS.items()}


def app_screen() -> np.ndarray:
    """A light desktop with a dark window, a dark finger-thin toolbar strip and text."""
    d = solid((235, 235, 235))
    cv2.rectangle(d, (300, 20), (470, 200), (40, 40, 40), -1)     # dark-themed window
    cv2.rectangle(d, (250, 100), (300, 116), (30, 30, 30), -1)    # thin dark strip poking out of it
    cv2.rectangle(d, (20, 20), (200, 40), (200, 120, 40), -1)     # coloured title bar
    for y in range(60, 120, 12):
        cv2.line(d, (30, y), (180, y), (60, 60, 60), 2)            # lines of text
    return d


def hand_shadow() -> np.ndarray:
    """A hand from the bottom edge, index tip at (130, 120), over the light part."""
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (90, 190), (170, H), 255, -1)      # palm
    cv2.rectangle(m, (122, 120), (138, 190), 255, -1)   # index finger
    return m > 0
