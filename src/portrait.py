"""Baseline portrait rendering with a crisp subject and blurred background."""

import cv2
import numpy as np

from .segmentation import make_subject_alpha


def render_portrait(
    rgb,
    depth,
    focus_xy,
    strength,
    use_grabcut=False,
    grabcut_rect=None,
):
    """Blur the background with a Gaussian filter and keep the subject sharp.

    ``strength`` is between 0 and 1. This uniform-blur renderer is the
    checkpoint-one baseline; depth-aware blur is a later improvement.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 RGB image")
    if rgb.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8")
    if not np.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError("strength must be between 0 and 1")

    alpha = make_subject_alpha(
        rgb,
        depth,
        focus_xy,
        use_grabcut=use_grabcut,
        grabcut_rect=grabcut_rect,
    )
    if strength == 0.0:
        return rgb.copy()

    height, width = rgb.shape[:2]
    blur_radius = max(1, int(round(strength * max(height, width) / 20.0)))
    kernel_size = 2 * blur_radius + 1
    blurred_background = cv2.GaussianBlur(rgb, (kernel_size, kernel_size), 0)

    alpha = alpha[:, :, np.newaxis]
    composite = (
        rgb.astype(np.float32) * alpha
        + blurred_background.astype(np.float32) * (1.0 - alpha)
    )
    return np.clip(np.round(composite), 0, 255).astype(np.uint8)
