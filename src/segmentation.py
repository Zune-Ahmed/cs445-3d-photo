"""Simple focus-depth subject masks for portrait rendering."""

import cv2
import numpy as np


def validate_rgb(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 RGB image")
    if rgb.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8")


def validate_focus(focus_xy, shape):
    if not isinstance(focus_xy, (tuple, list, np.ndarray)) or len(focus_xy) != 2:
        raise ValueError("focus_xy must contain an (x, y) coordinate")
    x, y = focus_xy
    if not np.isfinite(x) or not np.isfinite(y):
        raise ValueError("focus_xy must contain finite coordinates")
    x, y = int(round(x)), int(round(y))
    height, width = shape
    if x < 0 or x >= width or y < 0 or y >= height:
        raise ValueError("focus_xy must be inside the image")
    return x, y


def validate_depth(rgb, depth, focus_xy):
    if not isinstance(depth, np.ndarray) or depth.ndim != 2:
        raise ValueError("depth must be a 2D array")
    if depth.shape != rgb.shape[:2]:
        raise ValueError("depth and rgb must have the same height and width")
    if not np.issubdtype(depth.dtype, np.number):
        raise ValueError("depth must contain numeric values")

    depth = depth.astype(np.float32, copy=False)
    if not np.isfinite(depth).all():
        raise ValueError("depth must contain only finite values")
    if np.any(depth < 0.0) or np.any(depth > 1.0):
        raise ValueError("depth values must be normalized to [0, 1]")
    x, y = validate_focus(focus_xy, depth.shape)
    return depth, x, y


def validate_grabcut_rect(grabcut_rect, shape):
    if not isinstance(grabcut_rect, (tuple, list, np.ndarray)) or len(grabcut_rect) != 4:
        raise ValueError("grabcut_rect must contain (x, y, width, height)")
    if any(not np.isfinite(value) for value in grabcut_rect):
        raise ValueError("grabcut_rect values must be finite")

    x, y, width, height = (int(round(value)) for value in grabcut_rect)
    image_height, image_width = shape
    if x <= 0 or y <= 0 or width <= 0 or height <= 0:
        raise ValueError("grabcut_rect must have positive size and leave a background border")
    if x + width >= image_width or y + height >= image_height:
        raise ValueError("grabcut_rect must leave a background border inside the image")
    return x, y, width, height


def make_subject_alpha(
    rgb,
    depth,
    focus_xy,
    depth_tolerance=0.08,
    use_grabcut=False,
    grabcut_rect=None,
):
    """Create a binary foreground mask from depth or a GrabCut rectangle.

    Depth follows the project convention: 1 is near and 0 is far. When depth
    is unavailable, GrabCut can be initialized with a manually selected
    rectangle and focus point instead.
    """
    validate_rgb(rgb)
    if not np.isfinite(depth_tolerance) or not 0.0 <= depth_tolerance <= 1.0:
        raise ValueError("depth_tolerance must be between 0 and 1")

    if depth is None:
        if not use_grabcut:
            raise ValueError("depth is required unless use_grabcut is enabled")
        x, y = validate_focus(focus_xy, rgb.shape[:2])
        rectangle = validate_grabcut_rect(grabcut_rect, rgb.shape[:2])
        rect_x, rect_y, rect_width, rect_height = rectangle
        if not (rect_x <= x < rect_x + rect_width and rect_y <= y < rect_y + rect_height):
            raise ValueError("focus_xy must be inside grabcut_rect")
        subject = None
    else:
        depth, x, y = validate_depth(rgb, depth, focus_xy)
        focus_depth = depth[y, x]
        candidates = depth >= focus_depth - depth_tolerance
        _, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
        subject = labels == labels[y, x]

    if use_grabcut:
        height, width = rgb.shape[:2]
        if height < 3 or width < 3:
            raise ValueError("GrabCut requires an image at least 3x3 pixels")

        if depth is None:
            x0, y0, rect_width, rect_height = rectangle
            grabcut_mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
            grabcut_mask[y0 : y0 + rect_height, x0 : x0 + rect_width] = cv2.GC_PR_FGD
        else:
            grabcut_mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
            grabcut_mask[subject] = cv2.GC_PR_FGD
            grabcut_mask[0, :] = cv2.GC_BGD
            grabcut_mask[-1, :] = cv2.GC_BGD
            grabcut_mask[:, 0] = cv2.GC_BGD
            grabcut_mask[:, -1] = cv2.GC_BGD

        grabcut_mask[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = cv2.GC_FGD
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(
            rgb,
            grabcut_mask,
            None,
            background_model,
            foreground_model,
            5,
            cv2.GC_INIT_WITH_MASK,
        )
        subject = np.logical_or(
            grabcut_mask == cv2.GC_FGD,
            grabcut_mask == cv2.GC_PR_FGD,
        )

    return subject.astype(np.float32)
