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
    if width <= 0 or height <= 0:
        raise ValueError("grabcut_rect must have positive size")

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(image_width, x + width)
    y1 = min(image_height, y + height)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("grabcut_rect must overlap the image")
    return x0, y0, x1 - x0, y1 - y0


def make_subject_alpha(
    rgb,
    depth,
    focus_xy,
    depth_tolerance=0.1,
    use_grabcut=False,
    grabcut_rect=None,
    before_grabcut_path=None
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
        candidates = np.abs(depth - focus_depth) <= depth_tolerance
        _, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
        # Keep only candidate pixels connected to the selected focus point.
        subject = labels == labels[y, x]

    if use_grabcut:
        height, width = rgb.shape[:2]
        if height < 3 or width < 3:
            raise ValueError("GrabCut requires an image at least 3x3 pixels")

        if grabcut_rect is not None:
            rectangle = validate_grabcut_rect(grabcut_rect, rgb.shape[:2])
            rect_x, rect_y, rect_width, rect_height = rectangle
            if not (
                rect_x <= x < rect_x + rect_width
                and rect_y <= y < rect_y + rect_height
            ):
                raise ValueError("focus_xy must be inside grabcut_rect")
        elif depth is not None:
            rectangle = None

        if rectangle is None:
            grabcut_mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
            grabcut_mask[subject] = cv2.GC_PR_FGD
        else:
            x0, y0, rect_width, rect_height = rectangle
            rect_slice = np.s_[y0 : y0 + rect_height, x0 : x0 + rect_width]
            grabcut_mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
            grabcut_mask[rect_slice] = cv2.GC_PR_FGD
            if depth is not None:
                grabcut_mask[rect_slice] = cv2.GC_PR_BGD
                depth_candidates = subject[rect_slice]
                rect_mask = grabcut_mask[rect_slice]
                rect_mask[depth_candidates] = cv2.GC_PR_FGD

        seed_r = max(2, int(min(height, width) * 0.01))
        seed_x0 = max(0, x - seed_r)
        seed_x1 = min(width, x + seed_r + 1)
        seed_y0 = max(0, y - seed_r)
        seed_y1 = min(height, y + seed_r + 1)
        if rectangle is not None:
            x0, y0, rect_width, rect_height = rectangle
            seed_x0 = max(seed_x0, x0)
            seed_x1 = min(seed_x1, x0 + rect_width)
            seed_y0 = max(seed_y0, y0)
            seed_y1 = min(seed_y1, y0 + rect_height)
        grabcut_mask[seed_y0:seed_y1, seed_x0:seed_x1] = cv2.GC_FGD
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)

        if before_grabcut_path is not None:
            initial_alpha = (
                subject.astype(np.uint8) * 255
                if subject is not None
                else np.isin(
                    grabcut_mask, [cv2.GC_FGD, cv2.GC_PR_FGD]
                ).astype(np.uint8) * 255
            )
            if not cv2.imwrite(str(before_grabcut_path), initial_alpha):
                raise OSError(
                    f"Could not write pre-GrabCut mask: {before_grabcut_path}"
                )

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
        _, labels = cv2.connectedComponents(subject.astype(np.uint8), connectivity=8)
        subject = labels == labels[y, x]

    return subject.astype(np.float32)
