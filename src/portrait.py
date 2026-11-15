"""Baseline portrait rendering with a crisp subject and blurred background."""

import cv2
import numpy as np

from .segmentation import make_subject_alpha, validate_depth, validate_rgb


def validate_alpha(alpha, image_shape):
    if not isinstance(alpha, np.ndarray) or alpha.ndim != 2:
        raise ValueError("alpha must be a 2D foreground mask")
    if alpha.shape != image_shape:
        raise ValueError("alpha and rgb must have the same height and width")
    if not np.issubdtype(alpha.dtype, np.number):
        raise ValueError("alpha must contain numeric values")

    alpha = alpha.astype(np.float32, copy=False)
    if not np.isfinite(alpha).all() or np.any(alpha < 0.0) or np.any(alpha > 1.0):
        raise ValueError("alpha values must be finite and between 0 and 1")
    return alpha


def render_portrait(
    rgb,
    depth,
    focus_xy,
    strength,
    use_grabcut=False,
    grabcut_rect=None,
    alpha=None
):
    """Blur the background with a Gaussian filter and keep the subject sharp.

    ``strength`` is between 0 and 1. This uniform-blur renderer is the
    checkpoint-one baseline; depth-aware blur is a later improvement. A
    precomputed alpha mask can be passed to reuse a segmentation result.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 RGB image")
    if rgb.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8")
    if not np.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError("strength must be between 0 and 1")

    if alpha is None:
        alpha = make_subject_alpha(
            rgb,
            depth,
            focus_xy,
            use_grabcut=use_grabcut,
            grabcut_rect=grabcut_rect
        )
    else:
        alpha = validate_alpha(alpha, rgb.shape[:2])
    if strength == 0.0:
        return rgb.copy()

    height, width = rgb.shape[:2]
    max_dim = max(height, width)
    blur_radius = max(1, int(round(strength * max_dim / 20.0)))
    kernel_size = 2 * blur_radius + 1
    blurred_background = cv2.GaussianBlur(rgb, (kernel_size, kernel_size), 0)

    alpha = alpha[:, :, np.newaxis]

    foreground_contribution = rgb.astype(np.float32) * alpha
    background_contribution = blurred_background.astype(np.float32) * (1.0 - alpha)

    composite = foreground_contribution + background_contribution

    return np.clip(np.round(composite), 0, 255).astype(np.uint8)


def render_depth_aware_portrait(
    rgb,
    depth,
    focus_xy,
    strength,
    alpha,
    focus_band=0.04
):
    """Render a portrait with blur that increases with distance from focus.

    The input depth follows the shared near=1, far=0 convention. ``alpha`` is
    a foreground mask from segmentation. A foreground-sized region is filled
    from nearby background colors before blurring to reduce edge color bleed.
    """
    validate_rgb(rgb)
    depth, focus_x, focus_y = validate_depth(rgb, depth, focus_xy)
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    if not np.isfinite(focus_band) or not 0.0 <= focus_band <= 1.0:
        raise ValueError("focus_band must be between 0 and 1")
    alpha = validate_alpha(alpha, rgb.shape[:2])
    if strength == 0.0:
        return rgb.copy()

    height, width = depth.shape
    half_window = max(3, int(min(height, width) * 0.01))
    # The median makes the focus depth less sensitive to a noisy center pixel.
    focus_patch = depth[
        max(0, focus_y - half_window) : focus_y + half_window + 1,
        max(0, focus_x - half_window) : focus_x + half_window + 1]
    focus_depth = float(np.median(focus_patch))

    # Keep the focus band sharp, then normalize remaining depth differences to [0, 1].
    max_difference = max(focus_depth, 1.0 - focus_depth)
    blur_range = max(max_difference - focus_band, 1e-6)
    depth_difference = np.abs(depth - focus_depth)
    blur_amount = np.clip(
        (depth_difference - focus_band) / blur_range, 0.0, 1.0)
    transition_sigma = max(1.0, min(height, width) * 0.01)
    blur_amount = cv2.GaussianBlur(blur_amount, (0, 0), transition_sigma)
    blur_amount = np.clip(blur_amount, 0.0, 1.0)

    max_sigma = strength * max(height, width) * 0.02
    if max_sigma <= 0.0:
        return rgb.copy()

    subject_mask = (alpha >= 0.5).astype(np.uint8) * 255
    if np.any(subject_mask):
        dilation_radius = max(2, int(np.ceil(max_sigma)))
        kernel_size = dilation_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        expanded_mask = cv2.dilate(subject_mask, kernel)
        # Replace subject pixels and their blur-edge neighborhood before filtering.
        inpaint_radius = max(3, int(min(height, width) * 0.005))
        background_source = cv2.inpaint(rgb, expanded_mask, inpaint_radius, cv2.INPAINT_TELEA)
    else:
        background_source = rgb

    blur_levels = [background_source.astype(np.float32)]
    # Generate 1 level for every 10 pixels of max blur, capped between 4 and 8
    num_levels = max(4, min(8, int(max_sigma / 10.0)))
    for level in range(1, num_levels+1):
        sigma = max_sigma * level / float(num_levels)
        blurred = cv2.GaussianBlur(background_source, (0, 0), sigma)
        blur_levels.append(blurred.astype(np.float32))

    level_map = blur_amount * float(num_levels)
    lower_level = np.floor(level_map).astype(np.int32)
    blend_amount = (level_map - lower_level)[:, :, np.newaxis]
    depth_blurred = np.zeros_like(blur_levels[0])

    # Interpolate neighboring blur levels per pixel to avoid visible blur bands.
    for level in range(num_levels):
        pixels = lower_level == level
        if np.any(pixels):
            weight = blend_amount[pixels]
            depth_blurred[pixels] = (
                blur_levels[level][pixels] * (1.0 - weight)
                + blur_levels[level + 1][pixels] * weight
            )
    max_blur_pixels = lower_level == num_levels
    depth_blurred[max_blur_pixels] = blur_levels[num_levels][max_blur_pixels]

    # Feather the mask edge while keeping the original foreground image crisp.
    edge_sigma = min(2.0, max(0.7, max(height, width) / 600.0))
    soft_alpha = cv2.GaussianBlur(alpha, (0, 0), edge_sigma)
    soft_alpha = np.clip(soft_alpha, 0.0, 1.0)[:, :, np.newaxis]
    foreground_final = rgb.astype(np.float32) * soft_alpha
    background_final = depth_blurred * (1.0 - soft_alpha)
    composite = foreground_final + background_final
    return np.clip(np.round(composite), 0, 255).astype(np.uint8)
