import cv2
import numpy as np
import pytest

from src.portrait import render_portrait
from src.segmentation import make_subject_alpha


def make_synthetic_portrait(size=96):
    y, x = np.indices((size, size))
    background = ((x + y) % 2 * 180 + 35).astype(np.uint8)
    rgb = np.stack(
        (background, np.full_like(background, 90), 255 - background),
        axis=2,
    )

    center = size // 2
    radius = size // 4
    subject = (x - center) ** 2 + (y - center) ** 2 <= radius**2
    rgb[subject] = (220, 120, 70)

    depth = np.full((size, size), 0.2, dtype=np.float32)
    depth[subject] = 0.8
    return rgb, depth, subject


def test_make_subject_alpha_selects_connected_focus_depth_region():
    rgb, depth, subject = make_synthetic_portrait()

    alpha = make_subject_alpha(rgb, depth, (48, 48))

    assert alpha.shape == depth.shape
    assert alpha.dtype == np.float32
    assert np.all((alpha >= 0.0) & (alpha <= 1.0))
    np.testing.assert_array_equal(alpha, subject.astype(np.float32))


def test_grabcut_refines_the_focus_depth_mask():
    rgb, depth, subject = make_synthetic_portrait()

    alpha = make_subject_alpha(rgb, depth, (48, 48), use_grabcut=True)

    assert alpha[48, 48] == 1.0
    assert alpha[4, 4] == 0.0
    assert np.all((alpha == 0.0) | (alpha == 1.0))
    assert cv2.countNonZero(alpha.astype(np.uint8)) > 0


def test_grabcut_can_make_a_mask_without_a_depth_map():
    rgb, _, subject = make_synthetic_portrait()

    alpha = make_subject_alpha(
        rgb,
        None,
        (48, 48),
        use_grabcut=True,
        grabcut_rect=(20, 20, 56, 56),
    )

    assert alpha.shape == subject.shape
    assert alpha[48, 48] == 1.0
    assert alpha[4, 4] == 0.0
    assert np.mean(alpha[subject]) > 0.9
    assert np.mean(alpha[~subject]) < 0.1


def test_grabcut_requires_focus_point_inside_initial_rectangle():
    rgb, _, _ = make_synthetic_portrait()

    with pytest.raises(ValueError, match="inside grabcut_rect"):
        make_subject_alpha(
            rgb,
            None,
            (48, 48),
            use_grabcut=True,
            grabcut_rect=(5, 5, 20, 20),
        )


def test_render_portrait_keeps_subject_sharp_and_blurs_background():
    rgb, depth, subject = make_synthetic_portrait()

    result = render_portrait(rgb, depth, (48, 48), strength=1.0)

    assert result.shape == rgb.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result[subject], rgb[subject])

    background_region = np.zeros(subject.shape, dtype=bool)
    background_region[8:-8, 8:-8] = ~subject[8:-8, 8:-8]
    original_variance = np.var(rgb[background_region].astype(np.float32))
    result_variance = np.var(result[background_region].astype(np.float32))
    assert result_variance < original_variance


def test_zero_strength_returns_an_unchanged_rgb_copy():
    rgb, depth, _ = make_synthetic_portrait()

    result = render_portrait(rgb, depth, (48, 48), strength=0.0)

    np.testing.assert_array_equal(result, rgb)
    assert result is not rgb


def test_make_subject_alpha_rejects_mismatched_depth_shape():
    rgb, depth, _ = make_synthetic_portrait()

    with pytest.raises(ValueError, match="same height and width"):
        make_subject_alpha(rgb, depth[:-1], (48, 48))


def test_render_portrait_rejects_invalid_blur_strength():
    rgb, depth, _ = make_synthetic_portrait()

    with pytest.raises(ValueError, match="strength"):
        render_portrait(rgb, depth, (48, 48), strength=1.5)
