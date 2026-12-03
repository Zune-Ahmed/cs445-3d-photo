import cv2
import json
import numpy as np
import pytest

from src import depth as depth_module
from src.portrait import render_depth_aware_portrait, render_portrait
import src.run_portrait_cp2 as cp2_module
from src.run_portrait_cp2 import generate_cp2_results
from src.segmentation import make_subject_alpha, validate_grabcut_rect
import scripts.eval_cp5_portrait as cp5_portrait


def make_synthetic_portrait(size=96):
    y, x = np.indices((size, size))
    background = ((x + y) % 2 * 180 + 35).astype(np.uint8)
    rgb = np.stack(
        (background, np.full_like(background, 90), 255 - background),
        axis=2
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


def test_make_subject_alpha_includes_depths_above_and_below_focus():
    rgb = np.zeros((9, 9, 3), dtype=np.uint8)
    depth = np.full((9, 9), 0.1, dtype=np.float32)
    depth[4, 2:7] = [0.42, 0.46, 0.5, 0.54, 0.58]
    depth[1, 1] = 0.5

    alpha = make_subject_alpha(
        rgb,
        depth,
        (4, 4),
        depth_tolerance=0.11
    )

    expected = np.zeros((9, 9), dtype=np.float32)
    expected[4, 2:7] = 1.0
    np.testing.assert_array_equal(alpha, expected)


def test_grabcut_refines_the_focus_depth_mask():
    rgb, depth, subject = make_synthetic_portrait()

    alpha = make_subject_alpha(rgb, depth, (48, 48), use_grabcut=True)

    assert alpha[48, 48] == 1.0
    assert alpha[4, 4] == 0.0
    assert np.all((alpha == 0.0) | (alpha == 1.0))
    assert cv2.countNonZero(alpha.astype(np.uint8)) > 0


def test_grabcut_combines_depth_mask_with_rectangle_constraint():
    rgb, depth, _ = make_synthetic_portrait()
    rectangle = (20, 20, 56, 56)

    alpha = make_subject_alpha(
        rgb,
        depth,
        (48, 48),
        use_grabcut=True,
        grabcut_rect=rectangle
    )

    x, y, width, height = rectangle
    outside_rectangle = np.ones(alpha.shape, dtype=bool)
    outside_rectangle[y : y + height, x : x + width] = False
    assert alpha[48, 48] == 1.0
    assert np.all(alpha[outside_rectangle] == 0.0)


def test_grabcut_rectangle_is_clipped_to_image_bounds():
    assert validate_grabcut_rect((-10, -5, 120, 110), (96, 96)) == (0, 0, 96, 96)


def test_grabcut_rectangle_can_reach_image_borders():
    rgb, depth, _ = make_synthetic_portrait()

    alpha = make_subject_alpha(
        rgb,
        depth,
        (48, 48),
        use_grabcut=True,
        grabcut_rect=(0, 0, 96, 96)
    )

    assert alpha.shape == depth.shape
    assert alpha[48, 48] == 1.0


def test_grabcut_discards_foreground_islands_disconnected_from_focus(monkeypatch):
    rgb, depth, _ = make_synthetic_portrait()

    def add_island(rgb, mask, rect, background_model, foreground_model, iterations, mode):
        mask[2, 2] = cv2.GC_FGD

    monkeypatch.setattr(cv2, "grabCut", add_island)
    alpha = make_subject_alpha(rgb, depth, (48, 48), use_grabcut=True)

    assert alpha[48, 48] == 1.0
    assert alpha[2, 2] == 0.0


def test_grabcut_can_make_a_mask_without_a_depth_map():
    rgb, _, subject = make_synthetic_portrait()

    alpha = make_subject_alpha(
        rgb,
        None,
        (48, 48),
        use_grabcut=True,
        grabcut_rect=(20, 20, 56, 56)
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
            grabcut_rect=(5, 5, 20, 20)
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


def test_portrait_baseline_can_reuse_a_mask_without_depth():
    rgb, _, subject = make_synthetic_portrait()
    alpha = subject.astype(np.float32)

    result = render_portrait(
        rgb,
        depth=None,
        focus_xy=(48, 48),
        strength=0.5,
        alpha=alpha
    )

    np.testing.assert_array_equal(result[subject], rgb[subject])


def test_make_subject_alpha_rejects_mismatched_depth_shape():
    rgb, depth, _ = make_synthetic_portrait()

    with pytest.raises(ValueError, match="same height and width"):
        make_subject_alpha(rgb, depth[:-1], (48, 48))


def test_render_portrait_rejects_invalid_blur_strength():
    rgb, depth, _ = make_synthetic_portrait()

    with pytest.raises(ValueError, match="strength"):
        render_portrait(rgb, depth, (48, 48), strength=1.5)


def make_depth_aware_scene(size=256):
    y, x = np.indices((size, size))
    checker = ((x // 4 + y // 4) % 2 * 170 + 40).astype(np.uint8)
    rgb = np.stack(
        (checker, np.roll(checker, 2, axis=0), np.roll(checker, 2, axis=1)),
        axis=2
    )

    center = size // 2
    subject = (x - center) ** 2 + (y - center) ** 2 <= (size // 9) ** 2
    alpha = subject.astype(np.float32)
    depth = np.full((size, size), 0.2, dtype=np.float32)
    depth[70:186, 70:96] = 0.7
    depth[subject] = 0.8
    return rgb, depth, alpha, subject


def test_depth_aware_portrait_blurs_far_depth_more_than_near_depth():
    rgb, depth, alpha, subject = make_depth_aware_scene()

    result = render_depth_aware_portrait(
        rgb,
        depth,
        (128, 128),
        strength=1.0,
        alpha=alpha
    )

    near_region = result[100:156, 74:92].astype(np.float32)
    far_region = result[100:156, 12:52].astype(np.float32)
    near_variance = np.var(near_region)
    far_variance = np.var(far_region)

    assert result.shape == rgb.shape
    assert result.dtype == np.uint8
    subject_core = cv2.erode(
        subject.astype(np.uint8),
        np.ones((9, 9), dtype=np.uint8),
    ).astype(bool)
    np.testing.assert_array_equal(result[subject_core], rgb[subject_core])
    assert far_variance < near_variance


def test_depth_aware_portrait_focus_point_controls_which_depth_stays_sharp():
    size = 256
    y, x = np.indices((size, size))
    checker = ((x // 4 + y // 4) % 2 * 180 + 35).astype(np.uint8)
    rgb = np.repeat(checker[:, :, np.newaxis], 3, axis=2)
    depth = np.full((size, size), 0.2, dtype=np.float32)
    depth[:, size // 2 :] = 0.8
    alpha = np.zeros((size, size), dtype=np.float32)

    left_focus_result = render_depth_aware_portrait(
        rgb, depth, (48, 128), strength=1.0, alpha=alpha
    )
    right_focus_result = render_depth_aware_portrait(
        rgb, depth, (208, 128), strength=1.0, alpha=alpha
    )
    left_region = (slice(64, 192), slice(16, 96))
    right_region = (slice(64, 192), slice(160, 240))

    left_focus_variance = np.var(
        left_focus_result[left_region].astype(np.float32)
    )
    left_far_variance = np.var(
        left_focus_result[right_region].astype(np.float32)
    )
    right_focus_variance = np.var(
        right_focus_result[right_region].astype(np.float32)
    )
    right_far_variance = np.var(
        right_focus_result[left_region].astype(np.float32)
    )

    assert left_focus_variance > left_far_variance
    assert right_focus_variance > right_far_variance


def test_depth_aware_portrait_prevents_subject_color_bleeding_into_background():
    _, depth, alpha, subject = make_depth_aware_scene()
    rgb_a = np.full((256, 256, 3), (40, 100, 180), dtype=np.uint8)
    rgb_b = rgb_a.copy()
    rgb_a[subject] = (255, 0, 0)
    rgb_b[subject] = (0, 255, 0)
    focus = (128, 128)

    result_a = render_depth_aware_portrait(
        rgb_a, depth, focus, strength=1.0, alpha=alpha
    )
    result_b = render_depth_aware_portrait(
        rgb_b, depth, focus, strength=1.0, alpha=alpha
    )

    edge_sigma = min(2.0, max(0.7, 256 / 600.0))
    soft_alpha = cv2.GaussianBlur(alpha, (0, 0), edge_sigma)
    background = soft_alpha <= 0.01
    color_difference = np.max(
        np.abs(result_a.astype(np.int16) - result_b.astype(np.int16)),
        axis=2,
    )

    assert np.max(color_difference[background]) <= 3


def test_depth_aware_portrait_strengths_increase_background_blur():
    rgb, depth, alpha, _ = make_depth_aware_scene()
    far_region = (slice(100, 156), slice(12, 52))
    variances = []

    for strength in (0.35, 0.65, 1.0):
        result = render_depth_aware_portrait(
            rgb,
            depth,
            (128, 128),
            strength=strength,
            alpha=alpha
        )
        variances.append(np.var(result[far_region].astype(np.float32)))

    assert variances[0] > variances[1] > variances[2]


def test_depth_aware_portrait_softens_blur_transition_at_depth_boundary():
    size = 256
    _, x = np.indices((size, size))
    pattern = ((x // 8 % 2) * 200 + 20).astype(np.uint8)
    rgb = np.repeat(pattern[:, :, np.newaxis], 3, axis=2)
    depth = np.full((size, size), 0.2, dtype=np.float32)
    depth[: size // 2] = 0.8
    alpha = np.zeros((size, size), dtype=np.float32)

    result = render_depth_aware_portrait(
        rgb,
        depth,
        (size // 4, size // 4),
        strength=1.0,
        alpha=alpha
    )
    transition_variances = [
        np.var(result[row].astype(np.float32))
        for row in (126, 128, 130, 132)
    ]

    assert transition_variances[0] > transition_variances[1]
    assert transition_variances[1] > transition_variances[2]
    assert transition_variances[2] > transition_variances[3]


def test_depth_aware_portrait_handles_more_than_four_blur_levels():
    height, width = 4, 2501
    rgb = np.full((height, width, 3), 128, dtype=np.uint8)
    depth = np.full((height, width), 0.5, dtype=np.float32)
    depth[:, width // 2 :] = 0.0
    alpha = np.zeros((height, width), dtype=np.float32)

    result = render_depth_aware_portrait(
        rgb,
        depth,
        (0, 0),
        strength=1.0,
        alpha=alpha
    )

    np.testing.assert_array_equal(result[:, width // 2 :], rgb[:, width // 2 :])


def test_depth_aware_portrait_rejects_invalid_alpha_shape():
    rgb, depth, _, _ = make_depth_aware_scene()

    with pytest.raises(ValueError, match="same height and width"):
        render_depth_aware_portrait(
            rgb,
            depth,
            (128, 128),
            strength=0.5,
            alpha=np.zeros((32, 32), dtype=np.float32)
        )


def test_cp2_runner_saves_comparisons_and_reuses_cached_depth(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    image_path = input_dir / "portrait.png"

    rgb, _, _, _ = make_depth_aware_scene(size=80)
    assert cv2.imwrite(
        str(image_path),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )

    config_path = tmp_path / "points.json"
    config_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "input": "input/portrait.png",
                        "focus_xy": [40, 40],
                        "grabcut_rect": [10, 10, 60, 60]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    depth = np.full((80, 80), 0.2, dtype=np.float32)
    depth[25:56, 25:56] = 0.8
    depth_calls = []

    def fake_estimate_depth(image, photo_path=None, cache_dir=None):
        depth_calls.append((image.shape, photo_path, cache_dir))
        source = "cache" if cache_dir else "model"
        return depth.copy(), {"raw": {"source": source}}

    monkeypatch.setattr(depth_module, "estimate_depth", fake_estimate_depth)
    mask_depths = []
    original_make_subject_alpha = cp2_module.make_subject_alpha

    def track_mask_depth(image, depth, **kwargs):
        mask_depths.append(depth)
        mask_rectangles.append(kwargs["grabcut_rect"])
        return original_make_subject_alpha(image, depth, **kwargs)

    mask_rectangles = []
    monkeypatch.setattr(cp2_module, "make_subject_alpha", track_mask_depth)

    output_dir = tmp_path / "results"
    generate_cp2_results(config_path, output_dir, max_size=80)
    generate_cp2_results(config_path, output_dir, max_size=80)

    expected_outputs = (
        "portrait_depth.png",
        "portrait_depth.npy",
        "portrait_depth_info.json",
        "portrait_alpha_before_grabcut.png",
        "portrait_alpha.png",
        "portrait_baseline.png",
        "portrait_depth_aware_low.png",
        "portrait_depth_aware_medium.png",
        "portrait_depth_aware_high.png",
        "portrait_comparison.png",
    )
    for relative_path in expected_outputs:
        assert (output_dir / relative_path).is_file()
    assert len(depth_calls) == 2
    assert all(call[1] == str(image_path) for call in depth_calls)
    assert all(call[2] == "data/depth" for call in depth_calls)
    np.testing.assert_array_equal(np.load(output_dir / "portrait_depth.npy"), depth)
    assert json.loads(
        (output_dir / "portrait_depth_info.json").read_text(encoding="utf-8")
    ) == {"raw": {"source": "cache"}}
    assert len(mask_depths) == 2
    assert all(mask is not None for mask in mask_depths)

    generate_cp2_results(config_path, output_dir, max_size=80, recompute_depth=True)
    assert depth_calls[-1][1:] == (None, None)

    config_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "input": "input/portrait.png",
                        "focus_xy": [40, 40]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    generate_cp2_results(config_path, output_dir, max_size=80)
    assert mask_rectangles[:-1] == [(10, 10, 60, 60)] * 3
    assert mask_rectangles[-1] is None


def test_cp5_comparison_sheets_have_expected_layout():
    rgb, depth, alpha, _ = make_depth_aware_scene(size=128)
    baseline = render_portrait(rgb, depth, (64, 64), 0.35, alpha=alpha)
    depth_low = render_depth_aware_portrait(
        rgb, depth, (64, 64), 0.35, alpha
    )
    depth_high = render_depth_aware_portrait(
        rgb, depth, (64, 64), 1.0, alpha
    )

    comparison = cp5_portrait.make_comparison(
        rgb, alpha, depth, baseline, baseline, depth_low, depth_high
    )
    zoom = cp5_portrait.make_zoom_comparison(
        rgb,
        baseline,
        depth_high,
        (64, 64),
        zoom_rect=(20, 20, 88, 88),
    )

    assert comparison.shape == (394, 2100, 3)
    assert zoom.shape == (294, 1080, 3)
    assert comparison.dtype == np.uint8
    assert zoom.dtype == np.uint8


def test_cp5_runner_writes_each_labeled_zoom_box(tmp_path, monkeypatch):
    input_dir = tmp_path / "data" / "input"
    input_dir.mkdir(parents=True)
    rgb, depth, alpha, _ = make_depth_aware_scene(size=96)
    for name in ("segmentation_1", "segmentation_2"):
        assert cv2.imwrite(
            str(input_dir / f"{name}.png"),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        )

    config_path = tmp_path / "data" / "points.json"
    config_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "input": "input/segmentation_1.png",
                        "focus_xy": [48, 48],
                        "zoom_boxes": [
                            {
                                "hat": [8, 8, 40, 40],
                                "hair_strands": [30, 30, 24, 20],
                            }
                        ],
                    },
                    {
                        "input": "input/segmentation_2.png",
                        "focus_xy": [48, 48],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cp5_portrait.depth_module,
        "estimate_depth",
        lambda image, photo_path=None, cache_dir=None: (
            cv2.resize(depth, (image.shape[1], image.shape[0])),
            {"source": "test"},
        ),
    )
    monkeypatch.setattr(
        cp5_portrait,
        "make_subject_alpha",
        lambda image, depth, focus, **kwargs: cv2.resize(
            alpha, (image.shape[1], image.shape[0])
        ),
    )

    figures_dir = tmp_path / "figures"
    cp5_portrait.generate_cp5_portrait_results(
        config_path,
        tmp_path / "outputs",
        figures_dir,
        max_size=80,
    )

    assert (figures_dir / "segmentation_1_zoom_01_hat.png").is_file()
    assert (figures_dir / "segmentation_1_zoom_02_hair_strands.png").is_file()
    assert (figures_dir / "segmentation_2_zoom_01_focus_area.png").is_file()
