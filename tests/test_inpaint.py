import numpy as np
import pytest

from src.inpaint import (clean_hole_mask, detect_holes, fill_holes, fill_propagate,
                         hole_stats, make_synthetic_disocclusion)

METHODS = ["propagate", "telea", "ns"]


def gradient_image(h=120, w=200):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx * 255 // (w - 1), yy * 255 // (h - 1), np.full_like(xx, 128)], -1).astype(np.uint8)


def random_case(seed=0, h=64, w=80, frac=0.1):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = rng.random((h, w)) < frac
    return img, mask


@pytest.mark.parametrize("method", METHODS)
def test_outside_mask_unchanged(method):
    img, mask = random_case()
    out = fill_holes(img, mask, method=method)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[~mask], img[~mask])


@pytest.mark.parametrize("method", METHODS)
def test_no_undefined_pixels(method):
    img = np.full((60, 90, 3), 200, np.uint8)
    mask = np.zeros((60, 90), bool)
    mask[20:40, 30:55] = True
    mask[5, 5] = True
    img[mask] = 0
    out = fill_holes(img, mask, method=method)
    assert out[mask].min() > 150


@pytest.mark.parametrize("gap", [10, 20, 30])
@pytest.mark.parametrize("method", METHODS)
def test_synthetic_gap_filled(gap, method):
    gt = gradient_image()
    mask = np.zeros(gt.shape[:2], bool)
    mask[:, 90:90 + gap] = True
    warped = gt.copy()
    warped[mask] = 0
    out = fill_holes(warped, mask, method=method)
    assert np.array_equal(out[~mask], gt[~mask])
    err = np.abs(out.astype(int) - gt.astype(int))[mask].mean()
    assert err < 12, f"{method} gap={gap}: mean abs error {err:.1f}"


def test_no_holes_returns_copy():
    img, _ = random_case()
    out = fill_holes(img, np.zeros(img.shape[:2], bool))
    assert np.array_equal(out, img) and out is not img


def test_background_first_hook():
    img, mask = random_case(seed=1)
    bg = np.full_like(img, 77)
    out = fill_holes(img, mask, background_rgb=bg)
    assert (out[mask] == 77).all()
    assert np.array_equal(out[~mask], img[~mask])


def test_input_validation():
    img, mask = random_case()
    with pytest.raises(ValueError):
        fill_holes(img.astype(np.float32), mask)
    with pytest.raises(ValueError):
        fill_holes(img, mask.astype(np.uint8))
    with pytest.raises(ValueError):
        fill_holes(img, mask[:-1])
    with pytest.raises(ValueError):
        fill_holes(img, np.ones(img.shape[:2], bool))
    with pytest.raises(ValueError):
        fill_holes(img, mask, method="propagate_depth")


def test_detect_holes_sources():
    warped = np.zeros((10, 12, 3), np.float32)
    warped[2, 3] = np.nan
    assert detect_holes(warped).sum() == 1

    cov = np.ones((10, 12))
    cov[4:6, 4:6] = 0
    assert detect_holes(np.zeros((10, 12, 3), np.uint8), coverage=cov).sum() == 4

    img = np.full((10, 12, 3), 50, np.uint8)
    img[0, 0] = (255, 0, 255)
    assert detect_holes(img, sentinel=(255, 0, 255)).sum() == 1


def test_detect_holes_refuses_black_guess():
    with pytest.raises(ValueError):
        detect_holes(np.zeros((5, 5, 3), np.uint8))


def test_clean_mask_is_superset():
    _, mask = random_case(frac=0.05)
    assert (clean_hole_mask(mask) | mask).sum() == clean_hole_mask(mask).sum()


def test_clean_absorbs_stray_splats_and_grows():
    mask = np.zeros((40, 60), bool)
    mask[10:30, 20:40] = True
    mask[15, 25] = False
    mask[20:22, 30:32] = False
    out = clean_hole_mask(mask, grow=1)
    assert out[15, 25] and out[20:22, 30:32].all()
    assert out[9, 20] and out[30, 39]
    assert not out[5, 5]


def test_clean_without_grow_keeps_clean_rectangle():
    mask = np.zeros((40, 60), bool)
    mask[10:30, 20:40] = True
    assert np.array_equal(clean_hole_mask(mask, grow=0), mask)


def test_depth_aware_fill_prefers_background():
    h, w = 40, 60
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :25] = (230, 120, 40)
    img[:, 35:] = (40, 80, 200)
    depth = np.zeros((h, w), np.float32)
    depth[:, :25] = 0.9
    depth[:, 35:] = 0.1
    mask = np.zeros((h, w), bool)
    mask[:, 25:35] = True

    plain = fill_propagate(img, mask)
    aware = fill_propagate(img, mask, depth=depth)
    bg = np.array([40, 80, 200])
    d_plain = np.abs(plain[mask].astype(int) - bg).mean()
    d_aware = np.abs(aware[mask].astype(int) - bg).mean()
    assert d_aware < 5 < d_plain


def test_hole_stats_border_vs_interior():
    mask = np.zeros((50, 50), bool)
    mask[:, :4] = True
    mask[20:25, 20:30] = True
    s = hole_stats(mask)
    assert s["components"] == 2
    assert s["border_px"] == 200 and s["interior_px"] == 50
    assert s["pixels"] == 250


def test_synthetic_scene_shapes_and_band():
    s = make_synthetic_disocclusion(fg_shift=28, bg_shift=6, artifacts=False)
    h, w = s["original"].shape[:2]
    for k in ("warped", "ground_truth"):
        assert s[k].shape == (h, w, 3) and s[k].dtype == np.uint8
    assert s["hole_mask"].dtype == bool and s["warped_depth"].dtype == np.float32
    row = h // 2 + 20
    interior = s["hole_mask"][row, 10:]
    assert interior.sum() == 22
    assert s["hole_mask"][:, :6].all() and not s["hole_mask"][:, 6:8].all()


def test_cleanup_improves_synthetic_fill():
    s = make_synthetic_disocclusion(artifacts=True)
    clean = clean_hole_mask(s["hole_mask"])
    gt = s["ground_truth"].astype(int)
    raw_fill = fill_holes(s["warped"], s["hole_mask"])
    clean_fill = fill_holes(s["warped"], clean)
    err_raw = np.abs(raw_fill.astype(int) - gt)[clean].mean()
    err_clean = np.abs(clean_fill.astype(int) - gt)[clean].mean()
    assert err_clean < 0.6 * err_raw


from src.inpaint import (make_background_plate, out_of_frame_mask, render_background_view,
                         split_holes)
from src.parallax import render_parallax_frame


def two_plane_scene(h=60, w=90):
    yy, xx = np.mgrid[0:h, 0:w]
    background = np.stack([xx * 255 // (w - 1), yy * 255 // (h - 1), np.full_like(xx, 90)], -1).astype(np.uint8)
    fg = np.zeros((h, w), bool)
    fg[15:45, 35:55] = True
    rgb = background.copy()
    rgb[fg] = (240, 120, 40)
    depth = np.where(fg, 0.9, 0.2).astype(np.float32)
    return rgb, background, depth, fg


@pytest.mark.parametrize("shift", [(10, 0), (-10, 0), (0, 8), (0, -8), (10.5, 0), (-7.25, 0),
                                   (0, 6.5), (3.3, -4.7), (-8.9, 2.2)])
@pytest.mark.parametrize("dval", [0.5, 0.37, 0.81])
def test_out_of_frame_strip_matches_constant_depth_warp(shift, dval):
    h, w = 40, 60
    depth = np.full((h, w), dval, np.float32)
    rgb = np.full((h, w, 3), 128, np.uint8)
    _, holes = render_parallax_frame(rgb, depth, np.zeros((h, w), np.float32), shift)
    assert np.array_equal(out_of_frame_mask(depth, shift, margin=0), holes)


def test_out_of_frame_empty_for_zero_shift_or_far_edges():
    depth = np.zeros((20, 30), np.float32)
    assert not out_of_frame_mask(depth, (12, 5)).any()
    assert not out_of_frame_mask(np.full((20, 30), 0.7, np.float32), (0, 0)).any()


def test_split_holes_separates_edge_strip_from_disocclusion():
    rgb, _, depth, fg = two_plane_scene()
    shift = (20, 0)
    _, holes = render_parallax_frame(rgb, depth, fg.astype(np.float32), shift)
    dis, outside = split_holes(holes, depth, shift)
    assert np.array_equal(dis | outside, holes) and not (dis & outside).any()
    assert outside[:, :4].all() and not outside[:, 10:].any()
    assert dis[15:45, 39:53].all() and not dis[:, :39].any() and not dis[:, 53:].any()


def test_background_plate_removes_subject_and_keeps_rest():
    rgb, background, depth, fg = two_plane_scene()
    plate, plate_depth, region = make_background_plate(rgb, depth, fg, dilate_px=2)
    assert region[fg].all() and region.sum() > fg.sum()
    assert np.array_equal(plate[~region], rgb[~region])
    assert np.abs(plate[fg].astype(int) - background[fg].astype(int)).mean() < 25
    assert np.allclose(plate_depth[fg], 0.2, atol=0.01)
    assert np.array_equal(plate_depth[~region], depth[~region])


def test_background_first_fill_beats_fill_after_warp():
    rgb, background, depth, fg = two_plane_scene()
    shift = (20, 0)
    warped, holes = render_parallax_frame(rgb, depth, fg.astype(np.float32), shift)
    truth, _ = render_parallax_frame(background, np.full_like(depth, 0.2), np.zeros_like(depth), shift)
    dis, _ = split_holes(holes, depth, shift)

    plate, plate_depth, _ = make_background_plate(rgb, depth, fg, dilate_px=2)
    view = render_background_view(plate, plate_depth, shift)
    first = fill_holes(warped, holes, background_rgb=view)
    after = fill_holes(warped, holes)

    err_first = np.abs(first.astype(int) - truth.astype(int))[dis].mean()
    err_after = np.abs(after.astype(int) - truth.astype(int))[dis].mean()
    assert err_first < 0.5 * err_after
    assert not ((first == 0).all(-1) & holes).any()


def test_background_view_has_no_holes():
    rgb, _, depth, fg = two_plane_scene()
    plate, plate_depth, _ = make_background_plate(rgb, depth, fg)
    view = render_background_view(plate, plate_depth, (15, 0))
    assert view.shape == rgb.shape and view.dtype == np.uint8
    assert not (view == 0).all(-1).any()


from src.inpaint import fill_frame


def test_fill_frame_methods_and_stats():
    rgb, _, depth, fg = two_plane_scene()
    shift = (20.5, 0)
    warped, holes = render_parallax_frame(rgb, depth, fg.astype(np.float32), shift)
    plate, plate_depth, _ = make_background_plate(rgb, depth, fg)
    view = render_background_view(plate, plate_depth, shift)
    for method in ("telea", "ns", "propagate", "plate"):
        out, info = fill_frame(warped, holes, depth, shift, method=method, background_rgb=view, cleanup=False)
        assert out.shape == rgb.shape and out.dtype == np.uint8
        assert np.array_equal(out[~holes], warped[~holes])
        assert info["hole_px"] == info["filled_px"] == int(holes.sum())
        assert info["disocclusion_px"] + info["out_of_frame_px"] == info["filled_px"]
        assert info["disocclusion_px"] > 0 and info["out_of_frame_px"] > 0


def test_fill_frame_cleanup_and_errors():
    rgb, _, depth, fg = two_plane_scene()
    shift = (20, 0)
    warped, holes = render_parallax_frame(rgb, depth, fg.astype(np.float32), shift)
    _, info = fill_frame(warped, holes, depth, shift, method="propagate")
    assert info["filled_px"] > info["hole_px"]
    _, info = fill_frame(warped, holes, depth, shift, method="propagate", cleanup=True, grow=0)
    assert info["filled_px"] >= info["hole_px"]
    with pytest.raises(ValueError):
        fill_frame(warped, holes, depth, shift, method="plate")
    with pytest.raises(ValueError):
        fill_frame(warped, holes, depth, shift, method="propagate_depth")
    with pytest.raises(ValueError):
        fill_frame(warped, holes, depth, shift, method="magic")


def test_background_view_fallback_options():
    rgb, _, depth, fg = two_plane_scene()
    plate, plate_depth, _ = make_background_plate(rgb, depth, fg)
    for fb in ("telea", "propagate"):
        view = render_background_view(plate, plate_depth, (15.5, 0), fallback=fb)
        assert view.shape == rgb.shape and not (view == 0).all(-1).any()
    with pytest.raises(ValueError):
        render_background_view(plate, plate_depth, (15.5, 0), fallback="magic")
