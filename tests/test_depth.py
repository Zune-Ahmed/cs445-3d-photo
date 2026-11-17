"""
Tests for src/depth.py (Akshar).

Run from the repo root:
    python -m pytest tests/test_depth.py -v

CP2 added tests for the guided filter, the smaller default radius, the edge
alignment score, the quick depth mask, the near/far calibration pair (with and
without headroom), clipping, narrow depth ranges, and redoing results from
saved model output (no model needed).

Almost every test swaps the real model for a small fake one, so they run in a
couple of seconds with no torch, no GPU and no downloads. The last test runs
the real Depth Anything model on our photos; it is skipped unless you set
RUN_DEPTH_MODEL_TESTS=1 and data/labels/near_far_points.json exists.
"""

import json
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import depth as D


# ---------------------------------------------------------------- fake scene + fake model

def make_scene(h=240, w=320):
    """A red disk (near) in front of a textured blue-green background (far).

    Returns rgb (uint8), the true depth (1 on the disk, 0.2 elsewhere) and
    the disk mask.
    """
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:h, 0:w]
    disk = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= (min(h, w) // 4) ** 2
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[:, :, 1] = 0.45 + 0.1 * np.sin(xx / 5.0)
    rgb[:, :, 2] = 0.55
    rgb[disk] = [0.85, 0.15, 0.1]
    rgb = rgb + rng.normal(0, 0.02, rgb.shape)
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    true_depth = np.where(disk, 1.0, 0.2).astype(np.float32)
    return rgb, true_depth, disk


def fake_model_output(true_depth, shift=2, blur=2.0):
    """Roughly what the real model hands us after upsampling: soft edges that
    sit a couple of pixels off, a little noise, and an arbitrary scale where
    bigger means closer. (The model runs at about 518 px, so at our 640x480
    working size its edges are only a few pixels soft.)"""
    rng = np.random.default_rng(1)
    d = np.roll(true_depth, shift, axis=1)
    d = cv2.GaussianBlur(d, (0, 0), blur)
    d = d + rng.normal(0, 0.01, d.shape).astype(np.float32)
    return (3.0 * d + 5.0).astype(np.float32)


def use_fake_model(monkeypatch, raw):
    monkeypatch.setattr(D, "predict_raw", lambda rgb: raw.copy())


def band_around(mask, width=6):
    """Pixels within width of the mask boundary."""
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, k) - cv2.erode(m, k)) > 0


def shrink(mask, width=6):
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), k) > 0


# ---------------------------------------------------------------- predict_depth

def test_predict_depth_follows_the_shared_convention(monkeypatch):
    rgb, true_depth, disk = make_scene(97, 131)     # odd size on purpose
    use_fake_model(monkeypatch, fake_model_output(true_depth))
    depth = D.predict_depth(rgb)
    assert depth.shape == (97, 131)                 # same resolution as the input
    assert depth.dtype == np.float32
    assert np.all(np.isfinite(depth))               # no NaN / inf
    assert depth.min() >= 0.0 and depth.max() <= 1.0


def test_near_object_comes_out_ahead_of_the_background(monkeypatch):
    rgb, true_depth, disk = make_scene()
    use_fake_model(monkeypatch, fake_model_output(true_depth))
    depth = D.predict_depth(rgb)
    h, w = depth.shape
    assert D.near_is_ahead(depth, near_xy=(w // 2, h // 2), far_xy=(5, 5))
    assert depth[disk].mean() > depth[~disk].mean() + 0.5


def test_nan_or_inf_from_the_model_never_reaches_the_output(monkeypatch):
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    raw[0, :10] = np.nan
    raw[1, :10] = np.inf
    use_fake_model(monkeypatch, raw)
    depth = D.predict_depth(rgb)
    assert np.all(np.isfinite(depth))
    assert depth.min() >= 0.0 and depth.max() <= 1.0


# ---------------------------------------------------------------- normalization

def test_flat_prediction_gives_a_constant_map():
    depth = D.normalize_depth(np.full((20, 30), 7.0, np.float32))
    assert depth.dtype == np.float32
    assert np.allclose(depth, 0.5)


def test_percentiles_ignore_a_few_extreme_pixels():
    raw = np.linspace(0, 1, 100 * 100, dtype=np.float32).reshape(100, 100)
    raw[0, 0] = 1000.0    # one crazy pixel would squash a plain min/max stretch
    depth = D.normalize_depth(raw)
    assert depth.std() > 0.25


def test_points_are_x_column_y_row():
    depth = np.zeros((10, 20), np.float32)
    depth[2, 15] = 1.0                       # row 2, column 15
    assert D.sample_depth(depth, (15, 2), size=1) == 1.0
    with pytest.raises(ValueError):
        D.sample_depth(depth, (2, 15))       # y = 15 is outside a 10-row image


# ---------------------------------------------------------------- input / output checks

def test_check_rgb():
    good = np.zeros((4, 5, 3), np.uint8)
    assert D.check_rgb(good) is good
    from_float = D.check_rgb(np.ones((4, 5, 3), np.float32))
    assert from_float.dtype == np.uint8 and from_float.max() == 255
    with pytest.raises(ValueError):
        D.check_rgb(np.zeros((4, 5), np.uint8))        # grayscale
    with pytest.raises(ValueError):
        D.check_rgb(np.zeros((4, 5, 4), np.uint8))     # RGBA


def test_check_depth_catches_contract_breaks():
    D.check_depth(np.zeros((4, 5), np.float32), shape=(4, 5, 3))
    with pytest.raises(ValueError):
        D.check_depth(np.zeros((4, 5), np.float64))
    with pytest.raises(ValueError):
        D.check_depth(np.full((4, 5), 1.5, np.float32))
    with pytest.raises(ValueError):
        D.check_depth(np.zeros((4, 5), np.float32), shape=(5, 4, 3))


# ---------------------------------------------------------------- refine_depth (bilateral default, guided option)

@pytest.mark.parametrize("method", ["bilateral", "guided", "none"])
def test_refine_keeps_the_contract(method):
    rgb, true_depth, disk = make_scene(97, 131)
    depth = D.normalize_depth(fake_model_output(true_depth))
    out = D.refine_depth(rgb, depth, method=method)
    D.check_depth(out, rgb.shape)


@pytest.mark.parametrize("method", ["bilateral", "guided"])
def test_refine_cleans_up_soft_edges(method):
    # 640x480 is the team's prototype size (guide section 0.2)
    rgb, true_depth, disk = make_scene(480, 640)
    depth = D.normalize_depth(fake_model_output(true_depth))
    target = D.normalize_depth(true_depth)       # true depth on the same 0-1 scale
    band = band_around(disk)
    before = np.abs(depth - target)[band].mean()
    after = np.abs(D.refine_depth(rgb, depth, method=method) - target)[band].mean()
    # CP2 default radius (short side / 80): about 20% less error on this extra-soft fake edge
    assert after < 0.9 * before
    # the CP1 radius (short side / 40) fixes more of it: about 42% less error
    cp1 = D.refine_depth(rgb, depth, method=method, radius=D.default_radius(rgb.shape, 40))
    assert np.abs(cp1 - target)[band].mean() < 0.75 * before


@pytest.mark.parametrize("method", ["bilateral", "guided"])
def test_refine_does_not_wash_out_the_object(method):
    rgb, true_depth, disk = make_scene()
    depth = D.normalize_depth(fake_model_output(true_depth))
    out = D.refine_depth(rgb, depth, method=method)
    assert out[shrink(disk)].mean() > 0.85
    assert out[shrink(~disk)].mean() < 0.15


def test_refine_none_returns_a_copy():
    rgb, true_depth, disk = make_scene()
    depth = D.normalize_depth(fake_model_output(true_depth))
    out = D.refine_depth(rgb, depth, method="none")
    assert np.array_equal(out, depth)
    assert out is not depth


def test_refine_rejects_an_unknown_method():
    rgb, true_depth, disk = make_scene()
    depth = D.normalize_depth(fake_model_output(true_depth))
    with pytest.raises(ValueError):
        D.refine_depth(rgb, depth, method="median")


def test_default_radius_grows_with_the_image():
    assert D.default_radius((480, 640)) == 6
    assert D.default_radius((720, 1280)) == 9
    assert D.default_radius((480, 640), 40) == 12     # the CP1 radius


# ---------------------------------------------------------------- CP2: edge alignment and masks

def test_edge_alignment_ranks_edges_sensibly():
    rgb, true_depth, disk = make_scene()
    perfect = D.normalize_depth(true_depth)
    soft = D.normalize_depth(fake_model_output(true_depth))
    shifted = D.normalize_depth(np.roll(true_depth, 4, axis=1))   # sharp but 4 px off
    assert D.edge_alignment(rgb, perfect) > 0.95
    assert D.edge_alignment(rgb, perfect) > D.edge_alignment(rgb, soft)
    assert D.edge_alignment(rgb, perfect) > D.edge_alignment(rgb, shifted)


def test_edge_alignment_prefers_refined_depth():
    rgb, true_depth, disk = make_scene(480, 640)
    depth = D.normalize_depth(fake_model_output(true_depth))
    for method in ["bilateral", "guided"]:
        refined = D.refine_depth(rgb, depth, method=method, radius=12)
        assert D.edge_alignment(rgb, refined) > D.edge_alignment(rgb, depth) + 0.05


def test_refinement_makes_a_cleaner_mask_on_a_clean_edge():
    rgb, true_depth, disk = make_scene(480, 640)
    depth = D.normalize_depth(fake_model_output(true_depth))
    level = D.mask_level(depth)      # no points, so Otsu

    def overlap(mask):
        return (mask & disk).sum() / float((mask | disk).sum())

    before = overlap(D.depth_mask(depth, level))
    after = overlap(D.depth_mask(D.refine_depth(rgb, depth), level))
    assert after > before


def test_mask_level_is_halfway_between_the_pair():
    depth = np.zeros((50, 50), np.float32)
    depth[20:30, 20:30] = 0.8
    assert abs(D.mask_level(depth, (25, 25), (5, 5)) - 0.4) < 1e-6


def test_mask_change_counts_kept_and_added():
    before = np.zeros((10, 10), bool)
    before[0:5] = True                  # 50 pixels
    after = np.zeros((10, 10), bool)
    after[0:4] = True                   # keeps 40 of them
    after[9] = True                     # and adds 10 new ones
    kept, added = D.mask_change(before, after)
    assert abs(kept - 0.8) < 1e-9
    assert abs(added - 0.2) < 1e-9


# ---------------------------------------------------------------- CP2: calibration, clipping, narrow range

def three_layers():
    """Raw output with a background, the subject we calibrate on, and something even nearer."""
    raw = np.full((120, 160), 1.0, np.float32)    # background
    raw[30:90, 40:100] = 2.0                       # subject
    raw[90:120, 120:160] = 4.0                     # nearer object in the corner
    return raw


def test_calibration_with_no_headroom_maps_near_to_1_and_far_to_0():
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    h, w = raw.shape
    near = (w // 2, h // 2)
    far = (5, 5)
    depth, info = D.normalize_with_info(raw, near_xy=near, far_xy=far, headroom=0.0)
    assert info["mode"] == "calibration"
    assert abs(D.sample_depth(depth, near) - 1.0) < 1e-6
    assert abs(D.sample_depth(depth, far) - 0.0) < 1e-6


def test_calibration_with_headroom_keeps_the_pair_far_apart():
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    h, w = raw.shape
    near = (w // 2, h // 2)
    far = (5, 5)
    depth, info = D.normalize_with_info(raw, near_xy=near, far_xy=far, headroom=0.1)
    assert info["mode"] == "calibration"
    gap = D.sample_depth(depth, near) - D.sample_depth(depth, far)
    assert gap >= 0.8 - 1e-6           # at most 0.1 is saved at each end
    assert info["clipped_far"] < 0.03 and info["clipped_near"] < 0.03


def test_calibration_does_not_blow_up_noise_on_flat_regions():
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    h, w = raw.shape
    pct = D.normalize_depth(raw)
    cal = D.normalize_depth(raw, near_xy=(w // 2, h // 2), far_xy=(5, 5))
    # the far point sits on the flat background; calibrating must not stretch
    # the background's noise much more than the percentile stretch does
    flat_part = shrink(~disk, 10)
    assert cal[flat_part].std() < 1.5 * pct[flat_part].std()


def test_headroom_keeps_nearer_things_in_order_instead_of_clipping_them():
    raw = three_layers()
    near = (70, 60)       # on the subject
    far = (10, 10)        # on the background
    flat, flat_info = D.normalize_with_info(raw, near_xy=near, far_xy=far, headroom=0.0)
    kept, kept_info = D.normalize_with_info(raw, near_xy=near, far_xy=far, headroom=0.1)
    # with no headroom the nearer object gets clipped to the same depth as the subject
    assert flat[100, 140] == flat[60, 70]
    assert flat_info["clipped_near"] > 0.05
    # with headroom it stays in front, and the subject is still well ahead of the background
    assert kept[100, 140] > kept[60, 70]
    assert kept[60, 70] - kept[10, 10] > 0.8
    assert kept_info["clipped_near"] < 0.01


def test_calibration_turns_a_backwards_map_around(monkeypatch):
    rgb, true_depth, disk = make_scene()
    # pretend the model used the opposite convention (bigger = farther)
    use_fake_model(monkeypatch, -fake_model_output(true_depth))
    h, w = rgb.shape[:2]
    center = (w // 2, h // 2)
    corner = (5, 5)
    assert not D.near_is_ahead(D.predict_depth(rgb), center, corner)
    fixed = D.predict_depth(rgb, near_xy=center, far_xy=corner)
    assert D.near_is_ahead(fixed, center, corner)
    depth, info = D.normalize_with_info(-fake_model_output(true_depth), near_xy=center, far_xy=corner)
    assert info["flipped"]


def test_a_useless_calibration_pair_falls_back_to_percentiles():
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    # both points on the background: only noise apart
    same, info = D.normalize_with_info(raw, near_xy=(10, 10), far_xy=(20, 12))
    assert info["mode"] == "percentile"
    assert np.array_equal(same, D.normalize_depth(raw))


def test_percentile_stretch_only_clips_a_few_percent():
    raw = np.random.default_rng(3).random((200, 200)).astype(np.float32)
    depth, info = D.normalize_with_info(raw)
    assert info["clipped_far"] <= 0.021 and info["clipped_near"] <= 0.021


def test_narrow_depth_range_still_uses_the_full_range():
    rgb, true_depth, disk = make_scene()
    # everything sits in a thin slice of the model's range, plus one very near speck
    raw = 5.0 + 0.02 * fake_model_output(true_depth)
    raw[0, 0] = 50.0
    minmax = D.raw_to_unit(raw)
    pct = D.normalize_depth(raw)
    minmax_gap = minmax[disk].mean() - minmax[~disk].mean()
    pct_gap = pct[disk].mean() - pct[~disk].mean()
    assert minmax_gap < 0.05      # plain min/max: the speck squashes everything flat
    assert pct_gap > 0.8          # percentiles: object and background stay far apart


# ---------------------------------------------------------------- CP2: reusing saved model output

def test_cached_raw_round_trip(tmp_path):
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    folder = str(tmp_path)
    cv2.imwrite(os.path.join(folder, "scene_depth_raw16.png"), D.raw_to_uint16(raw))
    back, path = D.load_cached_raw(folder, "scene", rgb.shape)
    assert back.shape == raw.shape
    assert path.endswith("scene_depth_raw16.png")
    # normalization doesn't care about the scale, so the result should match
    assert np.abs(D.normalize_depth(back) - D.normalize_depth(raw)).max() < 0.01


def test_cached_raw_finds_8_bit_files_and_resizes(tmp_path):
    rgb, true_depth, disk = make_scene()
    raw = fake_model_output(true_depth)
    os.makedirs(os.path.join(str(tmp_path), "scene"))
    cv2.imwrite(os.path.join(str(tmp_path), "scene", "depth_raw.png"), D.depth_to_gray(D.raw_to_unit(raw)))
    back, path = D.load_cached_raw(str(tmp_path), "scene", (120, 160, 3))
    assert back.shape == (120, 160)
    with pytest.raises(FileNotFoundError):
        D.load_cached_raw(str(tmp_path), "missing", (120, 160, 3))


def write_cli_inputs(folder):
    rgb, true_depth, disk = make_scene()
    photo = os.path.join(folder, "scene.jpg")
    cv2.imwrite(photo, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(folder, "scene_depth_raw16.png"), D.raw_to_uint16(fake_model_output(true_depth)))
    labels = os.path.join(folder, "labels.json")
    with open(labels, "w") as f:
        json.dump({"scene.jpg": [{"near": [160, 120], "far": [5, 5], "note": "disk vs corner"}]}, f)
    zooms = os.path.join(folder, "zooms.json")
    with open(zooms, "w") as f:
        json.dump({"scene.jpg": [{"box": [100, 60, 220, 180], "label": "disk edge"}]}, f)
    return photo, labels, zooms


def test_command_line_runs_from_saved_raw(tmp_path):
    folder = str(tmp_path)
    photo, labels, zooms = write_cli_inputs(folder)
    out = os.path.join(folder, "out")
    D.main(["--input", photo, "--out", out, "--raw-from", folder, "--labels", labels, "--zooms", zooms])
    for name in ["depth_raw.png", "depth_raw16.png", "depth_normalized.png", "depth.png", "depth.npy",
                 "depth_comparison.png", "depth_normalization.png", "depth_mask.png", "depth_meta.json"]:
        assert os.path.exists(os.path.join(out, "scene", name)), name
    with open(os.path.join(out, "scene", "depth_meta.json")) as f:
        meta = json.load(f)
    assert meta["normalization"]["mode"] == "percentile"
    assert meta["refinement"]["saved_method"] == "bilateral"
    assert meta["near_far_checks"][0]["refined_ok"]
    assert len(meta["zooms"]) == 1
    assert 0.0 < meta["mask"]["level"] < 1.0


def test_command_line_calibrate_uses_the_first_pair(tmp_path):
    folder = str(tmp_path)
    photo, labels, zooms = write_cli_inputs(folder)
    out = os.path.join(folder, "out")
    D.main(["--input", photo, "--out", out, "--raw-from", folder, "--labels", labels, "--calibrate"])
    with open(os.path.join(out, "scene", "depth_meta.json")) as f:
        meta = json.load(f)
    assert meta["normalization"]["mode"] == "calibration"
    assert meta["near_far_checks"][0]["gap_normalized"] > 0.79


# ---------------------------------------------------------------- files

def test_save_and_load_depth(tmp_path):
    depth = np.random.default_rng(2).random((12, 9)).astype(np.float32)
    path = os.path.join(str(tmp_path), "depth.npy")
    D.save_depth(depth, path)
    back = D.load_depth(path)
    assert back.dtype == np.float32
    assert np.array_equal(back, depth)


# ---------------------------------------------------------------- real model (opt-in)

@pytest.mark.skipif(os.environ.get("RUN_DEPTH_MODEL_TESTS") != "1",
                    reason="runs the real model; set RUN_DEPTH_MODEL_TESTS=1")
def test_real_model_puts_hand_picked_near_points_ahead():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    labels_path = os.path.join(ROOT, "data", "labels", "near_far_points.json")
    if not os.path.exists(labels_path):
        pytest.skip("no data/labels/near_far_points.json yet")
    with open(labels_path) as f:
        labels = json.load(f)

    total = 0
    correct = 0
    misses = []
    for filename in labels:
        rgb, scale = D.load_photo(os.path.join(ROOT, "data", "input", filename), max_side=960)
        depth = D.predict_depth(rgb)
        D.check_depth(depth, rgb.shape)
        for item in labels[filename]:
            near = (item["near"][0] * scale, item["near"][1] * scale)
            far = (item["far"][0] * scale, item["far"][1] * scale)
            total += 1
            if D.near_is_ahead(depth, near, far):
                correct += 1
            else:
                misses.append(filename + " " + str(item))
    assert total > 0
    # team target from the guide: at least 8 out of 10 pairs ordered sensibly
    assert correct >= 0.8 * total, "near/far order wrong for: " + "; ".join(misses)
