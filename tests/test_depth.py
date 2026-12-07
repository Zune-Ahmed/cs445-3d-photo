"""
Tests for src/depth.py (Akshar).

Run from the repo root:
    python -m pytest tests/test_depth.py -v

CP2 added tests for the guided filter, the smaller default radius, the edge
alignment score, the quick depth mask, the near/far calibration pair (with and
without headroom), clipping, narrow depth ranges, and redoing results from
saved model output (no model needed).

CP3 added tests for the mirror averaging, the resizing, the CPU fallback,
clear errors for bad inputs, the backwards and flat checks, the shared depth
cache in data/depth, and estimate_depth (the one call main.py uses). They
swap out only the torch part of the model run (_forward_once), so the rest of
that code runs for real.

CP4 froze the interface. Those tests check that the arguments and defaults
of predict_depth, refine_depth and estimate_depth, the model checkpoint, the
check levels and the command line defaults still match FROZEN_SETTINGS (and
its copy in docs/figures/depth_cp4/settings.json), and that
scripts/depth_compare.py runs and does the near/far checks.

CP5 added tests for the depth ablation (scripts/depth_ablation.py): it makes
the figure and every number on a small scene, skips boxes and probe points
outside the photo, and the committed data/labels/depth_ablation.json only
points inside its photos.

CP6 added tests for the paper figure (scripts/depth_paper_figure.py): it makes
both figures and their numbers on a small scene (the same numbers as the
ablation), its squares stay inside the photo, and its panels match close-ups
in data/labels/depth_ablation.json.

Almost every test swaps the real model for a small fake one, so they run in a
couple of seconds with no torch, no GPU and no downloads. The last test runs
the real Depth Anything model on our photos; it is skipped unless you set
RUN_DEPTH_MODEL_TESTS=1 and data/labels/near_far_points.json exists.
"""

import importlib.util
import inspect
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


def fake_forward(rgb):
    """Stand-in for one run of the real model, at a quarter of the photo's size:
    red things come out near (raw 1 to 7, bigger = nearer, like Depth Anything)."""
    small = cv2.resize(rgb, (max(1, rgb.shape[1] // 4), max(1, rgb.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) / 255.0
    red = small[:, :, 0] - 0.5 * (small[:, :, 1] + small[:, :, 2])
    return (1.0 + 6.0 * np.clip(red, 0.0, 1.0)).astype(np.float32)


def tilted_forward(rgb):
    """fake_forward plus a left-to-right tilt, like a model that is a bit off on one side."""
    raw = fake_forward(rgb)
    return raw + 0.5 * np.linspace(0.0, 1.0, raw.shape[1], dtype=np.float32)[None, :]


def use_fake_forward(monkeypatch, forward=None):
    """Swap only the torch part of the model run, so the mirror averaging,
    resizing, cache and fallback code all still run for real."""
    if forward is None:
        forward = fake_forward
    monkeypatch.setattr(D, "_forward_once", forward)
    monkeypatch.setattr(D, "_device", "cpu")


def no_model(rgb):
    raise AssertionError("the model should not run here")


def sky_scene(h=240, w=320):
    """Blue sky on top, textured ground below that gets nearer toward the bottom.

    Returns rgb and raw model output the right way around (bigger = nearer, sky = 0).
    """
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = yy < 0.4 * h
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[sky] = [0.45, 0.65, 0.9]
    rgb[~sky] = [0.35, 0.3, 0.2]
    rgb[~sky] = rgb[~sky] + rng.normal(0, 0.08, (int((~sky).sum()), 3))
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    raw = np.where(sky, 0.0, 1.0 + 6.0 * (yy - 0.4 * h) / (0.6 * h)).astype(np.float32)
    return rgb, raw


def mentions(notes, word):
    """True if one of the warning sentences contains word."""
    for note in notes:
        if word in note:
            return True
    return False


def save_scene_photo(folder, name="scene.png"):
    rgb, true_depth, disk = make_scene()
    path = os.path.join(folder, name)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return path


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


# ---------------------------------------------------------------- CP3: the model run (mirror averaging, resizing, CPU fallback)

def test_mirror_averaging_cancels_a_one_sided_error(monkeypatch):
    rgb, true_depth, disk = make_scene(240, 321)
    use_fake_forward(monkeypatch, tilted_forward)
    once = D.predict_raw(rgb, tta=False)
    twice = D.predict_raw(rgb, tta=True)
    background = shrink(~disk, 10)
    # the tilt makes the flat background slope; averaging with the mirror run flattens it
    assert once[background].std() > 0.1
    assert twice[background].std() < 0.3 * once[background].std()


def test_mirror_runs_agree_on_a_symmetric_scene(monkeypatch):
    rgb, true_depth, disk = make_scene(240, 321)     # odd width, so the disk is centered exactly
    use_fake_forward(monkeypatch)
    low, unstable = D.predict_raw_lowres(rgb, tta=True)
    assert D.instability_scores(unstable, low)["share_over_5pct"] < 0.02
    use_fake_forward(monkeypatch, tilted_forward)
    low, unstable = D.predict_raw_lowres(rgb, tta=True)
    assert D.instability_scores(unstable, low)["share_over_5pct"] > 0.3
    low, unstable = D.predict_raw_lowres(rgb, tta=False)
    assert unstable is None


def test_resizing_has_no_ring_at_sharp_edges():
    low = np.zeros((20, 20), np.float32)
    low[:, 10:] = 1.0                                  # a sharp near/far edge
    plain = cv2.resize(low, (77, 77), interpolation=cv2.INTER_CUBIC)
    assert plain.max() > 1.02 or plain.min() < -0.02   # plain bicubic overshoots
    up = D.upsample_raw(low, (77, 77))
    assert up.shape == (77, 77) and up.dtype == np.float32
    assert up.min() >= 0.0 and up.max() <= 1.0


def test_resizing_keeps_smooth_slopes():
    low = np.tile(np.linspace(0, 1, 30, dtype=np.float32), (20, 1))
    up = D.upsample_raw(low, (80, 120))
    expected = cv2.resize(low, (120, 80), interpolation=cv2.INTER_LINEAR)
    assert np.abs(up - expected).max() < 0.02


def test_gpu_failure_falls_back_to_the_cpu(monkeypatch):
    devices = []

    def flaky(rgb):
        devices.append(D._device)
        if D._device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return fake_forward(rgb)

    def to_cpu():
        D._device = "cpu"

    monkeypatch.setattr(D, "_forward_once", flaky)
    monkeypatch.setattr(D, "_move_model_to_cpu", to_cpu)
    monkeypatch.setattr(D, "_device", "cuda")
    rgb, true_depth, disk = make_scene()
    raw = D.predict_raw(rgb, tta=False)
    assert raw.shape == rgb.shape[:2]
    assert devices == ["cuda", "cpu"]
    assert D._device == "cpu"


def test_errors_on_the_cpu_are_not_hidden(monkeypatch):
    def broken(rgb):
        raise RuntimeError("something else went wrong")

    monkeypatch.setattr(D, "_forward_once", broken)
    monkeypatch.setattr(D, "_device", "cpu")
    rgb, true_depth, disk = make_scene()
    with pytest.raises(RuntimeError):
        D.predict_raw(rgb)


def test_device_setting_is_checked(monkeypatch):
    monkeypatch.setenv("CS445_DEPTH_DEVICE", "gpu")
    with pytest.raises(ValueError):
        D.pick_device()
    monkeypatch.setenv("CS445_DEPTH_DEVICE", " CPU ")
    assert D.pick_device() == "cpu"


def test_missing_torch_gives_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)       # pretend torch isn't installed
    monkeypatch.setattr(D, "_model", None)
    rgb, true_depth, disk = make_scene()
    with pytest.raises(ImportError, match="pip install"):
        D.predict_raw(rgb)


# ---------------------------------------------------------------- CP3: clear input checks

def test_check_rgb_explains_common_mistakes():
    with pytest.raises(ValueError, match="grayscale"):
        D.check_rgb(np.zeros((4, 5), np.uint8))
    with pytest.raises(ValueError, match="alpha"):
        D.check_rgb(np.zeros((4, 5, 4), np.uint8))
    with pytest.raises(ValueError, match="empty"):
        D.check_rgb(np.zeros((0, 5, 3), np.uint8))


def test_load_photo_gives_clear_errors(tmp_path):
    folder = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="no such file"):
        D.load_photo(os.path.join(folder, "missing.jpg"))
    fake_heic = os.path.join(folder, "phone.heic")
    with open(fake_heic, "wb") as f:
        f.write(b"not really a photo")
    with pytest.raises(FileNotFoundError, match="HEIC"):
        D.load_photo(fake_heic)
    tiny = os.path.join(folder, "tiny.png")
    cv2.imwrite(tiny, np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError):
        D.load_photo(tiny)


def test_load_photo_handles_gray_and_rgba_files(tmp_path):
    gray_path = os.path.join(str(tmp_path), "gray.png")
    cv2.imwrite(gray_path, np.full((40, 50), 100, np.uint8))
    rgb, scale = D.load_photo(gray_path)
    assert rgb.shape == (40, 50, 3) and rgb.dtype == np.uint8
    rgba_path = os.path.join(str(tmp_path), "rgba.png")
    cv2.imwrite(rgba_path, np.full((40, 50, 4), 200, np.uint8))
    rgb, scale = D.load_photo(rgba_path)
    assert rgb.shape == (40, 50, 3)


def test_photo_warnings():
    rgb, true_depth, disk = make_scene()
    assert D.photo_warnings(rgb) == []
    blank = np.full((100, 100, 3), 128, np.uint8)
    assert mentions(D.photo_warnings(blank), "one flat color")


# ---------------------------------------------------------------- CP3: backwards and flat depth

def test_backwards_depth_with_sky_gets_turned_around():
    rgb, raw = sky_scene()
    h, w = raw.shape
    ground_xy = (w // 2, h - 10)
    sky_xy = (w // 2, 10)
    good, info = D.depth_from_raw(raw, rgb)
    assert info["direction"]["verdict"] == "ok"
    assert D.near_is_ahead(good, ground_xy, sky_xy)
    fixed, info = D.depth_from_raw(-raw, rgb)            # a model with the opposite convention
    assert info["direction"]["verdict"] == "backwards"
    assert info["direction"]["flipped"]
    assert D.near_is_ahead(fixed, ground_xy, sky_xy)
    assert mentions(info["warnings"], "turned around")


def test_flip_never_only_warns():
    rgb, raw = sky_scene()
    h, w = raw.shape
    depth, info = D.depth_from_raw(-raw, rgb, flip="never")
    assert not D.near_is_ahead(depth, (w // 2, h - 10), (w // 2, 10))
    assert not info["direction"]["flipped"]
    assert mentions(info["warnings"], "might be backwards")


def test_an_upside_down_photo_is_only_a_warning():
    rgb, raw = sky_scene()
    h, w = raw.shape
    upside_down_rgb = np.ascontiguousarray(rgb[::-1, ::-1])
    upside_down_raw = np.ascontiguousarray(raw[::-1, ::-1])    # its depth is still right
    depth, info = D.depth_from_raw(upside_down_raw, upside_down_rgb)
    assert info["direction"]["verdict"] == "suspect"           # only the ground rule complains
    assert not info["direction"]["flipped"]
    assert D.near_is_ahead(depth, (w // 2, 10), (w // 2, h - 10))   # the ground is at the top now


def test_flip_always_turns_it_around():
    rgb, raw = sky_scene()
    normal, info = D.depth_from_raw(raw, rgb)
    turned, info = D.depth_from_raw(raw, rgb, flip="always")
    assert np.allclose(turned, 1.0 - normal, atol=1e-6)
    with pytest.raises(ValueError):
        D.depth_from_raw(raw, rgb, flip="sometimes")


def test_a_near_far_pair_sets_the_direction_itself():
    rgb, raw = sky_scene()
    h, w = raw.shape
    depth, info = D.depth_from_raw(-raw, rgb, near_xy=(w // 2, h - 10), far_xy=(w // 2, 10))
    assert info["direction"]["verdict"] == "set by the near/far pair"
    assert D.near_is_ahead(depth, (w // 2, h - 10), (w // 2, 10))


def test_the_disk_scene_is_not_called_backwards_or_flat():
    rgb, true_depth, disk = make_scene()
    depth, info = D.depth_from_raw(fake_model_output(true_depth), rgb)
    assert info["direction"]["verdict"] == "ok"
    assert info["flatness"]["contrast"] == 1.0
    assert info["warnings"] == []


def test_a_nearly_flat_scene_is_not_blown_up():
    rgb, true_depth, disk = make_scene()
    raw = 5.0 + 0.3 * fake_model_output(true_depth)     # everything at about the same distance
    flat, info = D.depth_from_raw(raw, rgb)
    assert 0.0 < info["flatness"]["contrast"] < 0.5
    assert mentions(info["warnings"], "almost flat")
    stretched, info2 = D.depth_from_raw(raw, rgb, flat_check=False)
    assert flat.std() < 0.5 * stretched.std()
    # the order is kept: the disk is still in front, just not by as much
    assert flat[disk].mean() > flat[~disk].mean()
    totally_flat, info3 = D.depth_from_raw(5.0 + 0.0001 * fake_model_output(true_depth), rgb)
    assert np.allclose(totally_flat, 0.5, atol=1e-3)


def test_flat_check_needs_the_model_s_own_numbers():
    rgb, true_depth, disk = make_scene()
    raw = 5.0 + 0.3 * fake_model_output(true_depth)
    depth, info = D.depth_from_raw(raw, rgb, scale_known=False)    # e.g. a stretched PNG
    assert info["flatness"]["relative_spread"] is None              # can't judge the spread
    assert info["flatness"]["contrast"] == 1.0                      # and the photo has detail
    assert depth.max() == 1.0


def test_a_photo_with_no_detail_gets_flattened():
    blank = np.full((120, 160, 3), 128, np.uint8)
    yy, xx = np.mgrid[0:120, 0:160]
    made_up = (1.0 + 4.0 * yy / 120.0).astype(np.float32)   # the kind of slope the model invents for a blank photo
    depth, info = D.depth_from_raw(made_up, blank)
    assert info["flatness"]["edge_share"] == 0.0
    assert info["flatness"]["contrast"] == 0.0
    assert np.allclose(depth, 0.5)
    assert mentions(info["warnings"], "no detail")
    stretched, info2 = D.depth_from_raw(made_up, blank, flat_check=False)
    assert stretched.max() == 1.0                           # without the check it gets stretched


def test_photos_with_detail_are_left_alone():
    rgb, raw = sky_scene()
    depth, info = D.depth_from_raw(raw, rgb)
    assert info["flatness"]["edge_share"] > D.FULL_DETAIL
    assert info["flatness"]["contrast"] == 1.0


def test_instability_warning_only_above_the_limit():
    assert D.instability_warning(None) is None
    assert D.instability_warning({"mean": 0.01, "share_over_5pct": 0.02}) is None
    note = D.instability_warning({"mean": 0.02, "share_over_5pct": 0.18})
    assert "18%" in note and "mirrored" in note


def test_weights_commit_falls_back_to_the_pinned_revision(monkeypatch):
    class Config:
        pass

    class Model:
        config = Config()            # newer transformers: no _commit_hash

    class Hub:
        @staticmethod
        def try_to_load_from_cache(repo_id, filename, revision=None):
            return None              # the cache lookup finds nothing

    monkeypatch.setattr(D, "_model", Model())
    monkeypatch.setitem(sys.modules, "huggingface_hub", Hub)
    info = D.model_info()
    assert info["weights_commit"] == D.MODEL_REVISION


# ---------------------------------------------------------------- CP3: the shared depth cache (data/depth)

def test_cache_gives_back_the_same_depth_without_the_model(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder)
    rgb, scale = D.load_photo(photo)
    cache = os.path.join(folder, "depth")
    use_fake_forward(monkeypatch)
    raw1, info1, unstable1 = D.get_raw(rgb, photo, cache, save_cache=True)
    assert info1["source"] == "model"
    assert os.path.exists(info1["cache_file"])
    monkeypatch.setattr(D, "_forward_once", no_model)
    raw2, info2, unstable2 = D.get_raw(rgb, photo, cache)
    assert info2["source"] == "cache"
    assert unstable2 is None
    assert np.abs(raw1 - raw2).max() < 1e-3 * (raw1.max() - raw1.min())
    depth, info = D.estimate_depth(rgb, photo, cache)        # the whole thing from the cache
    assert info["raw"]["source"] == "cache"
    assert info["raw"]["instability"] == info1["instability"]


def test_cache_works_at_another_working_size(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder)
    rgb, scale = D.load_photo(photo)
    cache = os.path.join(folder, "depth")
    use_fake_forward(monkeypatch)
    D.get_raw(rgb, photo, cache, save_cache=True)
    monkeypatch.setattr(D, "_forward_once", no_model)
    bigger = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_CUBIC)
    raw, info, unstable = D.get_raw(bigger, photo, cache)
    assert info["source"] == "cache"
    assert raw.shape == (480, 640)


def test_cache_is_skipped_when_the_photo_changed(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder)
    rgb, scale = D.load_photo(photo)
    cache = os.path.join(folder, "depth")
    use_fake_forward(monkeypatch)
    D.get_raw(rgb, photo, cache, save_cache=True)
    changed = rgb.copy()
    changed[:20] = 0
    cv2.imwrite(photo, cv2.cvtColor(changed, cv2.COLOR_RGB2BGR))
    low, reason = D.load_raw_cache(cache, photo)
    assert low is None and "changed" in reason
    raw, info, unstable = D.get_raw(changed, photo, cache)
    assert info["source"] == "model"


def test_cache_is_skipped_for_a_cropped_photo(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder)
    rgb, scale = D.load_photo(photo)
    cache = os.path.join(folder, "depth")
    use_fake_forward(monkeypatch)
    D.get_raw(rgb, photo, cache, save_cache=True)
    cropped = np.ascontiguousarray(rgb[:, :160])
    raw, info, unstable = D.get_raw(cropped, photo, cache)
    assert info["source"] == "model"
    assert "shape" in info["cache_note"]


def test_no_torch_is_fine_when_the_cache_has_the_photo(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder)
    rgb, scale = D.load_photo(photo)
    cache = os.path.join(folder, "depth")
    real_forward = D._forward_once
    use_fake_forward(monkeypatch)
    D.get_raw(rgb, photo, cache, save_cache=True)
    # now pretend this computer has no torch at all
    monkeypatch.setattr(D, "_forward_once", real_forward)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(D, "_model", None)
    depth, info = D.estimate_depth(rgb, photo, cache)
    D.check_depth(depth, rgb.shape)
    with pytest.raises(ImportError, match="no cached depth"):
        D.estimate_depth(rgb, os.path.join(folder, "other.png"), cache)


# ---------------------------------------------------------------- CP3: estimate_depth and the command line

def test_estimate_depth_report_is_ready_for_metadata_json(monkeypatch):
    rgb, true_depth, disk = make_scene()
    use_fake_forward(monkeypatch)
    depth, info = D.estimate_depth(rgb)
    D.check_depth(depth, rgb.shape)
    json.dumps(info)                        # has to be plain JSON for metadata.json
    for key in ["raw", "normalization", "direction", "flatness", "refinement", "warnings", "seconds", "size"]:
        assert key in info, key
    assert info["raw"]["source"] == "model"
    assert info["raw"]["tta"]
    assert info["direction"]["verdict"] == "ok"
    assert info["size"] == [rgb.shape[1], rgb.shape[0]]
    h, w = depth.shape
    assert D.near_is_ahead(depth, (w // 2, h // 2), (5, 5))


def test_command_line_saves_and_reuses_the_cache(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder, "scene.jpg")
    cache = os.path.join(folder, "depth")
    use_fake_forward(monkeypatch)
    out1 = os.path.join(folder, "out1")
    D.main(["--input", photo, "--out", out1, "--cache-dir", cache, "--save-cache"])
    assert os.path.exists(os.path.join(cache, "scene_raw16.png"))
    assert os.path.exists(os.path.join(cache, "scene_raw.json"))
    monkeypatch.setattr(D, "_forward_once", no_model)
    out2 = os.path.join(folder, "out2")
    D.main(["--input", photo, "--out", out2, "--cache-dir", cache])
    with open(os.path.join(out2, "scene", "depth_meta.json")) as f:
        meta = json.load(f)
    assert meta["raw"]["source"] == "cache"
    assert meta["direction"]["verdict"] == "ok"
    assert os.path.exists(os.path.join(out2, "scene", "depth_check.png"))
    first = np.load(os.path.join(out1, "scene", "depth.npy"))
    second = np.load(os.path.join(out2, "scene", "depth.npy"))
    assert np.abs(first - second).max() < 1e-3


def test_command_line_skips_labels_outside_the_photo(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder, "scene.jpg")
    broken = os.path.join(folder, "broken.jpg")
    with open(broken, "wb") as f:
        f.write(b"not an image")
    labels = os.path.join(folder, "labels.json")
    with open(labels, "w") as f:
        json.dump({"scene.jpg": [{"near": [5000, 5000], "far": [5, 5], "note": "outside"},
                                 {"near": [160, 120], "far": [5, 5], "note": "disk vs corner"}]}, f)
    use_fake_forward(monkeypatch)
    out = os.path.join(folder, "out")
    D.main(["--input", broken, photo, "--out", out, "--labels", labels])
    with open(os.path.join(out, "scene", "depth_meta.json")) as f:
        meta = json.load(f)
    assert len(meta["near_far_checks"]) == 1          # the pair outside the photo was skipped
    assert meta["near_far_checks"][0]["refined_ok"]


def test_one_bad_photo_does_not_stop_the_others(tmp_path, monkeypatch):
    folder = str(tmp_path)
    first = save_scene_photo(folder, "first.jpg")
    second = save_scene_photo(folder, "second.jpg")
    calls = []

    def crashes_once(rgb):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("the model crashed on the first photo")
        return fake_forward(rgb)

    use_fake_forward(monkeypatch, crashes_once)
    out = os.path.join(folder, "out")
    D.main(["--input", first, second, "--out", out])
    assert not os.path.exists(os.path.join(out, "first", "depth_meta.json"))
    assert os.path.exists(os.path.join(out, "second", "depth_meta.json"))


# ---------------------------------------------------------------- files

def test_save_and_load_depth(tmp_path):
    depth = np.random.default_rng(2).random((12, 9)).astype(np.float32)
    path = os.path.join(str(tmp_path), "depth.npy")
    D.save_depth(depth, path)
    back = D.load_depth(path)
    assert back.dtype == np.float32
    assert np.array_equal(back, depth)


# ---------------------------------------------------------------- CP4: frozen interface

def args_and_defaults(func):
    """(names of the arguments without a default, {name: default} for the rest), in order."""
    args = []
    defaults = {}
    for p in inspect.signature(func).parameters.values():
        if p.default is inspect.Parameter.empty:
            args.append(p.name)
        else:
            defaults[p.name] = p.default
    return args, defaults


@pytest.mark.parametrize("name", ["predict_depth", "refine_depth", "estimate_depth"])
def test_frozen_functions_keep_their_arguments_and_defaults(name):
    # teammates call these, so after the CP4 lock nothing about them can change
    record = D.FROZEN_SETTINGS[name]
    args, defaults = args_and_defaults(getattr(D, name))
    assert args == record["args"]
    assert list(defaults.items()) == list(record["defaults"].items())


def test_frozen_model_checkpoint():
    model = D.FROZEN_SETTINGS["model"]
    assert D.FROZEN_SETTINGS["interface_version"] == D.INTERFACE_VERSION
    assert D.MODEL_ID == model["model_id"] == "depth-anything/Depth-Anything-V2-Small-hf"
    assert D.MODEL_REVISION == model["revision"]
    assert D._is_commit_hash(D.MODEL_REVISION)        # an exact commit, not a branch like "main"
    assert D.USE_TTA == model["mirror_averaging"]
    assert "Apache-2.0" in model["license"]
    assert D.model_info()["pinned_revision"] == model["revision"]


def test_frozen_refinement_radius_and_check_levels():
    record = D.FROZEN_SETTINGS
    assert args_and_defaults(D.default_radius)[1]["divisor"] == record["radius_divisor"]
    assert D.default_radius((480, 640)) == 6 and D.default_radius((720, 1280)) == 9
    checks = record["checks"]
    assert D.FLAT_SPREAD == checks["flat_spread"]
    assert D.FULL_SPREAD == checks["full_spread"]
    assert D.LOW_DETAIL == checks["low_detail"]
    assert D.FULL_DETAIL == checks["full_detail"]
    assert D.BACKWARDS_LEVEL == checks["backwards_level"]
    assert D.UNSTABLE_WARN == checks["unstable_warn"]


def test_frozen_command_line_defaults(monkeypatch):
    seen = {}

    def keep_args(path, args, labels, zoom_boxes):
        seen["args"] = args

    monkeypatch.setattr(D, "_one_photo", keep_args)
    D.main(["--input", "photo.jpg"])
    for key, value in D.FROZEN_SETTINGS["cli"].items():
        assert getattr(seen["args"], key) == value, key


def test_settings_record_in_docs_matches_the_code():
    path = os.path.join(ROOT, "docs", "figures", "depth_cp4", "settings.json")
    if not os.path.exists(path):
        pytest.skip("no docs/figures/depth_cp4/settings.json")
    with open(path) as f:
        saved = json.load(f)
    # json round trip, so tuples/floats are compared the way they are saved
    assert saved == json.loads(json.dumps(D.FROZEN_SETTINGS))


def test_reports_say_which_interface_made_them(monkeypatch):
    rgb, true_depth, disk = make_scene()
    use_fake_forward(monkeypatch)
    depth, info = D.estimate_depth(rgb)
    assert info["interface_version"] == D.INTERFACE_VERSION
    json.dumps(info)


def load_compare_script():
    """scripts/depth_compare.py isn't part of a package, so load it from its path."""
    path = os.path.join(ROOT, "scripts", "depth_compare.py")
    spec = importlib.util.spec_from_file_location("depth_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_comparison_script_makes_the_figures_and_checks_the_order(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder, "scene.png")
    h, w = 240, 320
    labels = {"scene.png": [
        {"near": [w // 2, h // 2], "far": [12, 12], "note": "disk vs background"},
        {"near": [12, 12], "far": [w // 2, h // 2], "note": "a pair the wrong way around on purpose"}]}
    zooms = {"scene.png": [
        {"box": [w // 2 - 70, h // 2 - 70, w // 2 + 70, h // 2 + 70], "label": "disk edge", "limitation": True,
         "probes": [{"xy": [w // 2, h // 2], "label": "disk"}, {"xy": [w // 2 - 66, h // 2 - 66], "label": "background"}]}]}
    with open(os.path.join(folder, "labels.json"), "w") as f:
        json.dump(labels, f)
    with open(os.path.join(folder, "zooms.json"), "w") as f:
        json.dump(zooms, f)
    use_fake_forward(monkeypatch)
    compare = load_compare_script()
    out = os.path.join(folder, "out")
    results = compare.main(["--photos", photo, "--out", out, "--cache-dir", os.path.join(folder, "no_cache"),
                            "--labels", os.path.join(folder, "labels.json"),
                            "--zooms", os.path.join(folder, "zooms.json"), "--max-side", "0"])
    for name in ["scene_raw_vs_refined.png", "scene_limitation.png", "checks.json", "checks.md", "settings.json"]:
        assert os.path.exists(os.path.join(out, name)), name
    result = results["scene.png"]
    assert result["pairs"][0]["raw"]["ok"] and result["pairs"][0]["refined"]["ok"]
    # a wrong pair has to show up as wrong, not be hidden
    assert not result["pairs"][1]["raw"]["ok"] and not result["pairs"][1]["refined"]["ok"]
    probes = result["limitation"]["probes"]
    assert probes[0]["refined"] > probes[1]["refined"]
    with open(os.path.join(out, "settings.json")) as f:
        assert json.load(f) == json.loads(json.dumps(D.FROZEN_SETTINGS))
    with open(os.path.join(out, "checks.md")) as f:
        assert "wrong" in f.read()


# ---------------------------------------------------------------- CP5: depth ablation

def load_ablation_script():
    """scripts/depth_ablation.py isn't part of a package, so load it from its path."""
    path = os.path.join(ROOT, "scripts", "depth_ablation.py")
    spec = importlib.util.spec_from_file_location("depth_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ablation_script_makes_the_figure_and_the_numbers(tmp_path, monkeypatch):
    folder = str(tmp_path)
    save_scene_photo(folder, "scene.png")
    h, w = 240, 320
    labels = {"scene.png": [{"near": [w // 2, h // 2], "far": [12, 12], "note": "disk vs background"}]}
    config = {"scene.png": {"role": "test scene", "closeups": [
        {"box": [w // 2 - 70, h // 2 - 70, w // 2 + 70, h // 2 + 70], "label": "disk edge", "brighten": 2,
         "probes": [{"xy": [w // 2, h // 2], "label": "disk", "effect": "helps"},
                    {"xy": [w // 2 - 66, h // 2 - 66], "label": "background", "effect": "hurts", "size": 3}]}]}}
    with open(os.path.join(folder, "labels.json"), "w") as f:
        json.dump(labels, f)
    with open(os.path.join(folder, "ablation.json"), "w") as f:
        json.dump(config, f)
    use_fake_forward(monkeypatch)
    ablation = load_ablation_script()
    out = os.path.join(folder, "out")
    results = ablation.main(["--config", os.path.join(folder, "ablation.json"), "--labels", os.path.join(folder, "labels.json"),
                             "--photo-dir", folder, "--cache-dir", os.path.join(folder, "no_cache"), "--out", out,
                             "--max-side", "0", "--tile", "120"])
    for name in ["depth_ablation.png", "scene_raw_vs_refined.png", "ablation.json", "ablation.md", "settings.json"]:
        assert os.path.exists(os.path.join(out, name)), name
    result = results["scene.png"]
    assert result["near_far"] == {"pairs": 1, "before_ok": 1, "after_ok": 1}
    probes = result["closeups"][0]["probes"]
    assert [p["letter"] for p in probes] == ["a", "b"]
    assert probes[1]["size"] == 3
    # the disk is near and the background far, before and after refinement
    assert probes[0]["before"] > probes[1]["before"] and probes[0]["after"] > probes[1]["after"]
    with open(os.path.join(out, "ablation.md")) as f:
        md = f.read()
    assert "helps" in md and "hurts" in md and "disk vs background" in md
    figure = cv2.imread(os.path.join(out, "depth_ablation.png"))
    assert figure is not None and figure.shape[1] > 6 * 100      # photo, before, after + 3 close-up tiles
    with open(os.path.join(out, "settings.json")) as f:
        assert json.load(f) == json.loads(json.dumps(D.FROZEN_SETTINGS))


def test_ablation_skips_boxes_and_probes_outside_the_photo():
    ablation = load_ablation_script()
    entry = {"closeups": [
        {"box": [5000, 5000, 6000, 6000], "label": "outside"},
        {"box": [10, 10, 100, 100], "label": "inside",
         "probes": [{"xy": [50, 50], "label": "ok", "effect": "helps"},
                    {"xy": [900, 900], "label": "outside", "effect": "hurts"}]}]}
    closeups = ablation.scaled_closeups(entry, 1.0, (240, 320, 3))
    assert len(closeups) == 1
    assert [p["label"] for p in closeups[0]["probes"]] == ["ok"]


def test_committed_ablation_labels_point_inside_their_photos():
    path = os.path.join(ROOT, "data", "labels", "depth_ablation.json")
    if not os.path.exists(path):
        pytest.skip("no data/labels/depth_ablation.json")
    with open(path) as f:
        config = json.load(f)
    assert len(config) >= 3                       # guide 8.1: at least three scenes
    for name in config:
        img = cv2.imread(os.path.join(ROOT, "data", "input", name))
        assert img is not None, name
        H, W = img.shape[:2]
        effects = []
        for c in config[name]["closeups"]:
            x0, y0, x1, y1 = c["box"]
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, (name, c["box"])
            for p in c.get("probes", []):
                x, y = p["xy"]
                assert x0 <= x < x1 and y0 <= y < y1, (name, p)      # each probe sits inside its close-up
                assert p["effect"] in ("helps", "hurts"), (name, p)
                effects.append(p["effect"])
        assert "helps" in effects, name                              # every scene shows a place where it helps


# ---------------------------------------------------------------- CP6: paper figure

def load_paper_figure_script():
    """scripts/depth_paper_figure.py isn't part of a package, so load it from its path."""
    pytest.importorskip("matplotlib")
    path = os.path.join(ROOT, "scripts", "depth_paper_figure.py")
    spec = importlib.util.spec_from_file_location("depth_paper_figure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_figure_script_makes_both_figures_and_the_numbers(tmp_path, monkeypatch):
    folder = str(tmp_path)
    photo = save_scene_photo(folder, "scene.png")
    h, w = 240, 320
    config = {"scene.png": {"role": "test scene", "closeups": [
        {"box": [w // 2 - 70, h // 2 - 50, w // 2 + 70, h // 2 + 50], "label": "disk edge",
         "probes": [{"xy": [w // 2, h // 2], "label": "disk", "effect": "helps"},
                    {"xy": [w // 2 - 66, h // 2 - 46], "label": "background", "effect": "hurts"}]},
        {"box": [0, 0, 60, 60], "label": "dark corner", "brighten": 3,
         "probes": [{"xy": [10, 10], "label": "corner", "effect": "hurts"}]}]}}
    with open(os.path.join(folder, "ablation.json"), "w") as f:
        json.dump(config, f)
    use_fake_forward(monkeypatch)
    paper = load_paper_figure_script()
    monkeypatch.setattr(paper, "PANELS", [
        {"photo": "scene.png", "closeup": "disk edge", "title": "Disk edge: helps", "zoom": 1.5},
        {"photo": "scene.png", "closeup": "dark corner", "title": "Dark corner: hurts", "zoom": 1.0},
        {"photo": "scene.png", "closeup": "disk edge", "title": "Disk edge again: helps", "zoom": 1.0}])
    monkeypatch.setattr(paper, "SMALL", [0, 1])
    out = os.path.join(folder, "out")
    record = paper.main(["--config", os.path.join(folder, "ablation.json"), "--photo-dir", folder,
                         "--cache-dir", os.path.join(folder, "no_cache"), "--out", out, "--max-side", "0"])
    for name in ["depth_refinement.png", "depth_refinement_small.png", "depth_refinement.json"]:
        assert os.path.exists(os.path.join(out, name)), name
    big = cv2.imread(os.path.join(out, "depth_refinement.png"))
    small = cv2.imread(os.path.join(out, "depth_refinement_small.png"))
    assert big.shape[1] == 1950 and small.shape[1] == 1950          # 6.5 in wide at 300 dpi
    assert small.shape[0] < big.shape[0]                             # one row of panels instead of two
    assert [p["letter"] for p in record["panels"]] == ["a", "b", "c"]
    assert record["small_panels"] == ["a", "b"]
    disk = record["panels"][0]["probes"]
    assert [p["effect"] for p in disk] == ["helps", "hurts"]
    # the disk is near and the background far, before and after refinement
    assert disk[0]["raw"] > disk[1]["raw"] and disk[0]["refined"] > disk[1]["refined"]
    # the numbers are the ablation's own numbers for the same close-up
    ablation = load_ablation_script()
    rgb, scale = D.load_photo(photo, 0)
    raw, info = D.estimate_depth(rgb, photo_path=photo, method="none")
    refined = D.refine_depth(rgb, raw)
    closeup = ablation.scaled_closeups(config["scene.png"], scale, rgb.shape)[0]
    same = ablation.measure_closeup(rgb, raw, refined, closeup)["probes"]
    assert [p["before"] for p in same] == [p["raw"] for p in disk]
    assert [p["after"] for p in same] == [p["refined"] for p in disk]


def test_paper_figure_squares_stay_inside_the_photo():
    paper = load_paper_figure_script()
    shape = (240, 320, 3)
    H, W = shape[:2]
    assert paper.square_box((10, 20, 110, 80), [], 1.0, shape) == (10, 0, 110, 100)
    cases = [((300, 220, 320, 240), [], 1.0),          # bottom-right corner
             ((0, 0, 400, 300), [], 1.0),              # bigger than the photo
             ((100, 100, 160, 160), [{"xy": (150, 110)}], 2.0),
             ((0, 0, 50, 50), [{"xy": (2, 2)}], 1.5)]
    for box, probes, zoom in cases:
        x0, y0, x1, y1 = paper.square_box(box, probes, zoom, shape)
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, (box, zoom)
        assert x1 - x0 == y1 - y0, (box, zoom)
        for p in probes:
            assert x0 <= p["xy"][0] < x1 and y0 <= p["xy"][1] < y1, (box, zoom)
    # zoom 2 shows half the side, centered on the probe point
    assert paper.square_box((100, 100, 160, 160), [{"xy": (150, 110)}], 2.0, shape) == (135, 95, 165, 125)


def test_paper_figure_panels_match_the_ablation_labels():
    path = os.path.join(ROOT, "data", "labels", "depth_ablation.json")
    if not os.path.exists(path):
        pytest.skip("no data/labels/depth_ablation.json")
    paper = load_paper_figure_script()
    with open(path) as f:
        config = json.load(f)
    words = []
    for spec in paper.PANELS:
        labels = [c["label"] for c in config[spec["photo"]]["closeups"]]
        assert spec["closeup"] in labels, spec
        closeup = config[spec["photo"]]["closeups"][labels.index(spec["closeup"])]
        word = spec["title"].rsplit(":", 1)[1].strip()       # each title ends with "helps" or "hurts"
        assert word in ("helps", "hurts"), spec
        for p in closeup["probes"]:
            assert p["effect"] == word, (spec, p)            # the title matches the panel's rings
        words.append(word)
    assert "helps" in words and "hurts" in words
    small = []
    for i in paper.SMALL:
        assert 0 <= i < len(paper.PANELS)
        small.append(words[i])
    assert sorted(small) == ["helps", "hurts"]               # the small figure keeps one of each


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


@pytest.mark.skipif(os.environ.get("RUN_DEPTH_MODEL_TESTS") != "1",
                    reason="runs the real model; set RUN_DEPTH_MODEL_TESTS=1")
def test_real_model_photos_are_not_flipped_or_flattened():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    folder = os.path.join(ROOT, "data", "input")
    names = sorted(os.listdir(folder))
    checked = 0
    for name in names:
        if os.path.splitext(name)[1].lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        rgb, scale = D.load_photo(os.path.join(folder, name), max_side=640)
        depth, info = D.estimate_depth(rgb)
        D.check_depth(depth, rgb.shape)
        # real photos the right way up should never get turned around or flattened
        assert not info["direction"]["flipped"], name + ": " + str(info["direction"])
        assert info["flatness"]["contrast"] == 1.0, name + ": " + str(info["flatness"])
        checked += 1
    assert checked > 0
