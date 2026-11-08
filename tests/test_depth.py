"""
Tests for src/depth.py (Akshar).

Run from the repo root:
    python -m pytest tests/test_depth.py -v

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


# ---------------------------------------------------------------- refine_depth (bilateral baseline)

@pytest.mark.parametrize("method", ["bilateral", "none"])
def test_refine_keeps_the_contract(method):
    rgb, true_depth, disk = make_scene(97, 131)
    depth = D.normalize_depth(fake_model_output(true_depth))
    out = D.refine_depth(rgb, depth, method=method)
    D.check_depth(out, rgb.shape)


def test_refine_cleans_up_soft_edges():
    # 640x480 is the team's prototype size (guide section 0.2)
    rgb, true_depth, disk = make_scene(480, 640)
    depth = D.normalize_depth(fake_model_output(true_depth))
    target = D.normalize_depth(true_depth)       # true depth on the same 0-1 scale
    band = band_around(disk)
    before = np.abs(depth - target)[band].mean()
    after = np.abs(D.refine_depth(rgb, depth) - target)[band].mean()
    # about 42% less error near the boundary when this was written
    assert after < 0.75 * before


def test_refine_does_not_wash_out_the_object():
    rgb, true_depth, disk = make_scene()
    depth = D.normalize_depth(fake_model_output(true_depth))
    out = D.refine_depth(rgb, depth)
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
