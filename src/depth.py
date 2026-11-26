"""
depth.py  (owner: Akshar)

Relative depth from one photo for the 3D photo / portrait mode project.

The depth prediction comes from a pretrained model, Depth Anything V2 Small
(Yang et al. 2024, Apache-2.0), loaded through Hugging Face transformers. The
model is a dependency, not our contribution. The parts we wrote are the
wrapper, the near/far normalization, the input/output checks, and the
edge-aware refinement.

Shared conventions (team guide, section 0.4):
    rgb    : (H, W, 3) uint8, RGB channel order, values 0-255
    depth  : (H, W) float32, values in [0, 1], 1 = near, 0 = far
    points : (x, y) = (column, row)

Main interface (team guide, section 0.5):
    predict_depth(rgb) -> depth
    refine_depth(rgb, depth) -> depth

One call for the pipeline (CP3), with checks and a report for metadata.json:
    depth, info = estimate_depth(rgb, photo_path, cache_dir="data/depth")

Frozen at the CP4 feature lock (Nov 20, 2026): the arguments and defaults of
these three functions, the model checkpoint and the settings in
FROZEN_SETTINGS can't change any more, and tests/test_depth.py fails if one
does. After the lock only bug fixes that come with a test go in.
Written up in docs/depth_cp4.md.

Make depth maps and comparison figures for some photos:
    python -m src.depth --input data/input/photo01.jpg data/input/photo02.jpg

Save the team's shared depth (data/depth) so nobody else needs to run the model:
    python -m src.depth --input data/input/*.jpg --cache-dir data/depth --save-cache

Redo the figures from saved model output (no torch needed):
    python -m src.depth --input data/input/*.jpg --cache-dir data/depth
"""

import json
import os
import time

import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# Exact weights version: a commit of the Hugging Face model repo, so everyone
# loads the exact same weights. Pinned since CP1 and frozen at CP4.
MODEL_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"

# The model is loaded the first time we need it, so importing this file (or
# using refine_depth / load_depth on cached maps) does not need torch at all.
_model = None
_processor = None
_device = None

# Run the model on the photo and on its mirror image, and average the two
# (flipping the second one back), for twice the model time. Where the two runs
# disagree, the model isn't sure, which the instability check reports.
# See predict_raw_lowres and docs/depth_cp3.md.
USE_TTA = True

# Flat scenes, part 1: if the raw depth barely changes compared to its level,
# there is almost no depth in it, so we don't stretch it to the full 0-1 range
# (that would turn noise into fake depth). Below FLAT_SPREAD the map becomes a
# constant 0.5, above FULL_SPREAD it is left alone, and in between its
# contrast gets turned down gradually. Depth Anything never got close to this
# on our photos (0.86 to 1.0), so in practice it catches (almost) constant
# output, like a broken model or another model's map. See flatness().
FLAT_SPREAD = 0.05
FULL_SPREAD = 0.25

# Flat scenes, part 2: a photo with almost no detail (a blank wall, open sky)
# gives the model nothing to go on, and Depth Anything still makes up a slope
# or a blob for it. So the flat check also looks at how much of the photo is
# edges (photo_edges): below LOW_DETAIL the depth becomes a constant 0.5,
# above FULL_DETAIL it is left alone. Our 7 test photos have edges on 4% to
# 21% of their pixels; a blank wall, open sky and a gray image have 0%.
LOW_DETAIL = 0.0005
FULL_DETAIL = 0.003

# Backwards check: how much nearer the "should be far" part has to come out
# (in normalized depth) before a rule calls the map suspicious.
BACKWARDS_LEVEL = 0.2

# Warn when more than this share of pixels changes by more than 5% of the
# depth range between the photo and its mirror image.
UNSTABLE_WARN = 0.05

MISSING_LIBS = ("the depth model needs torch and transformers: run pip install -r requirements.txt "
                "(or load the team's saved depth with cache_dir='data/depth', which doesn't need them)")


# ---------------------------------------------------------------- CP4 feature lock

# Everything the team's depth results depend on, written down at the feature
# lock. The values are typed out here instead of copied from the names above
# on purpose: tests/test_depth.py compares them with the real defaults and
# constants, so changing one by accident makes a test fail. A copy is saved in
# docs/figures/depth_cp4/settings.json and docs/depth_cp4.md explains them.
INTERFACE_VERSION = "cp4-2026-11-20"
FROZEN_SETTINGS = {
    "interface_version": "cp4-2026-11-20",
    "model": {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "revision": "5426e4f0f36572d16453bbda7a8389317b1bef99",
        "license": "Apache-2.0 (the Small checkpoint only)",
        "mirror_averaging": True,
    },
    "predict_depth": {
        "args": ["rgb"],
        "defaults": {"low_pct": 2.0, "high_pct": 98.0, "near_xy": None, "far_xy": None,
                     "headroom": 0.1, "flip": "auto", "flat_check": True},
        "returns": "depth: (H, W) float32 in [0, 1], 1 = near, same size as rgb",
    },
    "refine_depth": {
        "args": ["rgb", "depth"],
        "defaults": {"method": "bilateral", "radius": None, "sigma_color": 0.1, "iterations": 2, "eps": 0.001},
        "returns": "depth: same shape and 0-1 range as the depth it was given",
    },
    "estimate_depth": {
        "args": ["rgb"],
        "defaults": {"photo_path": None, "cache_dir": None, "save_cache": False, "method": "bilateral",
                     "near_xy": None, "far_xy": None, "flip": "auto", "flat_check": True, "tta": None},
        "returns": "(depth, info): the refined depth and a JSON-ready report for metadata.json",
    },
    "radius_divisor": 80,
    "checks": {"flat_spread": 0.05, "full_spread": 0.25, "low_detail": 0.0005, "full_detail": 0.003,
               "backwards_level": 0.2, "unstable_warn": 0.05},
    "cli": {"max_side": 960, "low_pct": 2.0, "high_pct": 98.0, "headroom": 0.1, "method": "bilateral",
            "radius": None, "eps": 0.001, "iterations": 2, "flip": "auto", "no_tta": False, "no_flat_check": False},
    "cache_dir": "data/depth",
}


# ---------------------------------------------------------------- checks

def check_rgb(rgb):
    """Return rgb as (H, W, 3) uint8, or raise a clear error.

    Float images are accepted too: values in [0, 1] get scaled by 255,
    bigger values are treated as already being 0-255.
    """
    if not isinstance(rgb, np.ndarray):
        raise TypeError("rgb should be a numpy array, got " + type(rgb).__name__)
    if rgb.size == 0:
        raise ValueError("rgb is empty, shape " + str(rgb.shape))
    if rgb.ndim == 2:
        raise ValueError("rgb should have shape (H, W, 3), got " + str(rgb.shape) +
                         ". That looks like a grayscale image: use np.dstack([img, img, img]) or load_photo()")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        hint = ""
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            hint = ". That looks like RGBA: drop the alpha channel with img[:, :, :3]"
        raise ValueError("rgb should have shape (H, W, 3), got " + str(rgb.shape) + hint)
    if rgb.dtype == np.uint8:
        return rgb
    if np.issubdtype(rgb.dtype, np.integer):
        return np.clip(rgb, 0, 255).astype(np.uint8)
    if np.issubdtype(rgb.dtype, np.floating):
        img = np.nan_to_num(rgb.astype(np.float32))
        if img.max() <= 1.0:
            img = img * 255.0
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)
    raise ValueError("rgb should be uint8, got " + str(rgb.dtype))


def check_depth(depth, shape=None):
    """Raise ValueError if depth breaks the shared convention.

    shape is optional; pass rgb.shape to also check the size matches.
    """
    if not isinstance(depth, np.ndarray):
        raise TypeError("depth should be a numpy array, got " + type(depth).__name__)
    if depth.ndim != 2:
        raise ValueError("depth should have shape (H, W), got " + str(depth.shape))
    if depth.dtype != np.float32:
        raise ValueError("depth should be float32, got " + str(depth.dtype))
    if shape is not None and depth.shape != tuple(shape[:2]):
        raise ValueError("depth is " + str(depth.shape) + " but the image is " + str(tuple(shape[:2])))
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth has NaN or inf values")
    if depth.min() < 0.0 or depth.max() > 1.0:
        raise ValueError("depth should be in [0, 1], got %.3f to %.3f" % (depth.min(), depth.max()))


# ---------------------------------------------------------------- model

def _first_line(err):
    """The first line of an error message, kept short for printing."""
    text = str(err).strip()
    if text == "":
        return type(err).__name__
    return text.split("\n")[0][:120]


def _import_torch():
    try:
        import torch
    except ImportError:
        raise ImportError(MISSING_LIBS)
    return torch


def pick_device():
    """cuda if there is a GPU, otherwise cpu.

    Set CS445_DEPTH_DEVICE to cpu, cuda or mps to force one. If the device
    doesn't work, load_model and the model run fall back to the CPU.
    """
    forced = os.environ.get("CS445_DEPTH_DEVICE")
    if forced:
        forced = forced.strip().lower()
        if forced not in ["cpu", "cuda", "mps"]:
            raise ValueError("CS445_DEPTH_DEVICE should be cpu, cuda or mps, got " + repr(forced))
        return forced
    torch = _import_torch()
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(model_id=MODEL_ID, device=None):
    """Load Depth Anything V2 Small once and keep it around.

    The weights download into the Hugging Face cache (~/.cache/huggingface)
    the first time, not into the repo.
    """
    global _model, _processor, _device
    if _model is not None:
        return _model, _processor
    _import_torch()
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        raise ImportError(MISSING_LIBS)
    if device is None:
        device = pick_device()
    if MODEL_REVISION:
        processor = AutoImageProcessor.from_pretrained(model_id, revision=MODEL_REVISION)
        model = AutoModelForDepthEstimation.from_pretrained(model_id, revision=MODEL_REVISION)
    else:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id)
    try:
        model = model.to(device)
    except Exception as err:
        # no GPU, a driver problem, or torch built without CUDA support
        if device == "cpu":
            raise
        print("depth: could not use " + device + " (" + _first_line(err) + "), so using the CPU")
        device = "cpu"
        model = model.to("cpu")
    model.eval()
    _model = model
    _processor = processor
    _device = device
    return _model, _processor


def _is_commit_hash(text):
    """True for a full 40-character git commit hash like MODEL_REVISION."""
    if not isinstance(text, str) or len(text) != 40:
        return False
    for ch in text:
        if ch not in "0123456789abcdef":
            return False
    return True


def model_info():
    """Which model / weights / device we used, for metadata.json."""
    info = {
        "model_id": MODEL_ID,
        "license": "Apache-2.0 (the Small checkpoint only)",
        "device": _device,
        "pinned_revision": MODEL_REVISION,
        "weights_commit": None,
    }
    if _model is not None:
        commit = getattr(_model.config, "_commit_hash", None)
        if commit is None:
            # newer transformers versions don't keep this, so read it from the
            # download cache instead: .../snapshots/<commit>/config.json
            try:
                from huggingface_hub import try_to_load_from_cache
                if MODEL_REVISION:
                    path = try_to_load_from_cache(MODEL_ID, "config.json", revision=MODEL_REVISION)
                else:
                    path = try_to_load_from_cache(MODEL_ID, "config.json")
                if isinstance(path, str):
                    commit = os.path.basename(os.path.dirname(path))
            except Exception:
                commit = None
        if commit is None and _is_commit_hash(MODEL_REVISION):
            # we asked for this exact commit, so these are the weights we got
            commit = MODEL_REVISION
        info["weights_commit"] = commit
    return info


def _forward_once(rgb):
    """Run the model once. Returns its own low-res output, (h, w) float32 (about 518 px)."""
    model, processor = load_model()
    torch = _import_torch()
    from PIL import Image

    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = inputs.to(_device)
    with torch.no_grad():
        outputs = model(**inputs)
    pred = outputs.predicted_depth.detach().float().cpu().numpy()
    while pred.ndim > 2:
        pred = pred[0]          # (1, h, w) or (1, 1, h, w) -> (h, w)
    return pred.astype(np.float32)


def _move_model_to_cpu():
    global _model, _device
    _model = _model.to("cpu")
    _device = "cpu"


def _model_output(rgb):
    """_forward_once, but if the GPU fails (out of memory, driver trouble),
    move the model to the CPU and try once more."""
    try:
        return _forward_once(rgb)
    except RuntimeError as err:
        if _device is None or _device == "cpu":
            raise
        print("depth: the model failed on " + str(_device) + " (" + _first_line(err) + "), so trying again on the CPU")
        _move_model_to_cpu()
        return _forward_once(rgb)


def predict_raw_lowres(rgb, tta=None):
    """The model's own output before resizing: (low, unstable).

    low is (h, w) float32 at the model's resolution (about 518 px).

    With tta (on by default, see USE_TTA) the model also runs on the mirror
    image of the photo, that result gets mirrored back, and low is the
    average of the two runs. unstable is how far apart the two runs are at
    each pixel (None without tta). Where the model is sure, mirroring the
    photo doesn't change its answer, so a big disagreement marks a part of the
    depth it is unsure about (on our photos: the near trees in the landscape
    and the nearest people in the crowded street).
    """
    if tta is None:
        tta = USE_TTA
    rgb = check_rgb(rgb)
    first = _model_output(rgb)
    if not tta:
        return first, None
    mirrored = np.ascontiguousarray(rgb[:, ::-1])
    second = np.ascontiguousarray(_model_output(mirrored)[:, ::-1])
    if second.shape != first.shape:
        second = cv2.resize(second, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_LINEAR)
    low = 0.5 * (first + second)
    unstable = np.abs(first - second)
    return low.astype(np.float32), unstable.astype(np.float32)


def upsample_raw(low, shape):
    """Resize the model's low-res output to shape (H, W).

    Bicubic, but each pixel is kept inside the min/max of its 3x3
    neighborhood in the low-res map. Plain bicubic overshoots at sharp depth
    edges, which leaves a thin ring of too-near / too-far depth around objects.
    """
    H = shape[0]
    W = shape[1]
    low = np.ascontiguousarray(low, dtype=np.float32)
    if low.shape == (H, W):
        return low.copy()
    up = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
    k = np.ones((3, 3), np.uint8)
    lowest = cv2.resize(cv2.erode(low, k), (W, H), interpolation=cv2.INTER_NEAREST)
    highest = cv2.resize(cv2.dilate(low, k), (W, H), interpolation=cv2.INTER_NEAREST)
    return np.clip(up, lowest, highest).astype(np.float32)


def predict_raw(rgb, tta=None):
    """Raw model output at the input resolution, as (H, W) float32.

    Depth Anything gives relative inverse depth: bigger means closer, and the
    scale is arbitrary (on our photos, far things like the sky come out near
    0). The model works at about 518 px internally, so its output gets resized
    back up to (H, W) with upsample_raw. tta: see predict_raw_lowres.
    """
    rgb = check_rgb(rgb)
    if min(rgb.shape[0], rgb.shape[1]) < 16:
        raise ValueError("the photo is only %dx%d pixels, too small for the depth model" % (rgb.shape[1], rgb.shape[0]))
    low, unstable = predict_raw_lowres(rgb, tta)
    return upsample_raw(low, rgb.shape)


# ---------------------------------------------------------------- normalization

def percentile_range(raw, low_pct=2.0, high_pct=98.0):
    """The (low, high) raw values we stretch to (0, 1). Ignores NaN/inf."""
    raw = np.asarray(raw, dtype=np.float32)
    good = raw[np.isfinite(raw)]
    if good.size == 0:
        return 0.0, 0.0
    return float(np.percentile(good, low_pct)), float(np.percentile(good, high_pct))


def normalize_depth(raw, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None, headroom=0.1):
    """Map raw model output to [0, 1] with 1 = near.

    Default: a straight-line stretch between the low_pct and high_pct
    percentiles of the raw values. A few extreme pixels can't squash
    everything else, a scene with a narrow depth range still gets the whole
    0-1 range, and only about low_pct + (100 - high_pct) percent of the pixels
    get clipped. Depth Anything already gives bigger = closer, so nothing gets
    flipped.

    For unstable photos you can also pass a calibration pair: one (x, y) point
    you know is near and one you know is far (see normalize_with_info).
    """
    depth, info = normalize_with_info(raw, low_pct, high_pct, near_xy, far_xy, headroom)
    return depth


def normalize_with_info(raw, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None, headroom=0.1):
    """normalize_depth, plus a dict that says what it did.

    The mapping is a few (raw value -> depth) points joined by straight lines
    (np.interp). Raw values past the two ends get clipped to 0 or 1.

    Percentiles (default): low percentile -> 0, high percentile -> 1.

    Calibration pair (near_xy and far_xy):
        low percentile -> 0, far point -> f, near point -> n, high percentile -> 1
    with f at most `headroom` and n at least 1 - headroom, so the near and far
    spots end up far apart (more visible blur and parallax between them).
    Pixels behind the far point or in front of the near point still get the
    leftover range, so they keep their order instead of all getting clipped
    to one flat value. (f and n are where the plain percentile stretch would
    put the two points, pushed out to the headroom limits if needed, so the
    leftover parts get squeezed but never stretched.) headroom=0 puts the two
    points at exactly 1 and 0. If the near point comes out behind the far
    point, the map gets turned around. If the two points are at almost the
    same depth, we fall back to percentiles.

    info keys: mode ("percentile" or "calibration"), flipped, low_pct,
    high_pct, headroom, raw_points, depth_points, clipped_far and clipped_near
    (shares of pixels clipped to exactly 0 and exactly 1).
    """
    raw = np.asarray(raw, dtype=np.float32)
    good = np.nan_to_num(raw)
    lo, hi = percentile_range(raw, low_pct, high_pct)
    headroom = min(max(headroom, 0.0), 0.4)    # more than 0.4 could squash the pair itself
    info = {"mode": "percentile", "flipped": False, "low_pct": low_pct, "high_pct": high_pct, "headroom": headroom}

    use_pair = False
    if near_xy is not None and far_xy is not None:
        near_value = sample_depth(good, near_xy)
        far_value = sample_depth(good, far_xy)
        # the pair only counts if its two points are clearly at different depths;
        # two spots on the same wall would just blow noise up into fake depth
        if abs(near_value - far_value) >= max(1e-6, 0.05 * abs(hi - lo)):
            use_pair = True
        else:
            print("normalize_depth: the near and far points are at almost the same depth, so using percentiles")

    sign = 1.0
    if use_pair and near_value < far_value:
        # the near point came out behind the far one, so turn the map around
        sign = -1.0
        good = -good
        near_value = -near_value
        far_value = -far_value
        lo, hi = -hi, -lo
        info["flipped"] = True

    if use_pair:
        info["mode"] = "calibration"
        # where the plain percentile stretch would put the two points
        far_pct = 0.0
        near_pct = 1.0
        if hi - lo > 1e-6:
            far_pct = min(max((far_value - lo) / (hi - lo), 0.0), 1.0)
            near_pct = min(max((near_value - lo) / (hi - lo), 0.0), 1.0)
        # push them out to the headroom limits
        xs = [far_value, near_value]
        ys = [min(headroom, far_pct), max(1.0 - headroom, near_pct)]
        if lo < far_value:
            xs.insert(0, lo)     # stuff behind the far point gets 0 to f
            ys.insert(0, 0.0)
        if hi > near_value:
            xs.append(hi)        # stuff in front of the near point gets n to 1
            ys.append(1.0)
    else:
        xs = [lo, hi]
        ys = [0.0, 1.0]

    if xs[-1] - xs[0] < 1e-6:
        # flat prediction, so there is no depth information: call it all "middle"
        depth = np.full(raw.shape, 0.5, dtype=np.float32)
        info["clipped_far"] = 0.0
        info["clipped_near"] = 0.0
    else:
        depth = np.interp(good, xs, ys).astype(np.float32)
        depth[~np.isfinite(raw)] = 0.0      # pixels the model gave no value for count as far
        # a pixel is clipped if it is past the last point that maps to 0
        # (or before the first point that maps to 1)
        far_x = xs[0]
        for i in range(len(xs)):
            if ys[i] <= 0.0:
                far_x = xs[i]
        near_x = xs[-1]
        for i in range(len(xs) - 1, -1, -1):
            if ys[i] >= 1.0:
                near_x = xs[i]
        info["clipped_far"] = float(np.mean(good < far_x))
        info["clipped_near"] = float(np.mean(good > near_x))

    # keep the points in the model's own units (undo the flip)
    info["raw_points"] = []
    info["depth_points"] = []
    for i in range(len(xs)):
        info["raw_points"].append(float(sign * xs[i]))
        info["depth_points"].append(float(ys[i]))
    return depth, info


def sample_depth(depth, xy, size=5):
    """Median depth in a small square around xy = (x, y) = (column, row)."""
    H, W = depth.shape
    x = int(round(xy[0]))
    y = int(round(xy[1]))
    if x < 0 or x >= W or y < 0 or y >= H:
        raise ValueError("point " + str(tuple(xy)) + " is outside the " + str(W) + "x" + str(H) + " image")
    half = size // 2
    patch = depth[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
    return float(np.median(patch))


def near_is_ahead(depth, near_xy, far_xy):
    """True if the point we know is near really comes out nearer than the far one."""
    return sample_depth(depth, near_xy) > sample_depth(depth, far_xy)


# ---------------------------------------------------------------- backwards and flat depth (CP3)

def sky_mask(rgb):
    """Pixels that look like open sky: in the top half, connected to the top
    edge, bright, smooth (almost no texture), and blue or colorless (white/gray)."""
    rgb = check_rgb(rgb)
    img = rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean = cv2.blur(gray, (9, 9))
    mean_sq = cv2.blur(gray * gray, (9, 9))
    texture = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    colorless = (img.max(axis=2) - img.min(axis=2)) < 0.12
    bluish = img[:, :, 2] > img[:, :, 0] + 0.02
    sky = (texture < 0.03) & (gray > 0.45) & (colorless | bluish)
    sky[rgb.shape[0] // 2:, :] = False
    # keep only the parts that touch the top edge
    count, labels = cv2.connectedComponents(sky.astype(np.uint8), connectivity=4)
    keep = np.zeros(sky.shape, bool)
    for label in np.unique(labels[0, :]):
        if label != 0:
            keep = keep | (labels == label)
    return keep


def direction_check(rgb, depth):
    """Does a normalized depth map (1 = near) look backwards?

    Two everyday rules:
        ground: the bottom of a photo is usually nearer than the top
        sky:    open sky is far away
    Each score says how much nearer the "should be far" part came out (the top
    fifth of the rows vs the bottom fifth, the sky vs everything else), so
    normal photos give negative scores. verdict is "backwards" when both rules
    are above BACKWARDS_LEVEL, "suspect" when one is, and "ok" otherwise.
    An upside-down photo breaks the ground rule on its own, which is why one
    rule alone never flips anything.
    """
    H = depth.shape[0]
    band = max(1, int(round(0.2 * H)))
    ground = float(np.median(depth[:band]) - np.median(depth[H - band:]))
    sky = sky_mask(rgb)
    sky_share = float(np.mean(sky))
    sky_score = None
    if sky_share >= 0.03 and sky_share <= 0.97:
        sky_score = float(np.median(depth[sky]) - np.median(depth[~sky]))
    votes = 0
    if ground > BACKWARDS_LEVEL:
        votes += 1
    if sky_score is not None and sky_score > BACKWARDS_LEVEL:
        votes += 1
    verdict = "ok"
    if votes == 1:
        verdict = "suspect"
    if votes == 2:
        verdict = "backwards"
    result = {"ground_score": round(ground, 3), "sky_score": None, "sky_share": round(sky_share, 3), "verdict": verdict}
    if sky_score is not None:
        result["sky_score"] = round(sky_score, 3)
    return result


def flatness(raw):
    """How much depth is in the scene, from the raw model output.

    relative_spread = (98th percentile - 2nd percentile) / the bigger of the
    two (in size). On our photos far things come out near 0, so a scene with
    a near and a far part gives close to 1, and output that is (almost) one
    value gives close to 0. contrast is the share of the 0-1 range we keep: 0
    below FLAT_SPREAD, 1 above FULL_SPREAD, a straight line in between.
    (Depth Anything makes up a slope even for a blank photo, so this alone
    can't spot one; photo_detail does that, see depth_from_raw.)
    """
    lo, hi = percentile_range(raw)
    level = max(abs(lo), abs(hi), 1e-6)
    spread = (hi - lo) / level
    contrast = (spread - FLAT_SPREAD) / (FULL_SPREAD - FLAT_SPREAD)
    contrast = min(max(contrast, 0.0), 1.0)
    return {"raw_p2": round(float(lo), 4), "raw_p98": round(float(hi), 4),
            "relative_spread": round(float(spread), 3), "contrast": float(contrast)}


def photo_detail(rgb):
    """Share of the photo's pixels that are edges (photo_edges): how much the model has to go on."""
    return float(np.mean(photo_edges(rgb)))


def photo_warnings(rgb):
    """Things about the photo itself that make depth unreliable, as plain sentences."""
    rgb = check_rgb(rgb)
    notes = []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < 2.0:
        notes.append("the photo is almost one flat color, so any depth for it is made up")
    if float(np.mean(gray < 10)) > 0.5:
        notes.append("more than half of the photo is nearly black")
    if float(np.mean(gray > 245)) > 0.5:
        notes.append("more than half of the photo is blown out (nearly white)")
    longest = max(rgb.shape[0], rgb.shape[1])
    if longest > 2500:
        notes.append("the photo is %d px on its longer side, so refinement will be slow (shrink it first)" % longest)
    return notes


def depth_from_raw(raw, rgb=None, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None, headroom=0.1,
                   flip="auto", flat_check=True, scale_known=True):
    """Raw model output -> normalized depth (H, W) float32 in [0, 1], 1 = near, plus an info dict.

    1. normalize_with_info: percentiles, or the near/far pair if you give one.
       NaN/inf from the model count as far.
    2. Backwards check (direction_check, needs rgb). flip="auto" turns the map
       around only when both rules agree, "always" always does, "never" only
       warns. Skipped when a near/far pair is given, since the pair already
       sets the direction.
    3. Flat check: depth for a scene with almost no depth, or for a photo with
       almost no detail, gets its contrast turned down instead of having noise
       or a made-up slope stretched into fake depth. Two signals, and the
       lower one wins: the raw spread (flatness(); only when scale_known, i.e.
       the raw numbers are the model's own and not a stretched PNG) and the
       photo's detail (photo_detail(); needs rgb). Skipped when a near/far
       pair is given.

    info keys: normalization, direction, flatness, warnings (plain sentences).
    """
    if flip not in ["auto", "always", "never"]:
        raise ValueError("flip should be 'auto', 'always' or 'never', got " + repr(flip))
    raw = np.asarray(raw, dtype=np.float32)
    notes = []
    bad = int(np.sum(~np.isfinite(raw)))
    if bad > 0:
        notes.append("%d pixels had no value from the model (NaN/inf) and were set to far" % bad)
    depth, norm_info = normalize_with_info(raw, low_pct, high_pct, near_xy, far_xy, headroom)
    info = {"normalization": norm_info, "direction": None, "flatness": None, "warnings": notes}
    calibrated = norm_info["mode"] == "calibration"

    if calibrated:
        info["direction"] = {"verdict": "set by the near/far pair", "flipped": norm_info["flipped"]}
    elif rgb is not None or flip == "always":
        check = {"verdict": "not checked (no photo)"}
        if rgb is not None:
            check = direction_check(rgb, depth)
        flipped = flip == "always" or (flip == "auto" and check["verdict"] == "backwards")
        if flipped:
            depth = (1.0 - depth).astype(np.float32)
        check["flipped"] = flipped
        if flipped and flip == "auto":
            notes.append("the depth looked backwards (the sky and the top of the photo came out near), so it was turned around")
        if check["verdict"] in ["suspect", "backwards"] and not flipped:
            reasons = []
            if check["ground_score"] > BACKWARDS_LEVEL:
                reasons.append("the top of the photo came out nearer than the bottom")
            if check["sky_score"] is not None and check["sky_score"] > BACKWARDS_LEVEL:
                reasons.append("the sky came out nearer than the rest")
            notes.append("the depth might be backwards (" + " and ".join(reasons) +
                         "); look at it, and if it is, pass a near/far pair or flip='always'")
        info["direction"] = check

    if flat_check and not calibrated:
        flat = {"raw_p2": None, "raw_p98": None, "relative_spread": None, "spread_contrast": 1.0,
                "edge_share": None, "detail_contrast": 1.0}
        if scale_known:
            spread = flatness(raw)
            flat["raw_p2"] = spread["raw_p2"]
            flat["raw_p98"] = spread["raw_p98"]
            flat["relative_spread"] = spread["relative_spread"]
            flat["spread_contrast"] = spread["contrast"]
        if rgb is not None:
            share = photo_detail(rgb)
            flat["edge_share"] = round(share, 4)
            detail = (share - LOW_DETAIL) / (FULL_DETAIL - LOW_DETAIL)
            flat["detail_contrast"] = min(max(detail, 0.0), 1.0)
        contrast = min(flat["spread_contrast"], flat["detail_contrast"])
        if contrast < 1.0:
            depth = (0.5 + (depth - 0.5) * contrast).astype(np.float32)
            if flat["detail_contrast"] < flat["spread_contrast"]:
                notes.append("the photo has almost no detail (edges on %.2f%% of it), so its depth is mostly the model's guess; "
                             "the depth contrast was turned down to %d%%" % (100 * flat["edge_share"], int(round(100 * contrast))))
            else:
                notes.append("the scene is almost flat (relative spread %.2f), so the depth contrast was turned down to %d%%"
                             % (flat["relative_spread"], int(round(100 * contrast))))
        flat["contrast"] = round(contrast, 3)
        flat["spread_contrast"] = round(flat["spread_contrast"], 3)
        flat["detail_contrast"] = round(flat["detail_contrast"], 3)
        info["flatness"] = flat
    return depth, info


def predict_depth(rgb, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None, headroom=0.1, flip="auto", flat_check=True):
    """Normalized relative depth for one photo: (H, W) float32, 1 = near.

    Runs the model (predict_raw) and then depth_from_raw: normalization, the
    backwards check and the flat check. For an unstable photo, pass near_xy
    and far_xy, (x, y) points you know are near and far, to calibrate with
    them. estimate_depth does all of this plus refinement and a report.
    """
    rgb = check_rgb(rgb)
    raw = predict_raw(rgb)
    depth, info = depth_from_raw(raw, rgb, low_pct, high_pct, near_xy, far_xy, headroom, flip, flat_check)
    for note in info["warnings"]:
        print("depth: " + note)
    check_depth(depth, rgb.shape)
    return depth


# ---------------------------------------------------------------- refinement

def default_radius(shape, divisor=80):
    """Filter radius that grows with the image: short side / divisor.

    CP2 uses short side / 80 (6 px at 480p, 9 px at 720p). CP1 used / 40,
    which sharpened edges a little more but also wiped out thin parts that are
    the same color as what is behind them (docs/depth_cp2.md).
    """
    return max(2, int(round(min(shape[0], shape[1]) / float(divisor))))


def _box(img, radius):
    """Mean over a (2r+1) x (2r+1) window."""
    k = 2 * radius + 1
    img = np.ascontiguousarray(img, dtype=np.float32)
    return cv2.boxFilter(img, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter(guide, src, radius, eps):
    """Color guided filter (He, Sun and Tang, 2010).

    guide is the photo as (H, W, 3) float32 in [0, 1], src is the depth map.
    Inside every window the output is a straight-line function of the photo's
    colors, so wherever the photo has an edge the depth can have a sharp edge
    too, and where the photo is flat the depth just gets smoothed. eps is how
    big a color change has to be before it counts as an edge.
    """
    H, W = src.shape
    mean_I = np.zeros((H, W, 3), np.float32)
    cov_Ip = np.zeros((H, W, 3), np.float32)
    mean_p = _box(src, radius)
    for c in range(3):
        mean_I[:, :, c] = _box(guide[:, :, c], radius)
        cov_Ip[:, :, c] = _box(guide[:, :, c] * src, radius) - mean_I[:, :, c] * mean_p

    # 3x3 color covariance in each window, plus eps on the diagonal
    sigma = np.zeros((H, W, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            v = _box(guide[:, :, i] * guide[:, :, j], radius) - mean_I[:, :, i] * mean_I[:, :, j]
            sigma[:, :, i, j] = v
            sigma[:, :, j, i] = v
    for i in range(3):
        sigma[:, :, i, i] += eps

    # per window: depth ~ a . color + b
    a = np.linalg.solve(sigma, cov_Ip[:, :, :, None])[:, :, :, 0]
    b = mean_p - (a * mean_I).sum(axis=2)

    mean_a = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        mean_a[:, :, c] = _box(a[:, :, c], radius)
    mean_b = _box(b, radius)
    return (mean_a * guide).sum(axis=2) + mean_b


def joint_bilateral(guide, src, radius, sigma_color, sigma_space=None):
    """Joint (cross) bilateral filter: average depth over nearby pixels that have
    a similar color in the photo, so smoothing stops at color edges.

    guide is the photo as (H, W, 3) float32 in [0, 1], src is the depth map.
    """
    if sigma_space is None:
        sigma_space = radius / 2.0
    H, W = src.shape
    step = max(1, radius // 6)     # skip some offsets on big radii to keep it quick
    pad_g = np.pad(guide, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    pad_s = np.pad(src, radius, mode="reflect")
    num = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    for dy in range(-radius, radius + 1, step):
        for dx in range(-radius, radius + 1, step):
            w_space = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma_space * sigma_space))
            g = pad_g[radius + dy:radius + dy + H, radius + dx:radius + dx + W]
            s = pad_s[radius + dy:radius + dy + H, radius + dx:radius + dx + W]
            color_diff = ((g - guide) ** 2).sum(axis=2)
            w = w_space * np.exp(-color_diff / (2.0 * sigma_color * sigma_color))
            num += w * s
            den += w
    return num / np.maximum(den, 1e-8)


def refine_depth(rgb, depth, method="bilateral", radius=None, sigma_color=0.1, iterations=2, eps=1e-3):
    """Edge-aware cleanup of a depth map, using the photo as the guide.

    The model predicts at about 518 px and we upsample, so its depth edges come
    out soft and can sit a few pixels off the real object boundary. Filtering
    with the full-resolution photo as the guide pulls the depth edges onto the
    color edges and smooths noise inside flat regions. One pass only partly
    fixes a soft edge, so by default we run the filter twice.

    method:
        "bilateral"  joint bilateral filter (default)
        "guided"     color guided filter: about 10x faster, but it copies photo
                     texture (hair, rock, printed text) into the depth
        "none"       returns a copy (for comparisons)
    Comparison on our photos: docs/depth_cp2.md.
    """
    rgb = check_rgb(rgb)
    check_depth(depth, rgb.shape)
    if method not in ["bilateral", "guided", "none"]:
        raise ValueError("method should be 'bilateral', 'guided' or 'none', got " + str(method))
    if method == "none":
        return depth.copy()
    if radius is None:
        radius = default_radius(depth.shape)
    guide = rgb.astype(np.float32) / 255.0
    out = depth
    for i in range(max(1, iterations)):
        if method == "guided":
            out = guided_filter(guide, out, radius, eps)
        else:
            out = joint_bilateral(guide, out, radius, sigma_color)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


def photo_edges(rgb, low=50, high=150):
    """Edge map of the photo: Canny on each color channel, combined.

    Doing each channel separately catches edges where only the color changes
    (say red against green of the same brightness), which plain gray Canny misses.
    """
    rgb = check_rgb(rgb)
    edges = np.zeros(rgb.shape[:2], np.uint8)
    for c in range(3):
        edges = np.maximum(edges, cv2.Canny(np.ascontiguousarray(rgb[:, :, c]), low, high))
    return edges > 0


def edge_alignment(rgb, depth, tol=2):
    """How well depth edges line up with photo edges, from 0 to 1.

    The share of the depth map's edge strength (gradient size) that sits within
    tol pixels of an edge in the photo. A sharp depth edge right on the object
    boundary scores near 1; a soft or shifted one spreads its strength away
    from the boundary and scores lower. Tiny gradients (noise) are ignored.

    It is only a rough check. It can't tell a real boundary from a texture
    edge (a logo, a highlight), and it doesn't notice when a depth edge
    disappears completely, so always look at the zoomed figures too.
    """
    k = 2 * tol + 1
    near_edge = cv2.dilate(photo_edges(rgb).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    big = float(np.percentile(mag, 99.5))
    if big <= 1e-6:
        return float("nan")
    strong = mag > 0.1 * big
    return float(mag[strong & near_edge].sum() / mag[strong].sum())


def mask_level(depth, near_xy=None, far_xy=None):
    """A depth cutoff for a quick subject mask: halfway between the depths at
    a near and a far point, or Otsu's threshold when no points are given."""
    if near_xy is not None and far_xy is not None:
        return 0.5 * (sample_depth(depth, near_xy) + sample_depth(depth, far_xy))
    level, unused = cv2.threshold(depth_to_gray(depth), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(level) / 255.0


def depth_mask(depth, level):
    """Quick subject mask: True where depth >= level.

    Only for checking how refinement moves the mask edge. The real portrait
    mask is Nikhil's make_subject_alpha.
    """
    return depth >= level


def mask_change(before, after):
    """How much a mask changed: (share of `before` still in `after`,
    pixels new in `after` as a share of `before`)."""
    total = max(1, int(before.sum()))
    kept = float((before & after).sum()) / total
    added = float((after & ~before).sum()) / total
    return kept, added


# ---------------------------------------------------------------- shared depth cache (CP3)

def photo_sha1(path):
    """Fingerprint of a photo file, so a cache entry can tell if the photo changed."""
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def cache_paths(cache_dir, photo_path):
    """<cache_dir>/<photo name>_raw16.png and <photo name>_raw.json"""
    stem = os.path.splitext(os.path.basename(photo_path))[0]
    return os.path.join(cache_dir, stem + "_raw16.png"), os.path.join(cache_dir, stem + "_raw.json")


def instability_scores(unstable, low):
    """How shaky the depth is, from the disagreement between the photo and its mirror image.

    mean: average disagreement as a share of the depth range (2nd to 98th percentile).
    share_over_5pct: share of pixels that disagree by more than 5% of the range.
    """
    lo, hi = percentile_range(low)
    scale = max(hi - lo, 1e-6)
    rel = np.nan_to_num(unstable) / scale
    return {"mean": round(float(np.mean(rel)), 4), "share_over_5pct": round(float(np.mean(rel > 0.05)), 4)}


def instability_warning(scores):
    """A warning sentence if too much of the depth changes when the photo is mirrored, else None."""
    if scores is None or scores["share_over_5pct"] <= UNSTABLE_WARN:
        return None
    return ("%d%% of the depth changed by more than 5%% of its range when the photo was mirrored, "
            "so the model is unsure about those parts" % int(round(100 * scores["share_over_5pct"])))


def save_raw_cache(cache_dir, photo_path, low, unstable=None):
    """Save the model's low-res output for a photo so everyone gets the same depth.

    The values are stretched to 16 bits (65536 levels) and the real min and
    max go in the json, so load_raw_cache gets the model's own numbers back.
    Saving at the model's resolution means it works for any working size.
    """
    os.makedirs(cache_dir, exist_ok=True)
    png_path, json_path = cache_paths(cache_dir, photo_path)
    clean = np.nan_to_num(np.asarray(low, dtype=np.float32))
    cv2.imwrite(png_path, raw_to_uint16(clean))
    info = {
        "photo": os.path.basename(photo_path),
        "sha1": photo_sha1(photo_path),
        "raw_min": float(clean.min()),
        "raw_max": float(clean.max()),
        "size": [int(clean.shape[1]), int(clean.shape[0])],
        "tta": unstable is not None,
        "instability": None,
        "model": model_info(),
        "made": time.strftime("%Y-%m-%d %H:%M"),
    }
    if unstable is not None:
        info["instability"] = instability_scores(unstable, clean)
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)
    return png_path


def load_raw_cache(cache_dir, photo_path):
    """(low, info) for a photo from the cache, or (None, reason) if there's no usable entry."""
    png_path, json_path = cache_paths(cache_dir, photo_path)
    if not os.path.exists(png_path) or not os.path.exists(json_path):
        return None, "no cached depth for " + os.path.basename(photo_path) + " in " + cache_dir
    with open(json_path) as f:
        info = json.load(f)
    if os.path.exists(photo_path) and info.get("sha1") != photo_sha1(photo_path):
        return None, "the photo changed since its depth was cached, so the cache was skipped"
    img = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16 or img.ndim != 2:
        return None, "could not read " + png_path + " as a 16-bit depth image"
    low = info["raw_min"] + img.astype(np.float32) / 65535.0 * (info["raw_max"] - info["raw_min"])
    return low.astype(np.float32), info


def get_raw(rgb, photo_path=None, cache_dir=None, save_cache=False, tta=None):
    """Raw model output at the photo's size, from the shared cache when possible.

    Returns (raw, info, unstable). info["source"] is "cache" or "model".
    unstable is the full-size disagreement map from the mirror run (None when
    the cache was used or tta is off). The cache is skipped if the photo file
    changed or the photo's shape (aspect ratio) doesn't match.
    """
    rgb = check_rgb(rgb)
    H, W = rgb.shape[:2]
    info = {"source": None, "cache_file": None, "scale_known": True, "tta": None, "instability": None}
    start = time.time()
    if cache_dir and photo_path:
        low, cached = load_raw_cache(cache_dir, photo_path)
        if low is not None:
            cached_aspect = low.shape[1] / float(low.shape[0])
            aspect = W / float(H)
            if abs(cached_aspect - aspect) <= 0.03 * aspect:
                info["source"] = "cache"
                info["cache_file"] = cache_paths(cache_dir, photo_path)[0]
                info["model"] = cached.get("model")
                info["tta"] = cached.get("tta")
                info["instability"] = cached.get("instability")
                raw = upsample_raw(low, rgb.shape)
                info["seconds"] = round(time.time() - start, 3)
                return raw, info, None
            info["cache_note"] = "the cached depth has a different shape than this photo, so the cache was skipped"
        else:
            info["cache_note"] = cached
    if min(H, W) < 16:
        raise ValueError("the photo is only %dx%d pixels, too small for the depth model" % (W, H))
    try:
        low, unstable = predict_raw_lowres(rgb, tta)
    except ImportError as err:
        if info.get("cache_note"):
            raise ImportError(str(err) + ". Also, " + info["cache_note"])
        raise
    info["source"] = "model"
    info["model"] = model_info()
    info["tta"] = unstable is not None
    if unstable is not None:
        info["instability"] = instability_scores(unstable, low)
    if save_cache and cache_dir and photo_path:
        info["cache_file"] = save_raw_cache(cache_dir, photo_path, low, unstable)
    raw = upsample_raw(low, rgb.shape)
    full_unstable = None
    if unstable is not None:
        full_unstable = upsample_raw(unstable, rgb.shape)
    info["seconds"] = round(time.time() - start, 3)
    return raw, info, full_unstable


def estimate_depth(rgb, photo_path=None, cache_dir=None, save_cache=False, method="bilateral",
                   near_xy=None, far_xy=None, flip="auto", flat_check=True, tta=None):
    """One call for the pipeline (main.py): returns (depth, info).

    depth: (H, W) float32 in [0, 1], 1 = near, same size as rgb, refined.
    info:  a dict for metadata.json: where the raw depth came from (the model
           or the shared cache), model and weights version, device, the
           normalization, the backwards / flat / stability checks, refinement
           settings, timings, and a list of plain-English warnings.

    With photo_path and cache_dir (the team's is data/depth), a saved model
    output for that photo is used when there is one, so everyone gets the
    exact same depth and torch isn't needed. save_cache=True writes one after
    running the model.
    """
    start = time.time()
    rgb = check_rgb(rgb)
    notes = photo_warnings(rgb)
    raw, raw_info, unstable = get_raw(rgb, photo_path, cache_dir, save_cache, tta)
    depth, info = depth_from_raw(raw, rgb, near_xy=near_xy, far_xy=far_xy, flip=flip,
                                 flat_check=flat_check, scale_known=raw_info["scale_known"])
    for note in info["warnings"]:
        notes.append(note)
    shaky_note = instability_warning(raw_info.get("instability"))
    if shaky_note is not None:
        notes.append(shaky_note)
    refine_start = time.time()
    depth = refine_depth(rgb, depth, method=method)
    check_depth(depth, rgb.shape)
    radius = None
    if method != "none":
        radius = default_radius(depth.shape)
    info["raw"] = raw_info
    info["refinement"] = {"method": method, "radius": radius, "sigma_color": 0.1, "iterations": 2}
    info["size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    info["warnings"] = notes
    info["interface_version"] = INTERFACE_VERSION
    info["seconds"] = {"raw": raw_info["seconds"], "refine": round(time.time() - refine_start, 3),
                       "total": round(time.time() - start, 3)}
    return depth, info


# ---------------------------------------------------------------- files

def load_photo(path, max_side=0):
    """Read a photo as RGB uint8 (OpenCV reads BGR, so we convert).

    Grayscale and RGBA files come out as 3-channel RGB, 16-bit files as 8-bit,
    and phone photos get turned the right way up from their EXIF orientation
    (cv2.imread does all of that). If max_side > 0 the photo is shrunk so its
    longer side is at most max_side. Returns (rgb, scale); multiply original
    pixel coordinates by scale to get coordinates in the returned image.
    """
    if not os.path.exists(path):
        raise FileNotFoundError("no such file: " + path)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        ext = os.path.splitext(path)[1].lower()
        if ext in [".heic", ".heif"]:
            raise FileNotFoundError("could not read " + path + ": OpenCV can't open HEIC photos, export it as JPG first")
        raise FileNotFoundError("could not read " + path + " (is it an image file?)")
    if min(bgr.shape[0], bgr.shape[1]) < 16:
        raise ValueError(path + " is only %dx%d pixels, too small to use" % (bgr.shape[1], bgr.shape[0]))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = 1.0
    longest = max(rgb.shape[0], rgb.shape[1])
    if max_side and longest > max_side:
        scale = max_side / float(longest)
        size = (int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb, scale


def depth_to_gray(depth):
    """Depth as a uint8 image, near = white."""
    return (np.clip(depth, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def raw_to_unit(raw):
    """Plain min/max stretch of the raw model output to [0, 1], only for viewing."""
    raw = np.nan_to_num(np.asarray(raw, dtype=np.float32))
    lo = float(raw.min())
    hi = float(raw.max())
    if hi - lo < 1e-6:
        return np.zeros(raw.shape, np.float32)
    return ((raw - lo) / (hi - lo)).astype(np.float32)


def save_depth(depth, path):
    """Save the exact float32 map so teammates can load it without torch."""
    np.save(path, depth.astype(np.float32))


def load_depth(path):
    depth = np.load(path).astype(np.float32)
    check_depth(depth)
    return depth


def save_rgb(rgb, path):
    # compression 9 = smallest PNG (still lossless), so committed figures stay small
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def depth_to_color(depth):
    """Depth as an RGB image with the inferno colormap (near = bright)."""
    bgr = cv2.applyColorMap(depth_to_gray(depth), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def raw_to_uint16(raw):
    """Raw model output stretched to 16 bits, so a later run can reuse it with --raw-from."""
    return (raw_to_unit(raw) * 65535.0 + 0.5).astype(np.uint16)


def load_cached_raw(folder, stem, shape):
    """Raw model output saved by an earlier run, resized to shape (H, W).

    This lets us redo normalization, refinement and the figures without running
    the model. It looks for <stem>_depth_raw16.png or <stem>_depth_raw.png (the
    names in docs/figures) and <stem>/depth_raw16.png or <stem>/depth_raw.png
    (the names in outputs/depth). The saved maps are min/max stretched, which is
    fine because normalization doesn't care about the scale of the values.
    8-bit files only keep 256 levels, so 16-bit is used when it's there.
    Returns (raw, path).
    """
    names = [stem + "_depth_raw16.png", os.path.join(stem, "depth_raw16.png"),
             stem + "_depth_raw.png", os.path.join(stem, "depth_raw.png")]
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3:
            img = img[:, :, 0]
        raw = img.astype(np.float32) / float(np.iinfo(img.dtype).max)
        if raw.shape != tuple(shape[:2]):
            raw = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return raw, path
    raise FileNotFoundError("no saved raw depth for " + stem + " in " + folder)


# ---------------------------------------------------------------- figures

def strongest_edge_box(depth, size):
    """(x0, y0, x1, y1) of a size x size square around the strongest depth edge."""
    H, W = depth.shape
    size = min(size, H, W)
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), size / 6.0)
    y, x = np.unravel_index(int(np.argmax(mag)), mag.shape)
    half = size // 2
    x0 = min(max(0, x - half), W - size)
    y0 = min(max(0, y - half), H - size)
    return int(x0), int(y0), int(x0 + size), int(y0 + size)


def _strip(width, text, height=24):
    """A white strip with one line of text, for labels and captions."""
    strip = np.full((height, width, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    # shrink the text a bit if it doesn't fit
    while scale > 0.3 and cv2.getTextSize(text, font, scale, 1)[0][0] > width - 8:
        scale -= 0.05
    cv2.putText(strip, text, (4, height - 7), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def _tile_height(shape, tile_h, min_w=220):
    """tile_h, or taller if needed so the tile is at least min_w wide (room for captions)."""
    h, w = shape[:2]
    return min(3 * tile_h, max(tile_h, int(np.ceil(min_w * h / float(w)))))


def _tile(img, label, tile_h, captions=None):
    """Resize to tile_h tall, with a label strip on top and optional caption strips below."""
    if img.ndim == 2:
        img = np.dstack([img, img, img])
    h, w = img.shape[:2]
    new_w = max(1, int(round(w * tile_h / float(h))))
    if tile_h > h:
        interp = cv2.INTER_NEAREST     # zoomed crops: keep pixels crisp so edges are honest
    else:
        interp = cv2.INTER_AREA
    parts = [_strip(new_w, label), cv2.resize(img, (new_w, tile_h), interpolation=interp)]
    if captions is not None:
        for text in captions:
            parts.append(_strip(new_w, text))
    return np.vstack(parts)


def _row(tiles, gap=6):
    pieces = []
    for i in range(len(tiles)):
        if i > 0:
            pieces.append(np.full((tiles[i].shape[0], gap, 3), 255, np.uint8))
        pieces.append(tiles[i])
    return np.hstack(pieces)


def _stack(rows, gap=10):
    width = 0
    for r in rows:
        width = max(width, r.shape[1])
    pieces = []
    for i in range(len(rows)):
        r = rows[i]
        if r.shape[1] < width:
            r = np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)])
        if i > 0:
            pieces.append(np.full((gap, width, 3), 255, np.uint8))
        pieces.append(r)
    return np.vstack(pieces)


def make_comparison(rgb, maps, zooms=None, edge_map=None, tile_h=240):
    """Photo + each depth map on top, then one row per zoom box with the same
    crop from every map, so edges are easy to compare side by side.

    maps is a list of (label, depth). zooms is a list of ((x0, y0, x1, y1), label)
    in image pixels; without it we zoom on the strongest depth edge.
    """
    if zooms is None or len(zooms) == 0:
        if edge_map is None:
            edge_map = maps[0][1]
        size = max(32, min(edge_map.shape) // 4)
        zooms = [(strongest_edge_box(edge_map, size), "strongest depth edge")]

    marked = rgb.copy()
    thick = max(2, rgb.shape[1] // 300)
    for i in range(len(zooms)):
        x0, y0, x1, y1 = zooms[i][0]
        cv2.rectangle(marked, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (0, 255, 255), thick)
        cv2.putText(marked, str(i + 1), (int(x0) + 6, int(y0) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)

    colored = []
    for label, d in maps:
        colored.append((label, depth_to_color(d)))
    top_h = _tile_height(rgb.shape, tile_h)
    top = [_tile(marked, "photo", top_h)]
    for label, c in colored:
        top.append(_tile(c, label, top_h))
    rows = [_row(top)]
    for i in range(len(zooms)):
        x0, y0, x1, y1 = zooms[i][0]
        zoom_h = _tile_height((y1 - y0, x1 - x0), tile_h)
        crops = [_tile(rgb[y0:y1, x0:x1], "photo", zoom_h)]
        for label, c in colored:
            crops.append(_tile(c[y0:y1, x0:x1], label, zoom_h))
        crop_row = _row(crops)
        rows.append(np.vstack([_strip(crop_row.shape[1], "zoom " + str(i + 1) + ": " + zooms[i][1], 26), crop_row]))
    return _stack(rows)


def make_normalization_figure(rgb, raw, pair=None, low_pct=2.0, high_pct=98.0, headroom=0.1, tile_h=240):
    """Photo + the same raw depth normalized a few ways: plain min/max,
    percentiles (our default) and, if pair is given, the near/far pair with no
    headroom and with headroom. Under each one: how many pixels got clipped
    flat to 0 or 1, and how far apart the near and far points ended up
    (bigger = more visible portrait blur and parallax between them).
    Returns (figure, summary) where summary has those numbers for each option.
    """
    options = [("plain min/max", raw_to_unit(raw), 0.0, 0.0)]
    d, info = normalize_with_info(raw, low_pct, high_pct)
    options.append(("percentile %g-%g (default)" % (low_pct, high_pct), d, info["clipped_far"], info["clipped_near"]))
    if pair is not None:
        names = ["near/far pair, no headroom", "near/far pair, %g%% headroom" % (100.0 * headroom)]
        rooms = [0.0, headroom]
        for i in range(2):
            d, info = normalize_with_info(raw, low_pct, high_pct, pair[0], pair[1], rooms[i])
            name = names[i]
            if info["mode"] != "calibration":
                name += " (not used)"
            options.append((name, d, info["clipped_far"], info["clipped_near"]))

    marked = rgb.copy()
    if pair is not None:
        r = max(6, rgb.shape[1] // 60)
        letters = ["N", "F"]
        colors = [(0, 255, 0), (255, 60, 60)]
        for i in range(2):
            xy = (int(round(pair[i][0])), int(round(pair[i][1])))
            cv2.circle(marked, xy, r, colors[i], max(2, r // 3))
            cv2.putText(marked, letters[i], (xy[0] + r + 4, xy[1] + r), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colors[i], 3, cv2.LINE_AA)
        photo_caps = ["N = near point", "F = far point"]
    else:
        photo_caps = ["", ""]
    top_h = _tile_height(rgb.shape, tile_h)
    tiles = [_tile(marked, "photo", top_h, photo_caps)]
    summary = []
    for name, d, far_clip, near_clip in options:
        caps = ["clipped: %.1f%% far, %.1f%% near" % (100.0 * far_clip, 100.0 * near_clip)]
        row = {"name": name, "clipped_far": round(far_clip, 4), "clipped_near": round(near_clip, 4)}
        if pair is not None:
            gap = sample_depth(d, pair[0]) - sample_depth(d, pair[1])
            caps.append("N - F gap: %.2f" % gap)
            row["near_far_gap"] = round(gap, 3)
        else:
            caps.append("")
        tiles.append(_tile(depth_to_color(d), name, top_h, caps))
        summary.append(row)
    return _row(tiles), summary


def mask_overlay(rgb, mask):
    """Photo with the mask tinted green and its outline drawn in yellow."""
    out = rgb.astype(np.float32)
    out[mask] = 0.6 * out[mask] + 0.4 * np.array([0.0, 255.0, 0.0], np.float32)
    m = mask.astype(np.uint8)
    outline = (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    out[outline] = [255.0, 255.0, 0.0]
    return np.clip(out, 0, 255).astype(np.uint8)


def _mask_tile(rgb, mask, label, tile_h, captions=None):
    """Resize the photo and the mask to tile size first, then draw the mask,
    so the outline stays one crisp pixel wide."""
    h, w = mask.shape
    new_w = max(1, int(round(w * tile_h / float(h))))
    if tile_h > h:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA
    small = cv2.resize(np.ascontiguousarray(rgb), (new_w, tile_h), interpolation=interp)
    small_mask = cv2.resize(mask.astype(np.uint8), (new_w, tile_h), interpolation=cv2.INTER_NEAREST) > 0
    return _tile(mask_overlay(small, small_mask), label, tile_h, captions)


def make_mask_figure(rgb, maps, level, zooms=None, note="", tile_h=240):
    """Where a quick subject mask (depth >= level) ends up with each depth map:
    the whole photo on top, then one row per zoom box."""
    top_h = _tile_height(rgb.shape, tile_h)
    top = []
    for label, d in maps:
        mask = depth_mask(d, level)
        share = 100.0 * float(np.mean(mask))
        top.append(_mask_tile(rgb, mask, label, top_h, ["mask: %.1f%% of the photo" % share]))
    top_row = _row(top)
    header = "mask = depth >= %.2f" % level
    if note:
        header += " (" + note + ")"
    rows = [np.vstack([_strip(top_row.shape[1], header, 26), top_row])]
    if zooms is not None:
        for i in range(len(zooms)):
            x0, y0, x1, y1 = zooms[i][0]
            zoom_h = _tile_height((y1 - y0, x1 - x0), tile_h)
            crops = []
            for label, d in maps:
                crops.append(_mask_tile(rgb[y0:y1, x0:x1], depth_mask(d[y0:y1, x0:x1], level), label, zoom_h))
            crop_row = _row(crops)
            rows.append(np.vstack([_strip(crop_row.shape[1], "zoom " + str(i + 1) + ": " + zooms[i][1], 26), crop_row]))
    return _stack(rows)


def make_check_figure(rgb, depth, unstable_share=None, lines=None, tile_h=240):
    """Photo, final depth and (if there is one) the mirror-run disagreement
    map, with a few lines of checks and warnings underneath.

    unstable_share is the disagreement as a share of the raw depth range;
    it shows fully bright at 10% or more.
    """
    top_h = _tile_height(rgb.shape, tile_h)
    tiles = [_tile(rgb, "photo", top_h), _tile(depth_to_color(depth), "depth (near = bright)", top_h)]
    if unstable_share is not None:
        shown = np.clip(unstable_share / 0.1, 0.0, 1.0).astype(np.float32)
        tiles.append(_tile(depth_to_color(shown), "photo vs mirror (bright = 10%+)", top_h))
    row = _row(tiles)
    parts = [row]
    if lines is not None:
        for text in lines:
            parts.append(_strip(row.shape[1], text))
    return np.vstack(parts)


# ---------------------------------------------------------------- command line

def main(argv=None):
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser(description="Depth maps and comparison figures (src/depth.py).")
    parser.add_argument("--input", nargs="+", required=True, help="one or more photos")
    parser.add_argument("--out", default=os.path.join("outputs", "depth"), help="output folder")
    parser.add_argument("--max-side", type=int, default=960, help="shrink so the longer side is at most this (0 = keep size)")
    parser.add_argument("--low-pct", type=float, default=2.0, help="raw percentile that maps to 0 (far)")
    parser.add_argument("--high-pct", type=float, default=98.0, help="raw percentile that maps to 1 (near)")
    parser.add_argument("--calibrate", action="store_true", help="normalize with the first near/far pair from --labels")
    parser.add_argument("--headroom", type=float, default=0.1, help="depth range saved past the near/far pair when calibrating")
    parser.add_argument("--method", default="bilateral", choices=["bilateral", "guided", "none"], help="refinement used for depth.png / depth.npy")
    parser.add_argument("--radius", type=int, default=None, help="refinement radius in px (default: short side / 80)")
    parser.add_argument("--eps", type=float, default=1e-3, help="guided filter edge threshold")
    parser.add_argument("--iterations", type=int, default=2, help="refinement passes")
    parser.add_argument("--labels", default=None, help="json of hand-picked near/far points (see docs/depth_notes.md)")
    parser.add_argument("--zooms", default=None, help="json of boxes to zoom on in the figures")
    parser.add_argument("--mask-level", type=float, default=None, help="depth cutoff for depth_mask.png (default: halfway between the first near/far pair, or Otsu)")
    parser.add_argument("--raw-from", default=None, help="folder with saved raw model output, so the model doesn't run")
    parser.add_argument("--cache-dir", default=None, help="shared depth cache (the team's is data/depth): used when it has the photo")
    parser.add_argument("--save-cache", action="store_true", help="write the model output into --cache-dir")
    parser.add_argument("--no-tta", action="store_true", help="run the model once instead of also on the mirrored photo")
    parser.add_argument("--flip", default="auto", choices=["auto", "always", "never"], help="what to do with depth that looks backwards")
    parser.add_argument("--no-flat-check", action="store_true", help="always stretch to the full 0-1 range, even for flat scenes")
    args = parser.parse_args(argv)

    labels = {}
    if args.labels:
        with open(args.labels) as f:
            labels = json.load(f)
    zoom_boxes = {}
    if args.zooms:
        with open(args.zooms) as f:
            zoom_boxes = json.load(f)

    for path in args.input:
        try:
            _one_photo(path, args, labels, zoom_boxes)
        except Exception:
            import traceback
            traceback.print_exc()
            print("depth: skipped " + path + " because of the error above")


def _one_photo(path, args, labels, zoom_boxes):
    """Everything main() does for one photo."""
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        rgb, scale = load_photo(path, args.max_side)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    H, W = rgb.shape[:2]

    start = time.time()
    unstable = None
    if args.raw_from:
        raw, raw_path = load_cached_raw(args.raw_from, name, rgb.shape)
        raw_info = {"source": "saved file " + raw_path, "cache_file": None, "scale_known": False,
                    "tta": None, "instability": None, "model": None}
    else:
        tta = None
        if args.no_tta:
            tta = False
        raw, raw_info, unstable = get_raw(rgb, path, args.cache_dir, args.save_cache, tta)
    model_seconds = time.time() - start

    # hand-picked near/far points and zoom boxes, scaled to the working size
    pairs = []
    for item in labels.get(os.path.basename(path), []):
        near = (item["near"][0] * scale, item["near"][1] * scale)
        far = (item["far"][0] * scale, item["far"][1] * scale)
        inside = True
        for x, y in [near, far]:
            if x < 0 or y < 0 or x > W - 1 or y > H - 1:
                inside = False
        if not inside:
            print("skipping a near/far pair that is outside the photo (was the photo resized?):", item)
            continue
        pairs.append((near, far, item.get("note", "")))
    zooms = []
    for item in zoom_boxes.get(os.path.basename(path), []):
        x0 = min(max(0, int(round(item["box"][0] * scale))), W)
        y0 = min(max(0, int(round(item["box"][1] * scale))), H)
        x1 = min(max(0, int(round(item["box"][2] * scale))), W)
        y1 = min(max(0, int(round(item["box"][3] * scale))), H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            print("skipping a zoom box that is outside the photo:", item["box"])
            continue
        zooms.append(((x0, y0, x1, y1), item.get("label", "")))

    near_xy = None
    far_xy = None
    if args.calibrate and len(pairs) > 0:
        near_xy = pairs[0][0]
        far_xy = pairs[0][1]
    norm, depth_info = depth_from_raw(raw, rgb, args.low_pct, args.high_pct, near_xy, far_xy, args.headroom,
                                      args.flip, not args.no_flat_check, raw_info["scale_known"])
    norm_info = depth_info["normalization"]
    notes = photo_warnings(rgb)
    for note in depth_info["warnings"]:
        notes.append(note)
    shaky = raw_info.get("instability")
    shaky_note = instability_warning(shaky)
    if shaky_note is not None:
        notes.append(shaky_note)

    radius = args.radius
    if radius is None:
        radius = default_radius(norm.shape)
    cp1_radius = default_radius(norm.shape, 40)
    start = time.time()
    bilateral = refine_depth(rgb, norm, method="bilateral", radius=radius, iterations=args.iterations)
    bilateral_seconds = time.time() - start
    bilateral_cp1 = refine_depth(rgb, norm, method="bilateral", radius=cp1_radius, iterations=args.iterations)
    start = time.time()
    guided = refine_depth(rgb, norm, method="guided", radius=radius, iterations=args.iterations, eps=args.eps)
    guided_seconds = time.time() - start
    if args.method == "bilateral":
        final = bilateral
    elif args.method == "guided":
        final = guided
    else:
        final = norm

    cv2.imwrite(os.path.join(out_dir, "depth_raw.png"), depth_to_gray(raw_to_unit(raw)))
    cv2.imwrite(os.path.join(out_dir, "depth_raw16.png"), raw_to_uint16(raw))
    cv2.imwrite(os.path.join(out_dir, "depth_normalized.png"), depth_to_gray(norm))
    cv2.imwrite(os.path.join(out_dir, "depth_bilateral.png"), depth_to_gray(bilateral))
    cv2.imwrite(os.path.join(out_dir, "depth_guided.png"), depth_to_gray(guided))
    cv2.imwrite(os.path.join(out_dir, "depth.png"), depth_to_gray(final))
    save_rgb(depth_to_color(final), os.path.join(out_dir, "depth_color.png"))
    save_depth(final, os.path.join(out_dir, "depth.npy"))

    # figure 1: raw vs normalized vs the two refinements
    maps = [("raw model output", raw_to_unit(raw)), ("normalized", norm),
            ("joint bilateral r=%d" % radius, bilateral), ("guided filter r=%d" % radius, guided)]
    save_rgb(make_comparison(rgb, maps, zooms, edge_map=norm), os.path.join(out_dir, "depth_comparison.png"))

    # figure 2: normalization options
    first_pair = None
    if len(pairs) > 0:
        first_pair = (pairs[0][0], pairs[0][1])
    norm_figure, norm_options = make_normalization_figure(rgb, raw, first_pair, args.low_pct, args.high_pct, args.headroom)
    save_rgb(norm_figure, os.path.join(out_dir, "depth_normalization.png"))

    # figure 3: where a quick depth-threshold mask ends up with each map
    if args.mask_level is not None:
        level = args.mask_level
        level_from = "set with --mask-level"
    elif first_pair is not None:
        level = mask_level(norm, first_pair[0], first_pair[1])
        level_from = "halfway between the near and far points"
    else:
        level = mask_level(norm)
        level_from = "Otsu threshold"
    mask_maps = [("normalized", norm), ("joint bilateral r=%d" % radius, bilateral),
                 ("joint bilateral r=%d (CP1)" % cp1_radius, bilateral_cp1), ("guided filter r=%d" % radius, guided)]
    save_rgb(make_mask_figure(rgb, mask_maps, level, zooms, level_from), os.path.join(out_dir, "depth_mask.png"))

    # figure 4: the CP3 checks for this photo
    check_lines = ["depth from: " + str(raw_info["source"]) + ", mirror averaging: " + str(raw_info.get("tta"))]
    if depth_info["direction"] is not None:
        check_lines.append("backwards check: " + str(depth_info["direction"].get("verdict")) +
                           " (ground %s, sky %s)" % (depth_info["direction"].get("ground_score"), depth_info["direction"].get("sky_score")))
    if depth_info["flatness"] is not None:
        flat = depth_info["flatness"]
        spread_text = "n/a"
        if flat["relative_spread"] is not None:
            spread_text = "%.2f" % flat["relative_spread"]
        check_lines.append("flat check: relative spread %s, edges on %.1f%% of the photo, contrast kept %d%%" % (
            spread_text, 100.0 * flat["edge_share"], int(round(100 * flat["contrast"]))))
    if shaky is not None:
        check_lines.append("photo vs mirror: mean change %.3f, %.1f%% of pixels changed by over 5%%" % (shaky["mean"], 100.0 * shaky["share_over_5pct"]))
    for note in notes:
        check_lines.append("warning: " + note)
    unstable_share = None
    if unstable is not None:
        raw_lo, raw_hi = percentile_range(raw)
        unstable_share = unstable / max(raw_hi - raw_lo, 1e-6)
    save_rgb(make_check_figure(rgb, final, unstable_share, check_lines), os.path.join(out_dir, "depth_check.png"))

    named = [("normalized", norm), ("joint_bilateral", bilateral),
             ("joint_bilateral_cp1_radius", bilateral_cp1), ("guided", guided)]
    whole = {}
    mask_share = {}
    for key, d in named:
        whole[key] = round(edge_alignment(rgb, d), 3)
        mask_share[key] = round(float(np.mean(depth_mask(d, level))), 4)
    zoom_scores = []
    for box, label in zooms:
        x0, y0, x1, y1 = box
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        before = depth_mask(norm[y0:y1, x0:x1], level)
        score = {"label": label, "box": list(box), "edge_alignment": {}, "mask_kept": {}, "mask_added": {}}
        for key, d in named:
            part = np.ascontiguousarray(d[y0:y1, x0:x1])
            score["edge_alignment"][key] = round(edge_alignment(crop, part), 3)
            if key != "normalized":
                kept, added = mask_change(before, depth_mask(part, level))
                score["mask_kept"][key] = round(kept, 3)
                score["mask_added"][key] = round(added, 3)
        zoom_scores.append(score)

    checks = []
    for near, far, note in pairs:
        checks.append({
            "near": [round(near[0], 1), round(near[1], 1)],
            "far": [round(far[0], 1), round(far[1], 1)],
            "note": note,
            "gap_normalized": round(sample_depth(norm, near) - sample_depth(norm, far), 3),
            "normalized_ok": near_is_ahead(norm, near, far),
            "bilateral_ok": near_is_ahead(bilateral, near, far),
            "guided_ok": near_is_ahead(guided, near, far),
            "refined_ok": near_is_ahead(final, near, far),
        })

    meta = {
        "input": path,
        "interface_version": INTERFACE_VERSION,
        "raw": raw_info,
        "working_size": [int(W), int(H)],
        "scale_from_original": scale,
        "model": raw_info.get("model") or model_info(),
        "normalization": norm_info,
        "normalization_options": norm_options,
        "direction": depth_info["direction"],
        "flatness": depth_info["flatness"],
        "refinement": {"saved_method": args.method, "radius": radius, "cp1_radius": cp1_radius,
                       "eps": args.eps, "sigma_color": 0.1, "iterations": args.iterations},
        "edge_alignment": whole,
        "mask": {"level": round(level, 4), "level_from": level_from, "share_of_photo": mask_share},
        "zooms": zoom_scores,
        "seconds": {"model_or_load": round(model_seconds, 3), "bilateral": round(bilateral_seconds, 3),
                    "guided": round(guided_seconds, 3)},
        "near_far_checks": checks,
        "warnings": notes,
    }
    with open(os.path.join(out_dir, "depth_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    line = "%s: %dx%d, %s (clipped %.1f%% far, %.1f%% near), edge alignment %.2f -> %.2f bilateral / %.2f guided" % (
        name, W, H, norm_info["mode"], 100.0 * norm_info["clipped_far"], 100.0 * norm_info["clipped_near"],
        whole["normalized"], whole["joint_bilateral"], whole["guided"])
    if len(checks) > 0:
        good = 0
        for item in checks:
            if item["refined_ok"]:
                good += 1
        line += ", near/far %d/%d correct" % (good, len(checks))
    line += ", from " + str(raw_info["source"])
    print(line)
    for note in notes:
        print("    warning: " + note)


if __name__ == "__main__":
    main()
