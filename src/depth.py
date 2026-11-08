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

Make depth maps for some photos:
    python -m src.depth --input data/input/photo01.jpg data/input/photo02.jpg
"""

import os

import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# Exact weights version. None = latest. After a run, copy "weights_commit" from
# depth_meta.json here so everyone loads the exact same weights.
MODEL_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"

# The model is loaded the first time we need it, so importing this file (or
# using refine_depth / load_depth on cached maps) does not need torch at all.
_model = None
_processor = None
_device = None


# ---------------------------------------------------------------- checks

def check_rgb(rgb):
    """Return rgb as (H, W, 3) uint8, or raise a clear error.

    Float images are accepted too: values in [0, 1] get scaled by 255,
    bigger values are treated as already being 0-255.
    """
    if not isinstance(rgb, np.ndarray):
        raise TypeError("rgb should be a numpy array, got " + type(rgb).__name__)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb should have shape (H, W, 3), got " + str(rgb.shape))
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

def pick_device():
    """cuda if there is a GPU, otherwise cpu. Set CS445_DEPTH_DEVICE to force one."""
    forced = os.environ.get("CS445_DEPTH_DEVICE")
    if forced:
        return forced
    import torch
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
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    if device is None:
        device = pick_device()
    if MODEL_REVISION:
        _processor = AutoImageProcessor.from_pretrained(model_id, revision=MODEL_REVISION)
        _model = AutoModelForDepthEstimation.from_pretrained(model_id, revision=MODEL_REVISION)
    else:
        _processor = AutoImageProcessor.from_pretrained(model_id)
        _model = AutoModelForDepthEstimation.from_pretrained(model_id)
    _model = _model.to(device)
    _model.eval()
    _device = device
    return _model, _processor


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
                path = try_to_load_from_cache(MODEL_ID, "config.json")
                if isinstance(path, str):
                    commit = os.path.basename(os.path.dirname(path))
            except Exception:
                commit = None
        info["weights_commit"] = commit
    return info


def predict_raw(rgb):
    """Raw model output at the input resolution, as (H, W) float32.

    Depth Anything gives relative inverse depth: bigger means closer, and the
    scale is arbitrary. The model works at about 518 px internally, so we
    resize its output back up to (H, W) with bicubic interpolation.
    """
    import torch
    from PIL import Image

    rgb = check_rgb(rgb)
    model, processor = load_model()
    H, W = rgb.shape[:2]

    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = inputs.to(_device)
    with torch.no_grad():
        outputs = model(**inputs)

    pred = outputs.predicted_depth.detach().float().cpu()   # (1, h, w)
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)                            # (1, 1, h, w)
    pred = torch.nn.functional.interpolate(pred, size=(H, W), mode="bicubic", align_corners=False)
    return pred[0, 0].numpy().astype(np.float32)


# ---------------------------------------------------------------- normalization

def percentile_range(raw, low_pct=2.0, high_pct=98.0):
    """The (low, high) raw values we stretch to (0, 1). Ignores NaN/inf."""
    raw = np.asarray(raw, dtype=np.float32)
    good = raw[np.isfinite(raw)]
    if good.size == 0:
        return 0.0, 0.0
    return float(np.percentile(good, low_pct)), float(np.percentile(good, high_pct))


def normalize_depth(raw, low_pct=2.0, high_pct=98.0):
    """Map raw model output to [0, 1] with 1 = near.

    Depth Anything already gives bigger = closer, so no flip is needed (we
    check this on real photos with hand-picked near/far points). We stretch
    between percentiles instead of min/max so a few extreme pixels do not
    squash everything else.
    """
    raw = np.asarray(raw, dtype=np.float32)
    lo, hi = percentile_range(raw, low_pct, high_pct)
    if hi - lo < 1e-6:
        # flat prediction, so there is no depth information: call it all "middle"
        return np.full(raw.shape, 0.5, dtype=np.float32)
    out = (raw - lo) / (hi - lo)
    out[~np.isfinite(raw)] = 0.0      # pixels the model gave no value for count as far
    out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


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


def predict_depth(rgb, low_pct=2.0, high_pct=98.0):
    """Normalized relative depth for one photo: (H, W) float32, 1 = near."""
    rgb = check_rgb(rgb)
    raw = predict_raw(rgb)
    depth = normalize_depth(raw, low_pct, high_pct)
    check_depth(depth, rgb.shape)
    return depth


# ---------------------------------------------------------------- refinement

def default_radius(shape):
    """Filter radius that grows with the image (12 px at 480p, 18 px at 720p)."""
    return max(2, int(round(min(shape[0], shape[1]) / 40.0)))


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


def refine_depth(rgb, depth, method="bilateral", radius=None, sigma_color=0.1, iterations=2):
    """Edge-aware cleanup of a depth map, using the photo as the guide.

    The model predicts at about 518 px and we upsample, so its depth edges come
    out soft and can sit a few pixels off the real object boundary. The joint
    bilateral filter smooths depth only across pixels of similar color, so
    noise gets cleaned up without washing out object boundaries. One pass only
    partly fixes a soft edge, so by default we run it twice.

    method:
        "bilateral"  joint bilateral filter (default)
        "none"       returns a copy (for comparisons)
    """
    rgb = check_rgb(rgb)
    check_depth(depth, rgb.shape)
    if method not in ["bilateral", "none"]:
        raise ValueError("method should be 'bilateral' or 'none', got " + str(method))
    if method == "none":
        return depth.copy()
    if radius is None:
        radius = default_radius(depth.shape)
    guide = rgb.astype(np.float32) / 255.0
    out = depth
    for i in range(max(1, iterations)):
        out = joint_bilateral(guide, out, radius, sigma_color)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


# ---------------------------------------------------------------- files

def load_photo(path, max_side=0):
    """Read a photo as RGB uint8 (OpenCV reads BGR, so we convert).

    If max_side > 0 the photo is shrunk so its longer side is at most max_side.
    Returns (rgb, scale); multiply original pixel coordinates by scale to get
    coordinates in the returned image.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError("could not read " + path)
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


# ---------------------------------------------------------------- command line

def main(argv=None):
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser(description="Depth maps for photos (src/depth.py).")
    parser.add_argument("--input", nargs="+", required=True, help="one or more photos")
    parser.add_argument("--out", default=os.path.join("outputs", "depth"), help="output folder")
    parser.add_argument("--max-side", type=int, default=960, help="shrink so the longer side is at most this (0 = keep size)")
    parser.add_argument("--low-pct", type=float, default=2.0, help="raw percentile that maps to 0 (far)")
    parser.add_argument("--high-pct", type=float, default=98.0, help="raw percentile that maps to 1 (near)")
    parser.add_argument("--method", default="bilateral", choices=["bilateral", "none"], help="refinement used for depth.png / depth.npy")
    parser.add_argument("--radius", type=int, default=None, help="refinement radius in px (default grows with image size)")
    parser.add_argument("--iterations", type=int, default=2, help="refinement passes")
    parser.add_argument("--labels", default=None, help="json of hand-picked near/far points (see docs/depth_notes.md)")
    args = parser.parse_args(argv)

    labels = {}
    if args.labels:
        with open(args.labels) as f:
            labels = json.load(f)

    for path in args.input:
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            rgb, scale = load_photo(path, args.max_side)
        except FileNotFoundError as err:
            print(err)
            continue
        out_dir = os.path.join(args.out, name)
        os.makedirs(out_dir, exist_ok=True)

        start = time.time()
        raw = predict_raw(rgb)
        model_seconds = time.time() - start
        lo, hi = percentile_range(raw, args.low_pct, args.high_pct)
        norm = normalize_depth(raw, args.low_pct, args.high_pct)

        start = time.time()
        refined = refine_depth(rgb, norm, method=args.method, radius=args.radius, iterations=args.iterations)
        refine_seconds = time.time() - start

        cv2.imwrite(os.path.join(out_dir, "depth_raw.png"), depth_to_gray(raw_to_unit(raw)))
        cv2.imwrite(os.path.join(out_dir, "depth_normalized.png"), depth_to_gray(norm))
        cv2.imwrite(os.path.join(out_dir, "depth.png"), depth_to_gray(refined))
        save_depth(refined, os.path.join(out_dir, "depth.npy"))

        # hand-picked near/far points for this photo, scaled to the working size
        checks = []
        for item in labels.get(os.path.basename(path), []):
            near = (item["near"][0] * scale, item["near"][1] * scale)
            far = (item["far"][0] * scale, item["far"][1] * scale)
            checks.append({
                "near": [round(near[0], 1), round(near[1], 1)],
                "far": [round(far[0], 1), round(far[1], 1)],
                "note": item.get("note", ""),
                "normalized_ok": near_is_ahead(norm, near, far),
                "refined_ok": near_is_ahead(refined, near, far),
            })

        meta = {
            "input": path,
            "working_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "scale_from_original": scale,
            "model": model_info(),
            "normalization": {"low_pct": args.low_pct, "high_pct": args.high_pct,
                              "raw_low": lo, "raw_high": hi},
            "refinement": {"method": args.method,
                           "radius": args.radius if args.radius else default_radius(norm.shape),
                           "sigma_color": 0.1, "iterations": args.iterations},
            "seconds": {"model": round(model_seconds, 3), "refine": round(refine_seconds, 3)},
            "near_far_checks": checks,
        }
        with open(os.path.join(out_dir, "depth_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        line = "%s: %dx%d, model %.2fs, refine %.2fs" % (name, rgb.shape[1], rgb.shape[0], model_seconds, refine_seconds)
        if len(checks) > 0:
            good = 0
            for item in checks:
                if item["refined_ok"]:
                    good += 1
            line += ", near/far %d/%d correct" % (good, len(checks))
        print(line)


if __name__ == "__main__":
    main()
