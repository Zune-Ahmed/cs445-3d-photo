#disocclusion hole detection, cleanup and filling.


from __future__ import annotations

import numpy as np
import cv2


_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _check_rgb(rgb: np.ndarray, name: str = "rgb") -> None:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{name} must be an (H, W, 3) array, got {getattr(rgb, 'shape', None)}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8 (RGB 0-255), got {rgb.dtype}")


def _check_mask(mask: np.ndarray, shape_hw: tuple[int, int], name: str = "hole_mask") -> None:
    if not isinstance(mask, np.ndarray) or mask.dtype != bool:
        raise ValueError(f"{name} must be a bool array, got {getattr(mask, 'dtype', type(mask))}")
    if mask.shape != shape_hw:
        raise ValueError(f"{name} shape {mask.shape} does not match image {shape_hw}")


def _shift(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    h, w = a.shape[:2]
    out = np.full_like(a, fill)
    ys_dst = slice(max(0, -dy), min(h, h - dy))
    xs_dst = slice(max(0, -dx), min(w, w - dx))
    ys_src = slice(max(0, dy), min(h, h + dy))
    xs_src = slice(max(0, dx), min(w, w + dx))
    out[ys_dst, xs_dst] = a[ys_src, xs_src]
    return out


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)

    total = np.zeros(mask.shape, dtype=np.uint8)

    for dy, dx in _OFFSETS:
        total += _shift(m, dy, dx, 0)
    return total


def detect_holes(warped: np.ndarray, coverage: np.ndarray | None = None,
                 sentinel: tuple[int, int, int] | None = None) -> np.ndarray:
    if warped.ndim != 3 or warped.shape[2] != 3:
        raise ValueError(f"warped must be (H, W, 3), got {warped.shape}")
    h, w = warped.shape[:2]
    holes = np.zeros((h, w), dtype=bool)
    informative = False

    if coverage is not None:
        if coverage.shape != (h, w):
            raise ValueError(f"coverage shape {coverage.shape} != {(h, w)}")
        holes |= coverage <= 0
        informative = True
    if np.issubdtype(warped.dtype, np.floating):
        holes |= ~np.isfinite(warped).all(axis=-1)
        informative = True
    if sentinel is not None:
        holes |= (warped == np.asarray(sentinel, dtype=warped.dtype)).all(axis=-1)
        informative = True

    if not informative:
        raise ValueError("Cannot detect holes in a uint8 image without coverage, NaNs or a sentinel "
                         "(black is a valid colour). Pass coverage= or sentinel=.")
    return holes


def clean_hole_mask(hole_mask: np.ndarray, *, speckle_neighbors: int = 5,
                    max_island_px: int = 12, grow: int = 1, grow_min_px: int = 16) -> np.ndarray:
    _check_mask(hole_mask, hole_mask.shape)
    mask = hole_mask.copy()
    h, w = mask.shape

    if speckle_neighbors <= 8:
        for _ in range(2):
            mask |= (~mask) & (_neighbor_count(mask) >= speckle_neighbors)

    if max_island_px > 0 and mask.any() and (~mask).any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=8)
        for lab in range(1, n):
            x, y, bw, bh, area = stats[lab]
            if area > max_island_px:
                continue
            if x == 0 or y == 0 or x + bw == w or y + bh == h:
                continue
            comp = labels == lab
            outer = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~comp
            if mask[outer].all():
                mask |= comp

    if grow > 0 and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        big_labels = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= grow_min_px)
        big = np.isin(labels, big_labels[big_labels > 0])
        k = 2 * grow + 1
        mask |= cv2.dilate(big.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)

    mask |= hole_mask
    return mask


def _block_near_side(hole_mask: np.ndarray, depth: np.ndarray, depth_gap: float) -> np.ndarray:
    h, w = hole_mask.shape
    blocked = np.zeros_like(hole_mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hole_mask.astype(np.uint8), connectivity=8)
    k3 = np.ones((3, 3), np.uint8)
    for lab in range(1, n):
        x, y, bw, bh, _ = stats[lab]
        y0, y1, x0, x1 = max(0, y - 1), min(h, y + bh + 1), max(0, x - 1), min(w, x + bw + 1)
        comp = labels[y0:y1, x0:x1] == lab
        border = cv2.dilate(comp.astype(np.uint8), k3).astype(bool) & ~hole_mask[y0:y1, x0:x1]
        if not border.any():
            continue
        bd = depth[y0:y1, x0:x1][border]
        lo, hi = float(bd.min()), float(bd.max())
        if hi - lo > depth_gap:
            near = border & (depth[y0:y1, x0:x1] > (lo + hi) / 2)
            blocked[y0:y1, x0:x1] |= near
    return blocked


def fill_propagate(rgb: np.ndarray, hole_mask: np.ndarray, depth: np.ndarray | None = None,
                   depth_gap: float = 0.1) -> np.ndarray:
    _check_rgb(rgb)
    _check_mask(hole_mask, rgb.shape[:2])
    if not (~hole_mask).any():
        raise ValueError("hole_mask covers the whole image; nothing to propagate from")

    avail = ~hole_mask
    if depth is not None:
        if depth.shape != hole_mask.shape:
            raise ValueError(f"depth shape {depth.shape} != {hole_mask.shape}")
        avail &= ~_block_near_side(hole_mask, depth.astype(np.float32), depth_gap)

    img = _diffuse(rgb.astype(np.float32), hole_mask, avail)
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    out[~hole_mask] = rgb[~hole_mask]
    return out


def _diffuse(values: np.ndarray, hole_mask: np.ndarray, avail: np.ndarray) -> np.ndarray:
    img = values.astype(np.float32).copy()
    if img.ndim == 2:
        return _diffuse(img[..., None], hole_mask, avail)[..., 0]
    known = ~hole_mask
    avail = avail.copy()
    todo = hole_mask.copy()

    while todo.any():
        acc = np.zeros_like(img)
        cnt = np.zeros(hole_mask.shape, np.float32)
        for dy, dx in _OFFSETS:
            wgt = _shift(avail, dy, dx, False).astype(np.float32)
            acc += wgt[..., None] * _shift(img, dy, dx, 0.0)
            cnt += wgt
        frontier = todo & (cnt > 0)
        if not frontier.any():
            if (known & ~avail).any():
                avail |= known
                continue
            raise RuntimeError("propagation stalled")
        img[frontier] = acc[frontier] / cnt[frontier, None]
        avail |= frontier
        todo &= ~frontier
    return img


def fill_opencv(rgb: np.ndarray, hole_mask: np.ndarray, method: str = "telea",
                radius: int = 3) -> np.ndarray:
    _check_rgb(rgb)
    _check_mask(hole_mask, rgb.shape[:2])
    flags = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
    if method not in flags:
        raise ValueError(f"method must be one of {list(flags)}, got {method!r}")
    out = cv2.inpaint(np.ascontiguousarray(rgb), hole_mask.astype(np.uint8) * 255, radius, flags[method])
    out[~hole_mask] = rgb[~hole_mask]
    return out


def fill_holes(warped_rgb: np.ndarray, hole_mask: np.ndarray, background_rgb: np.ndarray | None = None,
               *, method: str = "propagate", depth: np.ndarray | None = None) -> np.ndarray:
    _check_rgb(warped_rgb, "warped_rgb")
    _check_mask(hole_mask, warped_rgb.shape[:2])
    if not hole_mask.any():
        return warped_rgb.copy()

    if background_rgb is not None:
        _check_rgb(background_rgb, "background_rgb")
        if background_rgb.shape != warped_rgb.shape:
            raise ValueError("background_rgb must match warped_rgb shape")
        out = warped_rgb.copy()
        out[hole_mask] = background_rgb[hole_mask]
        return out

    if method == "propagate":
        out = fill_propagate(warped_rgb, hole_mask)
    elif method == "propagate_depth":
        if depth is None:
            raise ValueError("method='propagate_depth' needs depth=")
        out = fill_propagate(warped_rgb, hole_mask, depth=depth)
    elif method in ("telea", "ns"):
        out = fill_opencv(warped_rgb, hole_mask, method=method)
    else:
        raise ValueError(f"unknown method {method!r}")

    out[~hole_mask] = warped_rgb[~hole_mask]
    return out


def out_of_frame_mask(depth: np.ndarray, shift: tuple[float, float], margin: int = 1) -> np.ndarray:
    if depth.ndim != 2:
        raise ValueError(f"depth must be (H, W), got {depth.shape}")
    h, w = depth.shape
    dx, dy = shift
    d = depth.astype(np.float64)
    cols = np.arange(w)[None, :]
    rows = np.arange(h)[:, None]
    strip = np.zeros((h, w), dtype=bool)

    if dx > 0:
        first_filled = np.floor(dx * d[:, 0])
        strip |= cols < np.where(first_filled > 0, first_filled + margin, 0)[:, None]
    elif dx < 0:
        last_filled = np.ceil((w - 1) + dx * d[:, -1])
        start = np.where(last_filled < w - 1, last_filled + 1 - margin, w)
        strip |= cols >= start[:, None]

    if dy > 0:
        first_filled = np.floor(dy * d[0, :])
        strip |= rows < np.where(first_filled > 0, first_filled + margin, 0)[None, :]
    elif dy < 0:
        last_filled = np.ceil((h - 1) + dy * d[-1, :])
        start = np.where(last_filled < h - 1, last_filled + 1 - margin, h)
        strip |= rows >= start[None, :]

    return strip


def split_holes(hole_mask: np.ndarray, depth: np.ndarray, shift: tuple[float, float],
                margin: int = 1) -> tuple[np.ndarray, np.ndarray]:
    _check_mask(hole_mask, hole_mask.shape)
    if depth.shape != hole_mask.shape:
        raise ValueError(f"depth shape {depth.shape} != {hole_mask.shape}")
    outside = hole_mask & out_of_frame_mask(depth, shift, margin)
    return hole_mask & ~outside, outside


def make_background_plate(rgb: np.ndarray, depth: np.ndarray, fg_mask: np.ndarray,
                          dilate_px: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _check_rgb(rgb)
    _check_mask(fg_mask, rgb.shape[:2], "fg_mask")
    if depth.shape != fg_mask.shape:
        raise ValueError(f"depth shape {depth.shape} != {fg_mask.shape}")
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        region = cv2.dilate(fg_mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    else:
        region = fg_mask.copy()
    if region.all():
        raise ValueError("foreground covers the whole image; no background to build a plate from")
    if not region.any():
        return rgb.copy(), depth.astype(np.float32).copy(), region

    plate_rgb = fill_propagate(rgb, region)
    plate_depth = _diffuse(depth.astype(np.float32), region, ~region)
    plate_depth = np.clip(plate_depth, 0.0, 1.0).astype(np.float32)
    plate_depth[~region] = depth[~region]
    return plate_rgb, plate_depth, region


def render_background_view(plate_rgb: np.ndarray, plate_depth: np.ndarray,
                           shift: tuple[float, float], fallback: str = "telea") -> np.ndarray:
    from src.parallax import render_parallax_frame

    _check_rgb(plate_rgb, "plate_rgb")
    if fallback not in ("propagate", "telea"):
        raise ValueError(f"fallback must be 'propagate' or 'telea', got {fallback!r}")
    no_subject = np.zeros(plate_depth.shape, dtype=np.float32)
    view, holes = render_parallax_frame(plate_rgb, plate_depth, no_subject, shift)
    if holes.any():
        view = fill_propagate(view, holes) if fallback == "propagate" else fill_opencv(view, holes)
    return view


FILL_METHODS = ("telea", "ns", "propagate", "propagate_depth", "plate")


def fill_frame(warped_rgb: np.ndarray, hole_mask: np.ndarray, depth: np.ndarray,
               shift: tuple[float, float], *, method: str = "plate",
               background_rgb: np.ndarray | None = None, warped_depth: np.ndarray | None = None,
               cleanup: bool = True, grow: int = 1) -> tuple[np.ndarray, dict]:
    if method not in FILL_METHODS:
        raise ValueError(f"method must be one of {FILL_METHODS}, got {method!r}")
    _check_rgb(warped_rgb, "warped_rgb")
    _check_mask(hole_mask, warped_rgb.shape[:2])

    mask = clean_hole_mask(hole_mask, grow=grow) if cleanup else hole_mask
    dis, outside = split_holes(mask, depth, shift)

    if method == "plate":
        if background_rgb is None:
            raise ValueError("method='plate' needs background_rgb (from render_background_view)")
        out = fill_holes(warped_rgb, mask, background_rgb=background_rgb)
    elif method == "propagate_depth":
        if warped_depth is None:
            raise ValueError("method='propagate_depth' needs warped_depth")
        out = fill_holes(warped_rgb, mask, method="propagate_depth", depth=warped_depth)
    else:
        out = fill_holes(warped_rgb, mask, method=method)

    info = {"hole_px": int(hole_mask.sum()), "filled_px": int(mask.sum()),
            "disocclusion_px": int(dis.sum()), "out_of_frame_px": int(outside.sum())}
    return out, info


def hole_stats(hole_mask: np.ndarray) -> dict:
    h, w = hole_mask.shape
    stats = {"pixels": int(hole_mask.sum()), "fraction": float(hole_mask.mean()),
             "components": 0, "largest_component_px": 0,
             "border_components": 0, "border_px": 0, "interior_components": 0, "interior_px": 0}
    if not hole_mask.any():
        return stats
    n, _, cc, _ = cv2.connectedComponentsWithStats(hole_mask.astype(np.uint8), connectivity=8)
    stats["components"] = n - 1
    for lab in range(1, n):
        x, y, bw, bh, area = (int(v) for v in cc[lab])
        stats["largest_component_px"] = max(stats["largest_component_px"], area)
        key = "border" if (x == 0 or y == 0 or x + bw == w or y + bh == h) else "interior"
        stats[f"{key}_components"] += 1
        stats[f"{key}_px"] += area
    return stats


def overlay_holes(rgb: np.ndarray, hole_mask: np.ndarray, color=(255, 0, 255)) -> np.ndarray:
    out = rgb.copy()
    out[hole_mask] = color
    return out


def make_synthetic_disocclusion(h: int = 360, w: int = 640, fg_shift: int = 28, bg_shift: int = 6,
                                artifacts: bool = True, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    margin = bg_shift + 4
    W = w + 2 * margin

    yy, xx = np.mgrid[0:h, 0:W].astype(np.float32)
    bg = np.stack([
        90 + 80 * xx / W,
        110 + 60 * yy / h,
        150 - 50 * xx / W,
    ], axis=-1)
    bg += 35 * (((xx // 12) % 2) * 2 - 1)[..., None] * np.array([1.0, 0.6, 0.2])
    bg += 15 * np.sin((xx + yy) / 9.0)[..., None]
    bg += rng.normal(0, 3, bg.shape)
    bg_full = np.clip(bg, 0, 255).astype(np.uint8)

    cy, cx, r = h // 2 + 20, w // 2, min(h, w) // 4
    gy, gx = np.mgrid[0:h, 0:w]
    fg_mask = (gy - cy) ** 2 + (gx - cx) ** 2 <= r ** 2
    shade = np.clip(1.0 - 0.5 * ((gx - cx + r) / (2 * r)), 0.5, 1.0)
    fg_rgb = np.stack([235 * shade, 120 * shade, 40 * shade], -1).astype(np.uint8)

    original = bg_full[:, margin:margin + w].copy()
    original[fg_mask] = fg_rgb[fg_mask]

    def hshift(a, s, fill):
        return _shift(a, 0, -s, fill)

    gt = bg_full[:, margin - bg_shift:margin - bg_shift + w].copy()
    fg_mask_n = hshift(fg_mask, fg_shift, False)
    fg_rgb_n = hshift(fg_rgb, fg_shift, 0)
    gt[fg_mask_n] = fg_rgb_n[fg_mask_n]

    bg_known = ~fg_mask
    warped = np.zeros((h, w, 3), np.uint8)
    known_bg_n = hshift(bg_known, bg_shift, False)
    warped[known_bg_n] = hshift(original, bg_shift, 0)[known_bg_n]
    warped[fg_mask_n] = fg_rgb_n[fg_mask_n]
    known = known_bg_n | fg_mask_n
    depth = np.where(fg_mask_n, 0.8, 0.2).astype(np.float32)

    if artifacts:
        hole = ~known
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & known
        warped[ring] = (warped[ring] * 0.45).astype(np.uint8)
        cracks = (rng.random((h, w)) < 0.002) & known & ~ring
        known &= ~cracks
        splats = (rng.random((h, w)) < 0.02) & hole & ~cv2.dilate(
            known.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        warped[splats] = (235, 120, 40)
        known |= splats

    hole_mask = ~known
    warped[hole_mask] = 0
    depth[hole_mask] = 0.0
    return {"original": original, "warped": warped, "hole_mask": hole_mask,
            "warped_depth": depth, "ground_truth": gt}
