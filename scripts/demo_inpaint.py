from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inpaint import (_shift, clean_hole_mask, fill_holes, hole_stats,
                         make_synthetic_disocclusion, overlay_holes)


def read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def resize_max_width(img: np.ndarray, max_w: int, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, round(h * max_w / w)), interpolation=interp)


def simulate_warp_holes(rgb: np.ndarray, band_x: int, band_w: int, border: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    hole = np.zeros((h, w), bool)
    hole[:, band_x:band_x + band_w] = True
    hole[:, :border] = True
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~hole
    warped = rgb.copy()
    warped[ring] = (warped[ring] * 0.45).astype(np.uint8)
    hole |= (rng.random((h, w)) < 0.002) & ~ring
    warped[hole] = 0
    return warped, hole


def label_panel(rgb: np.ndarray, text: str, bar: int = 26) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.full((h + bar, w, 3), 255, np.uint8)
    out[bar:] = rgb
    scale = 0.5 if w >= 300 else 0.4
    cv2.putText(out, text, (6, bar - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def grid(panels: list[tuple[str, np.ndarray]], cols: int, pad: int = 6) -> np.ndarray:
    labelled = [label_panel(img, txt) for txt, img in panels]
    ph, pw = labelled[0].shape[:2]
    rows = (len(labelled) + cols - 1) // cols
    sheet = np.full((rows * ph + (rows + 1) * pad, cols * pw + (cols + 1) * pad, 3), 255, np.uint8)
    for i, p in enumerate(labelled):
        r, c = divmod(i, cols)
        y, x = pad + r * (ph + pad), pad + c * (pw + pad)
        sheet[y:y + ph, x:x + pw] = p
    return sheet


def to_rgb_mask(mask: np.ndarray) -> np.ndarray:
    return np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2)


def zoom_box(mask: np.ndarray, pad: int = 24) -> tuple[int, int, int, int]:
    h, w = mask.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best, best_area, best_interior = None, -1, False
    for lab in range(1, n):
        x, y, bw, bh, area = st[lab]
        interior = not (x == 0 or y == 0 or x + bw == w or y + bh == h)
        if (interior, area) > (best_interior, best_area):
            best, best_area, best_interior = (x, y, bw, bh), area, interior
    if best is None:
        return 0, 0, w, h
    x, y, bw, bh = best
    cy, cx = y + bh // 2, x + bw // 2
    half_w = max(bw // 2 + pad, 60)
    half_h = min(max(int(half_w * 0.75), 45), h // 4)
    return max(0, cx - half_w), max(0, cy - half_h), min(w, cx + half_w), min(h, cy + half_h)


def region_error(out: np.ndarray, gt: np.ndarray | None, region: np.ndarray) -> tuple[float | None, float | None]:
    if gt is None or not region.any():
        return None, None
    diff = out.astype(np.float64)[region] - gt.astype(np.float64)[region]
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")
    return round(mae, 2), round(psnr, 2)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="photo or warped frame (omit for the synthetic scene)")
    ap.add_argument("--mask", help="hole mask PNG (white = missing). If omitted with --input, holes are simulated")
    ap.add_argument("--depth", help="optional depth (.npy float, or PNG with bright = near), same size as input")
    ap.add_argument("--out", default="outputs/inpaint")
    ap.add_argument("--name", help="output sub-folder (default: input file stem or 'synthetic')")
    ap.add_argument("--scene-type", default="", help="free text for the eval sheet, e.g. 'occlusion: tree'")
    ap.add_argument("--max-width", type=int, default=640, help="downscale wider inputs (prototype size)")
    ap.add_argument("--band-x", type=int, help="simulated band column (default: image centre)")
    ap.add_argument("--band-width", type=int, default=22, help="simulated disocclusion width, px")
    ap.add_argument("--grow", type=int, default=1, help="cleanup: contamination ring width, px")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    depth = None
    gt = None
    if args.input is None:
        name = args.name or "synthetic"
        scene = make_synthetic_disocclusion(seed=args.seed)
        warped, raw_mask, depth, gt = scene["warped"], scene["hole_mask"], scene["warped_depth"], scene["ground_truth"]
        scene_type = args.scene_type or "synthetic two-plane disk"
    else:
        name = args.name or Path(args.input).stem
        rgb = resize_max_width(read_rgb(args.input), args.max_width)
        h, w = rgb.shape[:2]
        if args.mask:
            m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(args.mask)
            raw_mask = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127
            warped = rgb.copy()
            warped[raw_mask] = 0
            scene_type = args.scene_type or "real frame + supplied mask"
        else:
            band_x = args.band_x if args.band_x is not None else w // 2 - args.band_width // 2
            warped, raw_mask = simulate_warp_holes(rgb, band_x, args.band_width, border=6, seed=args.seed)
            gt = rgb
            scene_type = args.scene_type or "real photo + simulated holes"
        if args.depth:
            if args.depth.endswith(".npy"):
                depth = np.load(args.depth).astype(np.float32)
            else:
                d = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED).astype(np.float32)
                d = d[..., 0] if d.ndim == 3 else d
                depth = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)

    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_mask = clean_hole_mask(raw_mask, grow=args.grow)
    stats_raw, stats_clean = hole_stats(raw_mask), hole_stats(clean_mask)

    runs = [("No fill", "none", clean_mask),
            ("Propagate, raw mask", "propagate", raw_mask),
            ("Propagate + cleanup", "propagate", clean_mask),
            ("cv2 Telea + cleanup", "telea", clean_mask),
            ("cv2 NS + cleanup", "ns", clean_mask)]
    if depth is not None:
        runs.append(("Depth-aware + cleanup (team)", "propagate_depth", clean_mask))
    team_label = runs[-1][0] if depth is not None else "Propagate + cleanup"

    results, outputs = [], {}
    for label, method, mask in runs:
        t0 = time.perf_counter()
        out = warped.copy() if method == "none" else fill_holes(warped, mask, method=method, depth=depth)
        ms = (time.perf_counter() - t0) * 1000
        mae, psnr = region_error(out, gt, clean_mask)
        remaining = float(((out == 0).all(-1) & clean_mask).mean())
        outputs[label] = out
        results.append({"label": label, "method": method,
                        "cleanup": mask is clean_mask and method != "none",
                        "mae_in_hole": mae, "psnr_in_hole": psnr,
                        "remaining_black_frac": round(remaining, 5), "runtime_ms": round(ms, 1)})
        slug = label.lower().replace(" + ", "_").replace(", ", "_").replace(" ", "_").replace("(team)", "").strip("_")
        if method != "none":
            write_rgb(out_dir / f"holes_after_{slug}.png", out)

    write_rgb(out_dir / "holes_before.png", warped)
    write_rgb(out_dir / "holes_mask_raw.png", to_rgb_mask(raw_mask))
    write_rgb(out_dir / "holes_mask.png", to_rgb_mask(clean_mask))
    write_rgb(out_dir / "holes_after.png", outputs[team_label])

    def tag(r):
        return f"{r['label']}  (MAE {r['mae_in_hole']})" if r["mae_in_hole"] is not None else r["label"]

    panels = [("Warped frame (holes magenta)", overlay_holes(warped, raw_mask)),
              (f"Raw mask {stats_raw['fraction']:.1%}", to_rgb_mask(raw_mask)),
              (f"Cleaned mask {stats_clean['fraction']:.1%}", to_rgb_mask(clean_mask))]
    panels += [(tag(r), outputs[r["label"]]) for r in results[1:]]
    if gt is not None:
        panels.append(("Ground truth", gt))
    write_rgb(out_dir / "holes_comparison.png", grid(panels, cols=3))

    x0, y0, x1, y1 = zoom_box(clean_mask)
    def crop(img):
        return cv2.resize(img[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    zpanels = [("Warped", crop(overlay_holes(warped, raw_mask)))]
    zpanels += [(r["label"], crop(outputs[r["label"]])) for r in results[1:]]
    if gt is not None:
        zpanels.append(("Ground truth", crop(gt)))
    write_rgb(out_dir / "holes_comparison_zoom.png", grid(zpanels, cols=4))

    meta = {"name": name, "input": args.input or "synthetic", "scene_type": scene_type,
            "size_hw": list(warped.shape[:2]), "cleanup": {"grow": args.grow},
            "holes_raw": stats_raw, "holes_clean": stats_clean,
            "error_region": "cleaned mask (same pixels for every method)",
            "results": results, "team_method": team_label}
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))

    log = Path(args.out) / "eval_log.csv"
    new = not log.exists()
    with log.open("a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["image", "scene_type", "output_type", "method", "cleanup", "hole_frac_raw",
                         "hole_frac_clean", "remaining_black_frac", "mae_in_hole", "psnr_in_hole",
                         "runtime_ms", "notes"])
        for r in results:
            wr.writerow([name, scene_type, "hole fill", r["label"], r["cleanup"],
                         round(stats_raw["fraction"], 4), round(stats_clean["fraction"], 4),
                         r["remaining_black_frac"], r["mae_in_hole"], r["psnr_in_hole"], r["runtime_ms"], ""])

    print(f"wrote {out_dir}")
    for r in results:
        print(f"  {r['label']:<30} MAE {r['mae_in_hole']!s:>6}  PSNR {r['psnr_in_hole']!s:>6}  {r['runtime_ms']:>7.1f} ms")


if __name__ == "__main__":
    main()
