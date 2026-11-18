from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_inpaint import grid, label_panel, read_rgb, resize_max_width, write_rgb, zoom_box
from src.inpaint import (clean_hole_mask, fill_holes, make_background_plate,
                         render_background_view, split_holes)
from src.parallax import render_parallax_frame
from src.segmentation import make_subject_alpha
from src.video import check_frames, export_animation

SENTINEL = (255, 0, 255)
METHODS = ["No fill", "cv2 Telea", "Team fill", "Depth-aware (team)", "Background-first (team)"]
VIDEO_GRID = ["No fill", "cv2 Telea", "Depth-aware (team)", "Background-first (team)"]


def parse_ints(text: str, n: int) -> tuple[int, ...]:
    vals = tuple(int(v) for v in text.split(","))
    if len(vals) != n:
        raise argparse.ArgumentTypeError(f"expected {n} comma-separated integers, got {text!r}")
    return vals


def placeholder_camera_path(n_frames: int, max_shift: float) -> list[tuple[float, float]]:
    k = np.arange(n_frames)
    return [(round(float(max_shift * np.sin(2 * np.pi * i / n_frames)), 2), 0.0) for i in k]


def warp_depth(depth: np.ndarray, alpha: np.ndarray, shift) -> np.ndarray:
    grey = np.repeat(np.rint(depth * 255).astype(np.uint8)[..., None], 3, axis=2)
    out, _ = render_parallax_frame(grey, depth, alpha, shift)
    return out[..., 0].astype(np.float32) / 255


def paint_holes(warped: np.ndarray, dis: np.ndarray, outside: np.ndarray) -> np.ndarray:
    vis = warped.copy()
    vis[dis] = (255, 0, 255)
    vis[outside] = (0, 200, 255)
    return vis


def mae(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float | None:
    if not region.any():
        return None
    return float(np.abs(a.astype(np.float64)[region] - b.astype(np.float64)[region]).mean())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/input/can_closet.jpg")
    ap.add_argument("--grabcut-rect", type=lambda s: parse_ints(s, 4), default=(110, 315, 230, 420),
                    help="x,y,w,h around the subject, in resized-image pixels")
    ap.add_argument("--focus", type=lambda s: parse_ints(s, 2), help="x,y on the subject (default: rect centre)")
    ap.add_argument("--alpha", help="subject mask PNG (white = subject) instead of GrabCut")
    ap.add_argument("--depth", help="depth .npy from depth.save_depth (1 = near); default: two-level depth from the mask")
    ap.add_argument("--fg-depth", type=float, default=0.9)
    ap.add_argument("--bg-depth", type=float, default=0.15)
    ap.add_argument("--composite-bg", help="paste the subject onto this photo so the true background is known")
    ap.add_argument("--max-shift", type=float, default=24)
    ap.add_argument("--seconds", type=float, default=2)
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--dilate", type=int, default=4, help="background plate: grow the subject mask by this many px")
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--out", default="outputs/inpaint_cp2")
    ap.add_argument("--name")
    args = ap.parse_args(argv)

    rgb = resize_max_width(read_rgb(args.input), args.max_width)
    h, w = rgb.shape[:2]
    if args.alpha:
        m = cv2.imread(args.alpha, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(args.alpha)
        alpha = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
        mask_source = f"mask file {args.alpha}"
    else:
        x, y, rw, rh = args.grabcut_rect
        focus = args.focus or (x + rw // 2, y + rh // 2)
        alpha = make_subject_alpha(rgb, None, focus, use_grabcut=True, grabcut_rect=args.grabcut_rect)
        mask_source = f"segmentation.make_subject_alpha, GrabCut rect {args.grabcut_rect}"
    fg = alpha > 0.5

    background_truth = None
    if args.composite_bg:
        if args.depth:
            raise SystemExit("--composite-bg uses the two-level depth; don't combine it with --depth")
        background_truth = cv2.resize(read_rgb(args.composite_bg), (w, h), interpolation=cv2.INTER_AREA)
        scene = background_truth.copy()
        scene[fg] = rgb[fg]
        name = args.name or f"{Path(args.input).stem}_on_{Path(args.composite_bg).stem}"
    else:
        scene = rgb
        name = args.name or Path(args.input).stem

    if args.depth:
        depth = np.load(args.depth).astype(np.float32)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        depth_source = f"file {args.depth}"
    else:
        depth = np.where(fg, args.fg_depth, args.bg_depth).astype(np.float32)
        depth_source = f"two-level from mask (subject {args.fg_depth}, background {args.bg_depth})"

    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    plate, plate_depth, plate_region = make_background_plate(scene, depth, fg, dilate_px=args.dilate)
    plate_ms = (time.perf_counter() - t0) * 1000

    shifts = placeholder_camera_path(max(2, int(round(args.seconds * args.fps))), args.max_shift)
    cache: dict = {}
    timing = {m: [] for m in METHODS}
    for shift in shifts:
        if shift in cache:
            continue
        warped, holes = render_parallax_frame(scene, depth, alpha, shift)
        clean = clean_hole_mask(holes)
        dis, outside = split_holes(clean, depth, shift)
        res = {"No fill": paint_holes(warped, dis, outside)}
        warped = warped.copy()
        warped[clean] = SENTINEL

        t = time.perf_counter()
        res["cv2 Telea"] = fill_holes(warped, clean, method="telea")
        timing["cv2 Telea"].append(time.perf_counter() - t)

        t = time.perf_counter()
        res["Team fill"] = fill_holes(warped, clean)
        timing["Team fill"].append(time.perf_counter() - t)

        wdepth = warp_depth(depth, alpha, shift)
        t = time.perf_counter()
        res["Depth-aware (team)"] = fill_holes(warped, clean, method="propagate_depth", depth=wdepth)
        timing["Depth-aware (team)"].append(time.perf_counter() - t)

        t = time.perf_counter()
        view = render_background_view(plate, plate_depth, shift)
        res["Background-first (team)"] = fill_holes(warped, clean, background_rgb=view)
        timing["Background-first (team)"].append(time.perf_counter() - t)

        truth, scored = None, dis
        if background_truth is not None:
            bg_view, bg_holes = render_parallax_frame(background_truth, np.full_like(depth, args.bg_depth),
                                                      np.zeros_like(alpha), shift)
            truth = warped.copy()
            truth[clean] = bg_view[clean]
            scored = dis & ~bg_holes
        cache[shift] = {"res": res, "clean": clean, "dis": dis, "outside": outside,
                        "truth": truth, "scored": scored}

    frames = {m: [cache[s]["res"][m] for s in shifts] for m in METHODS}
    cleans = [cache[s]["clean"] for s in shifts]

    summary = {}
    for m in METHODS[1:]:
        errs = [mae(cache[s]["res"][m], cache[s]["truth"], cache[s]["scored"])
                for s in shifts if cache[s]["truth"] is not None]
        errs = [e for e in errs if e is not None]
        steps = []
        for a, b, ca, cb in zip(frames[m][:-1], frames[m][1:], cleans[:-1], cleans[1:]):
            both = ca & cb
            if both.any():
                steps.append(float(np.abs(b.astype(np.float64)[both] - a.astype(np.float64)[both]).mean()))
        report = check_frames(frames[m], cleans, hole_value=SENTINEL)
        summary[m] = {
            "mae_in_disocclusion": round(float(np.mean(errs)), 2) if errs else None,
            "frame_to_frame_change_in_holes": round(float(np.mean(steps)), 2) if steps else None,
            "unfilled_px": int(sum(report["unfilled_hole_px"])),
            "ms_per_frame": round(1000 * float(np.mean(timing[m])), 1) if timing[m] else None,
        }
    summary["Background-first (team)"]["one_time_plate_ms"] = round(plate_ms, 1)

    dis_frac = [float(cache[s]["dis"].mean()) for s in shifts]
    out_frac = [float(cache[s]["outside"].mean()) for s in shifts]

    key = max(shifts, key=lambda s: abs(s[0]))
    pick = cache[key]

    def tag(m):
        e = summary.get(m, {}).get("mae_in_disocclusion")
        return f"{m} (MAE {e})" if e is not None else m

    panels = [(f"Warped dx={key[0]:g}: disocclusion magenta, out-of-frame cyan", pick["res"]["No fill"]),
              ("Background plate (subject removed)", plate)]
    panels += [(tag(m), pick["res"][m]) for m in METHODS[1:]]
    if pick["truth"] is not None:
        panels.append(("Ground truth", pick["truth"]))
    write_rgb(out_dir / "inpaint_comparison.png", grid(panels, cols=4))

    x0, y0, x1, y1 = zoom_box(pick["dis"], pad=16)

    def crop(img):
        return cv2.resize(img[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    zpanels = [(m, crop(pick["res"][m])) for m in METHODS]
    if pick["truth"] is not None:
        zpanels.append(("Ground truth", crop(pick["truth"])))
    write_rgb(out_dir / "inpaint_comparison_zoom.png", grid(zpanels, cols=3))
    for m in METHODS[1:]:
        slug = m.lower().replace(" (team)", "").replace(" ", "_").replace("-", "_")
        write_rgb(out_dir / f"frame_max_shift_{slug}.png", pick["res"][m])
    write_rgb(out_dir / "background_plate.png", plate)

    main_video = export_animation(frames["Background-first (team)"], out_dir / "parallax_background_first.mp4",
                                  fps=args.fps)
    grid_frames = []
    for i in range(len(shifts)):
        g = grid([(m, frames[m][i]) for m in VIDEO_GRID], cols=4, pad=4)
        grid_frames.append(cv2.resize(g, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    grid_video = export_animation(grid_frames, out_dir / "parallax_methods.mp4", fps=args.fps)

    meta = {
        "name": name, "input": args.input, "composite_background": args.composite_bg,
        "size_hw": [h, w], "mask_source": mask_source, "depth_source": depth_source,
        "camera_path": f"placeholder sine path, max shift {args.max_shift} px, {len(shifts)} frames at {args.fps} fps",
        "warped_depth": "workaround: depth warped as a grey image with render_parallax_frame",
        "plate_dilate_px": args.dilate,
        "holes": {"disocclusion_frac_max": round(max(dis_frac), 4), "disocclusion_frac_mean": round(float(np.mean(dis_frac)), 4),
                  "out_of_frame_frac_max": round(max(out_frac), 4)},
        "methods": summary,
        "videos": [str(main_video), str(grid_video)],
        "check_frames_background_first": {k: v for k, v in check_frames(frames["Background-first (team)"], cleans, hole_value=SENTINEL).items()
                                          if k in ("frames", "shape", "ok", "duplicate_pairs")},
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2, default=str))

    print(f"wrote {out_dir}  ({len(shifts)} frames, {len(cache)} unique shifts)")
    print(f"  holes: disocclusion up to {max(dis_frac):.2%}, out-of-frame up to {max(out_frac):.2%}")
    for m, s in summary.items():
        print(f"  {m:<26} MAE {s['mae_in_disocclusion']!s:>6}  change {s['frame_to_frame_change_in_holes']!s:>6}  "
              f"unfilled {s['unfilled_px']:>3}  {s['ms_per_frame']!s:>7} ms/frame")


if __name__ == "__main__":
    main()
