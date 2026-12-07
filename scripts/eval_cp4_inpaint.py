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
from demo_inpaint import grid, write_rgb, zoom_box
from src.depth import estimate_depth, load_photo
from src.inpaint import clean_hole_mask, fill_frame, make_background_plate, render_background_view, split_holes
from src.parallax import make_camera_shifts, render_parallax_frame
from src.segmentation import make_subject_alpha
from src.video import check_animation, check_frames, export_animation

SENTINEL = (255, 0, 255)
METHODS = [
    ("No fill", None),
    ("cv2 Telea", dict(method="telea", cleanup=False)),
    ("Team propagate", dict(method="propagate", cleanup=False)),
    ("Team propagate + cleanup", dict(method="propagate", cleanup=True)),
    ("Depth-aware", dict(method="propagate_depth", cleanup=False)),
    ("Background-first", dict(method="plate", cleanup=False)),
    ("Background-first + cleanup", dict(method="plate", cleanup=True)),
    ("Background-first + cleanup, no grow", dict(method="plate", cleanup=True, grow=0)),
]
VIDEO_GRID = ["No fill", "cv2 Telea", "Background-first", "Background-first + cleanup"]
TEAM_DEFAULT = "Background-first + cleanup"


def photo_and_depth(name: str):
    path = f"data/input/{name}.jpg"
    rgb, scale = load_photo(path, max_side=640)
    rgb = rgb[:rgb.shape[0] - rgb.shape[0] % 2, :rgb.shape[1] - rgb.shape[1] % 2]
    depth, _ = estimate_depth(rgb, path, cache_dir="data/depth")
    return rgb, depth


def convex_subject(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return mask
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8))
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    return hull.astype(bool)


def build_scenes() -> dict:
    scenes = {}

    can, can_depth = photo_and_depth("can_closet")
    cup, cup_depth = photo_and_depth("cup")
    can_alpha = make_subject_alpha(can, can_depth, (170, 420), use_grabcut=True, grabcut_rect=(80, 230, 180, 330))
    fg = convex_subject(can_alpha > 0.5)
    rgb = cup.copy()
    rgb[fg] = can[fg]
    depth = cup_depth.copy()
    depth[fg] = np.clip(np.maximum(can_depth[fg], cup_depth[fg] + 0.15), 0, 1)
    scenes["can_on_cup"] = dict(rgb=rgb, depth=depth, alpha=fg.astype(np.float32), truth_bg=cup,
                                truth_depth=cup_depth,
                                note="can (GrabCut + depth, convex hull) pasted onto cup.jpg; true background known")

    rgb, depth = photo_and_depth("can_closet")
    alpha = make_subject_alpha(rgb, depth, (170, 420))
    scenes["can_closet"] = dict(rgb=rgb, depth=depth, alpha=alpha, truth_bg=None, truth_depth=None,
                                note="real photo, pipeline mask (depth threshold at the can)")

    rgb, depth = photo_and_depth("person")
    alpha = make_subject_alpha(rgb, depth, (310, 250))
    scenes["person"] = dict(rgb=rgb, depth=depth, alpha=alpha, truth_bg=None, truth_depth=None,
                            note="team photo, pipeline mask (depth threshold at the head)")
    return scenes


def warp_depth(depth, alpha, shift):
    grey = np.repeat(np.rint(depth * 255).astype(np.uint8)[..., None], 3, axis=2)
    out, _ = render_parallax_frame(grey, depth, alpha, shift)
    return out[..., 0].astype(np.float32) / 255


def mae(a, b, region):
    if not region.any():
        return None
    return float(np.abs(a.astype(np.float64)[region] - b.astype(np.float64)[region]).mean())


def overlay(warped, dis, outside):
    vis = warped.copy()
    vis[dis] = (255, 0, 255)
    vis[outside] = (0, 200, 255)
    return vis


def run_scene(name: str, sc: dict, max_shift: float, n_frames: int, fps: float, out_root: Path,
              methods=None, video_grid=None, team_default=None, keep: dict | None = None) -> dict:
    methods = METHODS if methods is None else methods
    video_grid = VIDEO_GRID if video_grid is None else video_grid
    team_default = TEAM_DEFAULT if team_default is None else team_default
    rgb, depth, alpha = sc["rgb"], sc["depth"], sc["alpha"]
    out_dir = out_root / f"{name}_shift{max_shift:g}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    plate, plate_depth, _ = make_background_plate(rgb, depth, alpha > 0.5)
    plate_ms = (time.perf_counter() - t) * 1000

    shifts = make_camera_shifts(n_frames, max_shift)
    frames = {m: [] for m, _ in methods}
    timing = {m: [] for m, _ in methods}
    errs = {m: [] for m, _ in methods}
    dis_masks, out_masks, raw_masks, truths, stray_px = [], [], [], [], []
    for shift in shifts:
        warped, holes = render_parallax_frame(rgb, depth, alpha, shift)
        sentinel = warped.copy()
        sentinel[holes] = SENTINEL
        wdepth = warp_depth(depth, alpha, shift)
        t = time.perf_counter()
        view = render_background_view(plate, plate_depth, shift)
        view_ms = (time.perf_counter() - t) * 1000

        truth, scored = None, None
        if sc["truth_bg"] is not None:
            bg_view, bg_holes = render_parallax_frame(sc["truth_bg"], sc["truth_depth"], np.zeros_like(alpha), shift)
            revealed = clean_hole_mask(holes, grow=0)
            scored_dis, _ = split_holes(revealed, depth, shift)
            scored = scored_dis & ~bg_holes
            truth = warped.copy()
            truth[revealed] = bg_view[revealed]

        for m, kw in methods:
            if kw is None:
                continue
            t = time.perf_counter()
            out, _ = fill_frame(sentinel, holes, depth, shift, background_rgb=view, warped_depth=wdepth, **kw)
            ms = (time.perf_counter() - t) * 1000 + (view_ms if kw["method"] == "plate" else 0)
            timing[m].append(ms)
            frames[m].append(out)
            if truth is not None:
                e = mae(out, truth, scored)
                if e is not None:
                    errs[m].append(e)

        stray_px.append(int((clean_hole_mask(holes, grow=0) & ~holes).sum()))
        dis, outside = split_holes(holes, depth, shift)
        frames["No fill"].append(overlay(warped, dis, outside))
        raw_masks.append(holes)
        dis_masks.append(dis)
        out_masks.append(outside)
        truths.append(truth)

    summary = {}
    for m, kw in methods:
        if kw is None:
            continue
        steps = []
        for a, b, ma, mb in zip(frames[m][:-1], frames[m][1:], raw_masks[:-1], raw_masks[1:]):
            both = ma & mb
            if both.any():
                steps.append(float(np.abs(b.astype(np.float64)[both] - a.astype(np.float64)[both]).mean()))
        fc = check_frames(frames[m], raw_masks, hole_value=SENTINEL)
        summary[m] = {
            "mae_in_disocclusion": round(float(np.mean(errs[m])), 2) if errs[m] else None,
            "frame_to_frame_change": round(float(np.mean(steps)), 2) if steps else None,
            "unfilled_px_after": int(sum(fc["unfilled_hole_px"])),
            "ms_per_frame": round(float(np.mean(timing[m])), 1),
        }
    for m in summary:
        if m.startswith("Background-first"):
            summary[m]["one_time_plate_ms"] = round(plate_ms, 1)

    hole_stats = {
        "raw_hole_frac_mean": round(float(np.mean([h.mean() for h in raw_masks])), 5),
        "raw_hole_frac_max": round(float(max(h.mean() for h in raw_masks)), 5),
        "disocclusion_frac_mean": round(float(np.mean([d.mean() for d in dis_masks])), 5),
        "disocclusion_frac_max": round(float(max(d.mean() for d in dis_masks)), 5),
        "out_of_frame_frac_mean": round(float(np.mean([o.mean() for o in out_masks])), 5),
        "out_of_frame_frac_max": round(float(max(o.mean() for o in out_masks)), 5),
        "stray_px_in_revealed_area_mean": round(float(np.mean(stray_px)), 1) if stray_px else None,
        "remaining_after_fill": {m: s["unfilled_px_after"] for m, s in summary.items()},
    }

    k = int(np.argmax([abs(s[0]) for s in shifts]))
    truth = truths[k]

    def tag(m):
        e = summary.get(m, {}).get("mae_in_disocclusion")
        return f"{m} (MAE {e})" if e is not None else m

    panels = [(f"Holes dx={shifts[k][0]:.1f}: magenta revealed, cyan out-of-frame", frames["No fill"][k])]
    panels += [(tag(m), frames[m][k]) for m, kw in methods if kw is not None]
    if truth is not None:
        panels.append(("Ground truth", truth))
    write_rgb(out_dir / "inpaint_comparison.png", grid(panels, cols=4))

    x0, y0, x1, y1 = zoom_box(dis_masks[k] if dis_masks[k].any() else raw_masks[k], pad=16)

    def crop(img):
        return cv2.resize(img[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    zp = [(m, crop(frames[m][k])) for m, _ in methods]
    if truth is not None:
        zp.append(("Ground truth", crop(truth)))
    write_rgb(out_dir / "inpaint_comparison_zoom.png", grid(zp, cols=4))
    if keep is not None:
        keep["crops"] = dict(zp)
    write_rgb(out_dir / "holes_before.png", frames["No fill"][k])
    write_rgb(out_dir / "holes_after.png", frames[team_default][k])
    write_rgb(out_dir / "background_plate.png", plate)

    video = export_animation(frames[team_default], out_dir / "parallax_team_default.mp4", fps=fps)
    gframes = [cv2.resize(grid([(m, frames[m][i]) for m in video_grid], cols=4, pad=4), None, fx=0.6, fy=0.6,
                          interpolation=cv2.INTER_AREA) for i in range(len(shifts))]
    gvideo = export_animation(gframes, out_dir / "parallax_methods.mp4", fps=fps)
    va = check_animation(video, frames=frames[team_default], fps=fps)

    result = {"scene": name, "note": sc["note"], "max_shift_px": max_shift, "frames": n_frames, "fps": fps,
              "camera_path": "parallax.make_camera_shifts", "depth": "depth.estimate_depth (data/depth cache)",
              "warped_depth": "workaround: depth warped as a grey image (needed only by Depth-aware)",
              "size_hw": list(rgb.shape[:2]), "holes": hole_stats, "methods": summary,
              "video_check": {k2: va[k2] for k2 in ("ok", "frames_in_file", "fps_in_file", "size_hw", "problems")},
              "videos": [str(video), str(gvideo)]}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["can_on_cup", "can_closet", "person"])
    ap.add_argument("--shifts", nargs="+", type=float, default=[12, 24])
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--out", default="outputs/inpaint_cp4")
    args = ap.parse_args(argv)

    out_root = Path(args.out)
    scenes = build_scenes()
    rows = []
    for name in args.scenes:
        for s in args.shifts:
            r = run_scene(name, scenes[name], s, args.frames, args.fps, out_root)
            print(f"\n{name}  max shift {s:g}px  holes mean {r['holes']['raw_hole_frac_mean']:.2%} "
                  f"(revealed {r['holes']['disocclusion_frac_mean']:.2%}, out-of-frame {r['holes']['out_of_frame_frac_mean']:.2%})  "
                  f"video ok={r['video_check']['ok']}")
            for m, v in r["methods"].items():
                print(f"  {m:<28} MAE {v['mae_in_disocclusion']!s:>6}  change {v['frame_to_frame_change']!s:>6}  "
                      f"unfilled {v['unfilled_px_after']:>3}  {v['ms_per_frame']:>7.1f} ms/frame")
                rows.append({"scene": name, "max_shift_px": s, "method": m, **{k: v[k] for k in
                             ("mae_in_disocclusion", "frame_to_frame_change", "unfilled_px_after", "ms_per_frame")},
                             "hole_frac_mean": r["holes"]["raw_hole_frac_mean"],
                             "disocclusion_frac_mean": r["holes"]["disocclusion_frac_mean"],
                             "out_of_frame_frac_mean": r["holes"]["out_of_frame_frac_mean"]})
    with (out_root / "summary.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {out_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
