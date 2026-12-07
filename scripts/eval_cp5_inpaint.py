from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_inpaint import label_panel, write_rgb
from eval_cp4_inpaint import build_scenes as cp4_scenes
from eval_cp4_inpaint import photo_and_depth, run_scene
from src.depth import load_photo
from src.segmentation import make_subject_alpha

TEAM_SCENES = [
    ("segmentation_1", "Portrait A", (3440, 5000)),
    ("segmentation_2", "Portrait B", (2650, 3200)),
    ("coffee", "Object A", (590, 770)),
    ("cup", "Object B", (966, 1288)),
    ("landscape", "Landscape", (480, 1128)),
    ("person", "Challenging", (768, 608)),
]
METHODS = [
    ("No fill", None),
    ("cv2 Telea", dict(method="telea", cleanup=False)),
    ("Team propagate", dict(method="propagate", cleanup=False)),
    ("Background-first", dict(method="plate", cleanup=False)),
    ("Background-first + cleanup", dict(method="plate", cleanup=True)),
]
VIDEO_GRID = ["No fill", "cv2 Telea", "Background-first + cleanup"]
TEAM_DEFAULT = "Background-first + cleanup"
FIGURE_COLUMNS = ["No fill", "cv2 Telea", "Background-first + cleanup", "Ground truth"]


def build_cp5_scenes() -> dict:
    cp4 = cp4_scenes()
    scenes = {"can_on_cup": dict(cp4["can_on_cup"], kind="Scored (truth known)"),
              "can_closet": dict(cp4["can_closet"], kind="Occlusion, own photo")}
    for name, kind, focus in TEAM_SCENES:
        rgb, depth = photo_and_depth(name)
        _, scale = load_photo(f"data/input/{name}.jpg", max_side=640)
        h, w = rgb.shape[:2]
        fxy = (min(w - 1, round(focus[0] * scale)), min(h - 1, round(focus[1] * scale)))
        alpha = make_subject_alpha(rgb, depth, fxy)
        scenes[name] = dict(rgb=rgb, depth=depth, alpha=alpha, truth_bg=None, truth_depth=None, kind=kind,
                            note=f"{kind}; team CP5 photo and focus point {focus}; pipeline mask (depth threshold)")
    return scenes


def tile(img: np.ndarray, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_NEAREST)


def paper_figure(crops: dict, order: list[str], kinds: dict, height: int = 170, pad: int = 6) -> np.ndarray:
    rows = []
    for name in order:
        cells = []
        for col in FIGURE_COLUMNS:
            img = crops[name].get(col)
            if img is None:
                img = np.full((height, round(height * 4 / 3), 3), 255, np.uint8)
            cells.append(label_panel(tile(img, height), col if name == order[0] else ""))
        widths = [c.shape[1] for c in cells]
        row = np.full((cells[0].shape[0], sum(widths) + pad * (len(cells) + 1), 3), 255, np.uint8)
        x = pad
        for c in cells:
            row[:, x:x + c.shape[1]] = c
            x += c.shape[1] + pad
        side = np.full((row.shape[0], 150, 3), 255, np.uint8)
        cv2.putText(side, name, (6, row.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(side, kinds[name][:24], (6, row.shape[0] // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (90, 90, 90), 1, cv2.LINE_AA)
        rows.append(np.hstack([side, row]))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, pad), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    return np.vstack(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--shifts", nargs="+", type=float, default=[12, 24])
    ap.add_argument("--figure-shift", type=float, default=24)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--out", default="outputs/inpaint_cp5")
    args = ap.parse_args(argv)

    out_root = Path(args.out)
    scenes = build_cp5_scenes()
    order = args.scenes or ["can_on_cup", "can_closet"] + [n for n, _, _ in TEAM_SCENES]
    method_rows, hole_rows, crops = [], [], {}
    for name in order:
        for s in args.shifts:
            keep = {}
            r = run_scene(name, scenes[name], s, args.frames, args.fps, out_root, methods=METHODS,
                          video_grid=VIDEO_GRID, team_default=TEAM_DEFAULT, keep=keep)
            if s == args.figure_shift:
                crops[name] = keep["crops"]
            hs = r["holes"]
            hole_rows.append({
                "scene": name, "kind": scenes[name]["kind"], "max_shift_px": s,
                "holes_before_mean_pct": round(100 * hs["raw_hole_frac_mean"], 2),
                "holes_before_max_pct": round(100 * hs["raw_hole_frac_max"], 2),
                "revealed_mean_pct": round(100 * hs["disocclusion_frac_mean"], 2),
                "out_of_frame_mean_pct": round(100 * hs["out_of_frame_frac_mean"], 2),
                "stray_px_per_frame": hs["stray_px_in_revealed_area_mean"],
                "remaining_after_fill_px": max(hs["remaining_after_fill"].values()),
                "video_ok": r["video_check"]["ok"],
            })
            print(f"{name:<15} {s:>4g}px  holes {hole_rows[-1]['holes_before_mean_pct']:>5.2f}% "
                  f"(revealed {hole_rows[-1]['revealed_mean_pct']:.2f}%, out-of-frame "
                  f"{hole_rows[-1]['out_of_frame_mean_pct']:.2f}%), stray {hs['stray_px_in_revealed_area_mean']}, "
                  f"remaining {hole_rows[-1]['remaining_after_fill_px']}, video ok={r['video_check']['ok']}")
            for m, v in r["methods"].items():
                method_rows.append({"scene": name, "kind": scenes[name]["kind"], "max_shift_px": s, "method": m,
                                    **{k: v[k] for k in ("mae_in_disocclusion", "frame_to_frame_change",
                                                         "unfilled_px_after", "ms_per_frame")}})
                print(f"    {m:<28} MAE {v['mae_in_disocclusion']!s:>6}  change {v['frame_to_frame_change']!s:>6}  "
                      f"{v['ms_per_frame']:>6.1f} ms/frame")

    for fname, rows in (("method_results.csv", method_rows), ("hole_table.csv", hole_rows)):
        with (out_root / fname).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    if crops:
        kinds = {n: scenes[n]["kind"] for n in crops}
        write_rgb(out_root / "paper_figure_crops.png", paper_figure(crops, [n for n in order if n in crops], kinds))
    print(f"\nwrote {out_root}")


if __name__ == "__main__":
    main()
