"""Depth ablation: raw vs refined depth on several scenes (Akshar, CP5 section 8.1).

For every photo in the ablation file (data/labels/depth_ablation.json) this
compares the raw depth (the model output stretched to 0-1, no refinement) with
the refined depth (refine_depth with the frozen defaults):
  - near/far order at the hand-picked pairs in data/labels/near_far_points.json
  - edge alignment for the whole photo and for each close-up
  - how many pixels of each close-up refinement moves by more than 0.1
  - the depth before and after at probe points, each one marked in the
    ablation file as a place where refinement "helps" or "hurts"

Outputs (in --out):
  depth_ablation.png          the labeled before/after figure, one row per scene
  <photo>_raw_vs_refined.png  a bigger look at each scene, with its near/far pairs
  ablation.md, ablation.json  every number
  settings.json               a copy of the frozen depth settings that made them

Run from the repo root. Photos that are in data/depth need no torch:
    python scripts/depth_ablation.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src import depth as D
import depth_compare as C

HELPS_COLOR = (40, 190, 60)     # green ring = refinement helps here (RGB)
HURTS_COLOR = (235, 40, 40)     # red ring = refinement hurts here
BOX_COLOR = (255, 220, 0)       # yellow = close-up box
FONT = cv2.FONT_HERSHEY_SIMPLEX
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def scaled_closeups(entry, scale, shape):
    """Close-up boxes and probe points of one photo, moved from original pixels to the working size."""
    H, W = shape[:2]
    closeups = []
    count = 0
    for item in entry.get("closeups", []):
        x0 = min(max(0, int(round(item["box"][0] * scale))), W)
        y0 = min(max(0, int(round(item["box"][1] * scale))), H)
        x1 = min(max(0, int(round(item["box"][2] * scale))), W)
        y1 = min(max(0, int(round(item["box"][3] * scale))), H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            print("skipping a close-up box outside the photo:", item["box"])
            continue
        probes = []
        for p in item.get("probes", []):
            x = p["xy"][0] * scale
            y = p["xy"][1] * scale
            if x < 0 or y < 0 or x > W - 1 or y > H - 1:
                print("skipping a probe outside the photo:", p)
                continue
            probes.append({"xy": (x, y), "label": p.get("label", ""), "effect": p.get("effect", ""),
                           "size": int(p.get("size", 5)), "letter": LETTERS[count % len(LETTERS)]})
            count += 1
        closeups.append({"box": (x0, y0, x1, y1), "label": item.get("label", ""), "probes": probes,
                         "brighten": float(item.get("brighten", 1.0))})
    return closeups


def measure_closeup(rgb, raw, refined, closeup):
    """Edge alignment, moved pixels and probe depths for one close-up."""
    x0, y0, x1, y1 = closeup["box"]
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    before = np.ascontiguousarray(raw[y0:y1, x0:x1])
    after = np.ascontiguousarray(refined[y0:y1, x0:x1])
    diff = after - before
    probes = []
    for p in closeup["probes"]:
        b = D.sample_depth(raw, p["xy"], p["size"])
        a = D.sample_depth(refined, p["xy"], p["size"])
        probes.append({"letter": p["letter"], "label": p["label"], "effect": p["effect"], "size": p["size"],
                       "xy": [round(p["xy"][0], 1), round(p["xy"][1], 1)],
                       "before": round(b, 3), "after": round(a, 3), "change": round(a - b, 3)})
    return {"label": closeup["label"], "box": list(closeup["box"]),
            "edge_alignment": {"before": round(D.edge_alignment(crop, before), 3),
                               "after": round(D.edge_alignment(crop, after), 3)},
            "moved_farther": int((diff < -0.1).sum()), "moved_nearer": int((diff > 0.1).sum()),
            "moved_share": round(float((np.abs(diff) > 0.1).mean()), 4), "probes": probes}


def mark_probes(img, closeup, scale):
    """Lettered rings at the probe points (green = helps, red = hurts), drawn at tile size."""
    x0, y0 = closeup["box"][0], closeup["box"][1]
    for p in closeup["probes"]:
        x = int(round((p["xy"][0] - x0) * scale))
        y = int(round((p["xy"][1] - y0) * scale))
        color = HURTS_COLOR
        if p["effect"] == "helps":
            color = HELPS_COLOR
        cv2.circle(img, (x, y), 7, (255, 255, 255), 3)
        cv2.circle(img, (x, y), 7, color, 2)
        cv2.putText(img, p["letter"], (x + 9, y - 6), FONT, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, p["letter"], (x + 9, y - 6), FONT, 0.6, color, 2, cv2.LINE_AA)
    return img


def closeup_tiles(rgb, raw, refined, closeup, number, h):
    """photo / before / after of one close-up, zoomed to height h with sharp pixels.
    A dark close-up can be brightened (only the photo tile, and its label says so)."""
    x0, y0, x1, y1 = closeup["box"]
    scale = h / float(y1 - y0)
    w = max(1, int(round((x1 - x0) * scale)))
    tiles = []
    photo = rgb
    photo_label = "%d: photo" % number
    if closeup["brighten"] != 1.0:
        photo = np.clip(rgb.astype(np.float32) * closeup["brighten"], 0, 255).astype(np.uint8)
        photo_label = "%d: photo (%gx brighter)" % (number, closeup["brighten"])
    images = [photo, D.depth_to_color(raw), D.depth_to_color(refined)]
    labels = [photo_label, "%d: before" % number, "%d: after" % number]
    for i in range(3):
        big = cv2.resize(np.ascontiguousarray(images[i][y0:y1, x0:x1]), (w, h), interpolation=cv2.INTER_NEAREST)
        tiles.append(D._tile(mark_probes(big, closeup, scale), labels[i], h))
    return tiles


def photo_with_boxes(rgb, closeups, h):
    """The photo at tile size with the numbered close-up boxes (drawn after resizing, so they stay visible)."""
    scale = h / float(rgb.shape[0])
    w = max(1, int(round(rgb.shape[1] * scale)))
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    for i in range(len(closeups)):
        x0, y0, x1, y1 = closeups[i]["box"]
        p0 = (int(round(x0 * scale)), int(round(y0 * scale)))
        p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
        cv2.rectangle(small, p0, p1, BOX_COLOR, 2)
        text_at = (max(0, p0[0] - 14), max(12, p0[1] + 12))
        cv2.putText(small, str(i + 1), text_at, FONT, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(small, str(i + 1), text_at, FONT, 0.45, BOX_COLOR, 1, cv2.LINE_AA)
    return small


def scene_block(rgb, raw, refined, result, closeups, h):
    """One row of the ablation figure: header, the tiles, and one line per probe."""
    tiles = [D._tile(photo_with_boxes(rgb, closeups, h), "photo", h),
             D._tile(D.depth_to_color(raw), "before (raw)", h),
             D._tile(D.depth_to_color(refined), "after (refined)", h)]
    for i in range(len(closeups)):
        tiles += closeup_tiles(rgb, raw, refined, closeups[i], i + 1, h)
    row = D._row(tiles)
    near_far = result["near_far"]
    header = "%s, %s. Near/far order: %d/%d before, %d/%d after. Edge alignment: %.2f before, %.2f after." % (
        result["role"], result["photo"], near_far["before_ok"], near_far["pairs"], near_far["after_ok"], near_far["pairs"],
        result["edge_alignment"]["before"], result["edge_alignment"]["after"])
    lines = [D._strip(row.shape[1], header, 28)]
    lines.append(row)
    for i in range(len(result["closeups"])):
        for p in result["closeups"][i]["probes"]:
            lines.append(D._strip(row.shape[1], "%s. %s (close-up %d): %.2f before, %.2f after, so refinement %s" % (
                p["letter"], p["label"], i + 1, p["before"], p["after"], p["effect"])))
    return np.vstack(lines)


def markdown(results):
    out = ["# Depth ablation: raw (before) vs refined (after)", "",
           "Made by `python scripts/depth_ablation.py`. Depth is 0-1 with 1 = near. Refinement is `refine_depth` with the frozen "
           "CP4 defaults (joint bilateral, radius = short side / 80, 2 passes).", "",
           "## Scenes", "",
           "| Scene | Photo | Size | Near/far right, before | After | Edge alignment, before | After | Pixels moved > 0.1 | Refinement time |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name in results:
        r = results[name]
        out.append("| %s | `%s` | %dx%d | %d/%d | %d/%d | %.2f | %.2f | %.2f%% | %.1f s |" % (
            r["role"], name, r["size"][0], r["size"][1], r["near_far"]["before_ok"], r["near_far"]["pairs"],
            r["near_far"]["after_ok"], r["near_far"]["pairs"], r["edge_alignment"]["before"], r["edge_alignment"]["after"],
            100 * r["moved_share"], r["refine_seconds"]))
    out += ["", "## Near/far pairs", "", "| Scene | Near vs far | Before: near / far (margin) | After: near / far (margin) |", "|---|---|---|---|"]
    for name in results:
        for p in results[name]["pairs"]:
            out.append("| %s | %s | %.2f / %.2f (%+.2f)%s | %.2f / %.2f (%+.2f)%s |" % (
                name, p["note"], p["raw"]["near"], p["raw"]["far"], p["raw"]["margin"], "" if p["raw"]["ok"] else " WRONG",
                p["refined"]["near"], p["refined"]["far"], p["refined"]["margin"], "" if p["refined"]["ok"] else " WRONG"))
    out += ["", "## Close-ups", "", "| Scene | Close-up | Edge alignment, before | After | Moved farther > 0.1 | Moved nearer > 0.1 |", "|---|---|---|---|---|---|"]
    for name in results:
        for i in range(len(results[name]["closeups"])):
            c = results[name]["closeups"][i]
            out.append("| %s | %d. %s | %.2f | %.2f | %d px | %d px |" % (
                name, i + 1, c["label"], c["edge_alignment"]["before"], c["edge_alignment"]["after"], c["moved_farther"], c["moved_nearer"]))
    out += ["", "## Probe points", "", "| Scene | Point | Refinement | Before | After | Change |", "|---|---|---|---|---|---|"]
    for name in results:
        for c in results[name]["closeups"]:
            for p in c["probes"]:
                out.append("| %s | %s. %s | %s | %.2f | %.2f | %+.2f |" % (name, p["letter"], p["label"], p["effect"], p["before"], p["after"], p["change"]))
    out.append("")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Raw vs refined depth ablation over several scenes.")
    parser.add_argument("--config", default=os.path.join("data", "labels", "depth_ablation.json"))
    parser.add_argument("--labels", default=os.path.join("data", "labels", "near_far_points.json"))
    parser.add_argument("--photo-dir", default=os.path.join("data", "input"))
    parser.add_argument("--cache-dir", default=os.path.join("data", "depth"), help="the team's saved model output")
    parser.add_argument("--out", default=os.path.join("docs", "figures", "depth_cp5"))
    parser.add_argument("--max-side", type=int, default=960, help="same working size as the depth CLI")
    parser.add_argument("--tile", type=int, default=180, help="tile height in the ablation figure")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        config = json.load(f)
    labels = {}
    if args.labels and os.path.exists(args.labels):
        with open(args.labels) as f:
            labels = json.load(f)
    os.makedirs(args.out, exist_ok=True)

    results = {}
    blocks = []
    for name in config:
        stem = os.path.splitext(name)[0]
        path = os.path.join(args.photo_dir, name)
        rgb, scale = D.load_photo(path, args.max_side)
        raw, info = D.estimate_depth(rgb, photo_path=path, cache_dir=args.cache_dir, method="none")
        start = time.time()
        refined = D.refine_depth(rgb, raw)
        seconds = time.time() - start

        pairs = C.scaled_pairs(labels, name, scale, rgb.shape)
        checks = C.check_pairs(raw, refined, pairs)
        closeups = scaled_closeups(config[name], scale, rgb.shape)
        before_ok = 0
        after_ok = 0
        for c in checks:
            before_ok += int(c["raw"]["ok"])
            after_ok += int(c["refined"]["ok"])
        result = {"photo": name, "role": config[name].get("role", stem), "size": [int(rgb.shape[1]), int(rgb.shape[0])],
                  "source": info["raw"]["source"], "interface_version": info.get("interface_version"),
                  "refine_seconds": round(seconds, 1),
                  "edge_alignment": {"before": round(D.edge_alignment(rgb, raw), 3), "after": round(D.edge_alignment(rgb, refined), 3)},
                  "moved_share": round(float((np.abs(refined - raw) > 0.1).mean()), 4),
                  "near_far": {"pairs": len(checks), "before_ok": before_ok, "after_ok": after_ok},
                  "pairs": checks, "closeups": []}
        for cu in closeups:
            result["closeups"].append(measure_closeup(rgb, raw, refined, cu))
        results[name] = result
        blocks.append(scene_block(rgb, raw, refined, result, closeups, args.tile))

        # a bigger look at the scene: near/far rings, close-ups and the ordering checks
        align = {"raw": result["edge_alignment"]["before"], "refined": result["edge_alignment"]["after"]}
        detail = C.compare_figure(rgb, raw, refined, pairs, closeups, checks, D.default_radius(raw.shape), align, tile_h=300, zoom_h=200)
        D.save_rgb(detail, os.path.join(args.out, stem + "_raw_vs_refined.png"))
        print("%s: %dx%d from %s, near/far %d/%d before, %d/%d after, edge alignment %.2f -> %.2f, refine %.1f s"
              % (name, rgb.shape[1], rgb.shape[0], info["raw"]["source"], before_ok, len(checks), after_ok, len(checks),
                 result["edge_alignment"]["before"], result["edge_alignment"]["after"], seconds))

    width = 0
    for b in blocks:
        width = max(width, b.shape[1])
    title = D._strip(width, "Raw (before) vs refined (after) depth, 1 = near. Yellow boxes = close-ups. "
                            "Green rings: refinement helps there; red rings: it hurts.", 30)
    D.save_rgb(D._stack([title] + blocks, gap=16), os.path.join(args.out, "depth_ablation.png"))
    with open(os.path.join(args.out, "ablation.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "ablation.md"), "w") as f:
        f.write(markdown(results))
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump(D.FROZEN_SETTINGS, f, indent=2)
    return results


if __name__ == "__main__":
    main()
