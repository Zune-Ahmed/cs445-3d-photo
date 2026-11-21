"""Raw vs refined depth comparison (Akshar, CP4 section 7.1; reused for the CP5 depth ablation).

For each photo this makes one labeled figure:
  - top row: the photo with the numbered near/far points and the zoom boxes,
    the raw depth (the model output stretched to 0-1, no refinement) and the
    refined depth (refine_depth with the frozen defaults)
  - one row per zoom box, with the same crop from all three
  - the near/far ordering checks, one line per pair

A zoom box marked "limitation": true in the zooms file also gets a bigger
figure of its own, with the depth at its probe points and the quick subject
mask from both maps.

Outputs (in --out): <photo>_raw_vs_refined.png, <photo>_limitation.png when
there is a limitation box, checks.json + checks.md with all the numbers, and
settings.json, a copy of the frozen depth settings (src/depth.py FROZEN_SETTINGS)
that made them.

Run from the repo root. Photos that are in data/depth need no torch:
    python scripts/depth_compare.py --photos data/input/segmentation_1.jpg data/input/coffee.jpg
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import depth as D

NEAR_COLOR = (235, 40, 40)      # red ring = point that should be near (RGB)
FAR_COLOR = (40, 140, 255)      # blue ring = point that should be far
BOX_COLOR = (255, 220, 0)       # yellow = zoom box


def scaled_pairs(labels, name, scale, shape):
    """Near/far pairs for one photo, moved from original pixels to the working size."""
    H, W = shape[:2]
    pairs = []
    for item in labels.get(name, []):
        near = (item["near"][0] * scale, item["near"][1] * scale)
        far = (item["far"][0] * scale, item["far"][1] * scale)
        inside = True
        for x, y in [near, far]:
            if x < 0 or y < 0 or x > W - 1 or y > H - 1:
                inside = False
        if inside:
            pairs.append((near, far, item.get("note", "")))
        else:
            print("skipping a near/far pair outside the photo:", item)
    return pairs


def scaled_zooms(zoom_boxes, name, scale, shape):
    """Zoom boxes (and their probe points) for one photo, at the working size."""
    H, W = shape[:2]
    zooms = []
    for item in zoom_boxes.get(name, []):
        x0 = min(max(0, int(round(item["box"][0] * scale))), W)
        y0 = min(max(0, int(round(item["box"][1] * scale))), H)
        x1 = min(max(0, int(round(item["box"][2] * scale))), W)
        y1 = min(max(0, int(round(item["box"][3] * scale))), H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            print("skipping a zoom box outside the photo:", item["box"])
            continue
        probes = []
        for p in item.get("probes", []):
            probes.append(((p["xy"][0] * scale, p["xy"][1] * scale), p.get("label", "")))
        zooms.append({"box": (x0, y0, x1, y1), "label": item.get("label", ""),
                      "limitation": bool(item.get("limitation", False)), "probes": probes})
    return zooms


def draw_marks(img, pairs, zooms):
    """Numbered near (red) / far (blue) rings and the zoom boxes, sized for the photo."""
    out = img.copy()
    H = out.shape[0]
    r = max(6, H // 55)
    thick = max(2, H // 240)
    font_scale = max(0.5, H / 650.0)
    for i in range(len(zooms)):
        x0, y0, x1, y1 = zooms[i]["box"]
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), BOX_COLOR, thick)
        cv2.putText(out, "z" + str(i + 1), (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, BOX_COLOR, thick, cv2.LINE_AA)
    for i in range(len(pairs)):
        near, far, note = pairs[i]
        for xy, color in [(near, NEAR_COLOR), (far, FAR_COLOR)]:
            x = int(round(xy[0]))
            y = int(round(xy[1]))
            cv2.circle(out, (x, y), r, (255, 255, 255), thick + 2)
            cv2.circle(out, (x, y), r, color, thick)
            cv2.putText(out, str(i + 1), (x + r + 2, y + r // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick + 2, cv2.LINE_AA)
            cv2.putText(out, str(i + 1), (x + r + 2, y + r // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick, cv2.LINE_AA)
    return out


def check_pairs(raw, refined, pairs):
    """Depth at both points of every pair, and whether the near one comes out nearer."""
    rows = []
    for near, far, note in pairs:
        row = {"note": note, "near_xy": [round(near[0], 1), round(near[1], 1)], "far_xy": [round(far[0], 1), round(far[1], 1)]}
        for key, depth in [("raw", raw), ("refined", refined)]:
            n = D.sample_depth(depth, near)
            f = D.sample_depth(depth, far)
            row[key] = {"near": round(n, 3), "far": round(f, 3), "margin": round(n - f, 3), "ok": bool(n > f)}
        rows.append(row)
    return rows


def pair_line(i, row):
    parts = ["%d. %s:" % (i + 1, row["note"])]
    for key in ["raw", "refined"]:
        v = row[key]
        if v["ok"]:
            verdict = "OK"
        else:
            verdict = "WRONG ORDER"
        parts.append("%s %.2f vs %.2f (%+.2f) %s" % (key, v["near"], v["far"], v["margin"], verdict))
    return "  ".join(parts)


def compare_figure(rgb, raw, refined, pairs, zooms, checks, radius, align, tile_h=360, zoom_h=240):
    marked = draw_marks(rgb, pairs, zooms)
    raw_c = draw_marks(D.depth_to_color(raw), pairs, zooms)
    ref_c = draw_marks(D.depth_to_color(refined), pairs, zooms)
    top_h = D._tile_height(rgb.shape, tile_h)
    top = D._row([
        D._tile(marked, "photo: near = red, far = blue", top_h, ["yellow boxes = zooms below"]),
        D._tile(raw_c, "raw depth (model, 2-98% stretch)", top_h, ["edge alignment %.2f" % align["raw"]]),
        D._tile(ref_c, "refined (joint bilateral, r=%d, 2 passes)" % radius, top_h, ["edge alignment %.2f" % align["refined"]]),
    ])
    rows = [top]
    raw_color = D.depth_to_color(raw)
    ref_color = D.depth_to_color(refined)
    for i in range(len(zooms)):
        x0, y0, x1, y1 = zooms[i]["box"]
        h = D._tile_height((y1 - y0, x1 - x0), zoom_h)
        crop_row = D._row([
            D._tile(rgb[y0:y1, x0:x1], "photo", h),
            D._tile(raw_color[y0:y1, x0:x1], "raw", h),
            D._tile(ref_color[y0:y1, x0:x1], "refined", h),
        ])
        rows.append(np.vstack([D._strip(crop_row.shape[1], "zoom z%d: %s" % (i + 1, zooms[i]["label"]), 26), crop_row]))
    width = 0
    for r in rows:
        width = max(width, r.shape[1])
    raw_ok = 0
    ref_ok = 0
    for row in checks:
        raw_ok += int(row["raw"]["ok"])
        ref_ok += int(row["refined"]["ok"])
    lines = [D._strip(width, "near/far ordering (depth 1 = near): raw %d/%d correct, refined %d/%d correct"
                      % (raw_ok, len(checks), ref_ok, len(checks)), 26)]
    for i in range(len(checks)):
        lines.append(D._strip(width, pair_line(i, checks[i])))
    rows.append(np.vstack(lines))
    return D._stack(rows)


def change_map(rgb, raw, refined, full=0.3):
    """Where refinement moved the depth, on a dimmed photo: green = refined is
    nearer, red = refined is farther, full color at a change of `full` or more."""
    gray = rgb.astype(np.float32).mean(axis=2) * 0.4
    out = np.dstack([gray, gray, gray])
    diff = refined - raw
    amount = np.clip(np.abs(diff) / full, 0.0, 1.0)
    red = out[:, :, 0]
    green = out[:, :, 1]
    out[:, :, 0] = np.where(diff < 0, red + (255 - red) * amount, red)
    out[:, :, 1] = np.where(diff > 0, green + (255 - green) * amount, green)
    return np.clip(out, 0, 255).astype(np.uint8)


def limitation_figure(rgb, raw, refined, zoom, level, zoom_h=300):
    """Bigger look at one hard edge, in two rows: photo / raw / refined, then
    where refinement moved the depth and the quick subject mask (depth >= level)
    from both maps. Below: how many pixels moved, and the depth at the probe points."""
    x0, y0, x1, y1 = zoom["box"]
    crop = rgb[y0:y1, x0:x1]
    raw_crop = raw[y0:y1, x0:x1]
    ref_crop = refined[y0:y1, x0:x1]
    probes_here = []
    for xy, label in zoom["probes"]:
        probes_here.append(((xy[0] - x0, xy[1] - y0), label))
    h = D._tile_height((y1 - y0, x1 - x0), zoom_h)

    def marks(img):
        # numbered probe points, drawn after resizing so they stay small and sharp
        scale = h / float(y1 - y0)
        new_w = int(round((x1 - x0) * scale))
        out = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_NEAREST)
        for k in range(len(probes_here)):
            x = int(round(probes_here[k][0][0] * scale))
            y = int(round(probes_here[k][0][1] * scale))
            cv2.circle(out, (x, y), 6, (255, 255, 255), 3)
            cv2.circle(out, (x, y), 6, (0, 170, 255), 2)
            cv2.putText(out, str(k + 1), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(out, str(k + 1), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 170, 255), 1, cv2.LINE_AA)
        return out

    row1 = D._row([
        D._tile(marks(crop), "photo", h),
        D._tile(marks(D.depth_to_color(raw_crop)), "raw depth", h),
        D._tile(marks(D.depth_to_color(ref_crop)), "refined depth", h),
    ])
    row2 = D._row([
        D._tile(marks(change_map(crop, raw_crop, ref_crop)), "change: green = nearer, red = farther", h),
        D._mask_tile(crop, raw_crop >= level, "raw: depth >= %.2f" % level, h),
        D._mask_tile(crop, ref_crop >= level, "refined: depth >= %.2f" % level, h),
    ])
    width = max(row1.shape[1], row2.shape[1])
    rows = [np.vstack([D._strip(width, "hard edge: " + zoom["label"], 26), D._stack([row1, row2], gap=6)])]

    near = raw_crop >= level
    pushed = near & (ref_crop < raw_crop - 0.1)
    pulled = (~near) & (ref_crop > raw_crop + 0.1)
    kept, added = D.mask_change(near, ref_crop >= level)
    stats = {"near_pixels": int(near.sum()), "pushed_back": int(pushed.sum()),
             "pushed_back_share": round(float(pushed.sum()) / max(1, int(near.sum())), 3),
             "pulled_forward": int(pulled.sum()), "mask_kept": round(kept, 3), "mask_added": round(added, 3)}
    lines = [D._strip(width, "in this crop refinement pushes %d near pixels (%.1f%%) back by more than 0.1 and pulls %d far pixels forward by more than 0.1"
                      % (stats["pushed_back"], 100 * stats["pushed_back_share"], stats["pulled_forward"])),
             D._strip(width, "quick mask (depth >= %.2f): refined keeps %.1f%% of the raw mask and adds %.1f%%"
                      % (level, 100 * kept, 100 * added))]
    probe_rows = []
    for k in range(len(zoom["probes"])):
        xy, label = zoom["probes"][k]
        r = D.sample_depth(raw, xy)
        f = D.sample_depth(refined, xy)
        probe_rows.append({"label": label, "xy": [round(xy[0], 1), round(xy[1], 1)], "raw": round(r, 3), "refined": round(f, 3)})
        lines.append(D._strip(width, "%d. %s: raw %.2f, refined %.2f" % (k + 1, label, r, f)))
    rows.append(np.vstack(lines))
    return D._stack(rows), probe_rows, stats


def markdown_table(name, result):
    out = []
    out.append("### " + name)
    out.append("")
    out.append("Working size %dx%d, depth from %s, refinement %s r=%d x%d in %.1f s. Edge alignment raw %.2f, refined %.2f."
               % (result["size"][0], result["size"][1], result["source"], result["refine"]["method"], result["refine"]["radius"],
                  result["refine"]["iterations"], result["refine"]["seconds"], result["edge_alignment"]["raw"],
                  result["edge_alignment"]["refined"]))
    out.append("")
    out.append("| # | Near vs far | Raw near / far (margin) | Refined near / far (margin) | Order |")
    out.append("|---|---|---|---|---|")
    for i in range(len(result["pairs"])):
        row = result["pairs"][i]
        order = "OK"
        if not (row["raw"]["ok"] and row["refined"]["ok"]):
            order = "raw %s, refined %s" % ("OK" if row["raw"]["ok"] else "wrong", "OK" if row["refined"]["ok"] else "wrong")
        out.append("| %d | %s | %.2f / %.2f (%+.2f) | %.2f / %.2f (%+.2f) | %s |" % (
            i + 1, row["note"], row["raw"]["near"], row["raw"]["far"], row["raw"]["margin"],
            row["refined"]["near"], row["refined"]["far"], row["refined"]["margin"], order))
    if len(result["zooms"]) > 0:
        out.append("")
        out.append("| Zoom | Edge alignment raw | Edge alignment refined |")
        out.append("|---|---|---|")
        for z in result["zooms"]:
            out.append("| %s | %.2f | %.2f |" % (z["label"], z["edge_alignment"]["raw"], z["edge_alignment"]["refined"]))
    if "limitation" in result:
        lim = result["limitation"]
        out.append("")
        c = lim["change"]
        out.append("Hard edge (%s), quick mask level %.2f. Refinement pushes %d of the %d near pixels in the crop (%.1f%%) back by more than 0.1 "
                   "and pulls %d far pixels forward by more than 0.1. The refined mask keeps %.1f%% of the raw one and adds %.1f%%."
                   % (lim["label"], lim["level"], c["pushed_back"], c["near_pixels"], 100 * c["pushed_back_share"], c["pulled_forward"],
                      100 * c["mask_kept"], 100 * c["mask_added"]))
        out.append("")
        out.append("| Probe | Raw | Refined |")
        out.append("|---|---|---|")
        for p in lim["probes"]:
            out.append("| %s | %.2f | %.2f |" % (p["label"], p["raw"], p["refined"]))
    out.append("")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Labeled raw vs refined depth comparison with near/far checks.")
    parser.add_argument("--photos", nargs="+", required=True)
    parser.add_argument("--out", default=os.path.join("docs", "figures", "depth_cp4"))
    parser.add_argument("--cache-dir", default=os.path.join("data", "depth"), help="the team's saved model output")
    parser.add_argument("--labels", default=os.path.join("data", "labels", "near_far_points.json"))
    parser.add_argument("--zooms", default=os.path.join("data", "labels", "zoom_boxes.json"))
    parser.add_argument("--max-side", type=int, default=960, help="same working size as the depth CLI")
    args = parser.parse_args(argv)

    labels = {}
    if args.labels and os.path.exists(args.labels):
        with open(args.labels) as f:
            labels = json.load(f)
    zoom_boxes = {}
    if args.zooms and os.path.exists(args.zooms):
        with open(args.zooms) as f:
            zoom_boxes = json.load(f)
    os.makedirs(args.out, exist_ok=True)

    results = {}
    for path in args.photos:
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        rgb, scale = D.load_photo(path, args.max_side)
        raw, info = D.estimate_depth(rgb, photo_path=path, cache_dir=args.cache_dir, method="none")
        start = time.time()
        refined = D.refine_depth(rgb, raw)
        seconds = time.time() - start
        radius = D.default_radius(raw.shape)

        pairs = scaled_pairs(labels, name, scale, rgb.shape)
        zooms = scaled_zooms(zoom_boxes, name, scale, rgb.shape)
        checks = check_pairs(raw, refined, pairs)
        align = {"raw": round(D.edge_alignment(rgb, raw), 3), "refined": round(D.edge_alignment(rgb, refined), 3)}
        zoom_rows = []
        for z in zooms:
            x0, y0, x1, y1 = z["box"]
            zoom_rows.append({"label": z["label"], "box": [x0, y0, x1, y1], "edge_alignment": {
                "raw": round(D.edge_alignment(rgb[y0:y1, x0:x1], raw[y0:y1, x0:x1]), 3),
                "refined": round(D.edge_alignment(rgb[y0:y1, x0:x1], refined[y0:y1, x0:x1]), 3)}})

        figure = compare_figure(rgb, raw, refined, pairs, zooms, checks, radius, align)
        D.save_rgb(figure, os.path.join(args.out, stem + "_raw_vs_refined.png"))
        result = {"photo": name, "size": [int(rgb.shape[1]), int(rgb.shape[0])], "scale": round(scale, 5),
                  "source": info["raw"]["source"], "model": info.get("raw", {}).get("model"),
                  "interface_version": info.get("interface_version"),
                  "warnings": info["warnings"],
                  "refine": {"method": "bilateral", "radius": radius, "sigma_color": 0.1, "iterations": 2, "seconds": round(seconds, 1)},
                  "edge_alignment": align, "pairs": checks, "zooms": zoom_rows}

        for z in zooms:
            if z["limitation"]:
                if len(pairs) > 0:
                    level = D.mask_level(raw, pairs[0][0], pairs[0][1])
                else:
                    level = D.mask_level(raw)
                lim_fig, probe_rows, stats = limitation_figure(rgb, raw, refined, z, level)
                D.save_rgb(lim_fig, os.path.join(args.out, stem + "_limitation.png"))
                result["limitation"] = {"label": z["label"], "box": list(z["box"]), "level": round(level, 3),
                                        "probes": probe_rows, "change": stats}
                break
        results[name] = result

        ok_raw = 0
        ok_ref = 0
        for c in checks:
            ok_raw += int(c["raw"]["ok"])
            ok_ref += int(c["refined"]["ok"])
        print("%s: %dx%d from %s, near/far raw %d/%d, refined %d/%d, edge alignment %.2f -> %.2f, refine %.1f s"
              % (name, rgb.shape[1], rgb.shape[0], info["raw"]["source"], ok_raw, len(checks), ok_ref, len(checks),
                 align["raw"], align["refined"], seconds))

    with open(os.path.join(args.out, "checks.json"), "w") as f:
        json.dump(results, f, indent=2)
    md = ["# Raw vs refined depth: near/far checks", "",
          "Made by `python scripts/depth_compare.py`. Depth is 0-1 with 1 = near; margin = near minus far.", ""]
    for name in results:
        md.append(markdown_table(name, results[name]))
    with open(os.path.join(args.out, "checks.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump(D.FROZEN_SETTINGS, f, indent=2)
    return results


if __name__ == "__main__":
    main()
