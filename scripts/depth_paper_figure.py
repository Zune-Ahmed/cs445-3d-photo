"""Paper figure for the depth part (Akshar, CP6 guide 9.1): where refinement helps and where it hurts.

Four close-ups from the CP5 depth ablation (data/labels/depth_ablation.json), each one
shown as photo / raw depth / refined depth, with the depth before and after refinement at
the ablation's probe points. It is sized for the paper: 6.5 in wide (the text width with
1 in margins) at 300 dpi.

The depth comes from the team's saved model output in data/depth, so no torch is needed.
Run from the repo root:
    python scripts/depth_paper_figure.py

Writes (in --out, default docs/figures/depth_paper/):
    depth_refinement.png        the figure for the paper: four close-ups, two where refinement
                                helps and two where it hurts (6.5 x 3.6 in)
    depth_refinement_small.png  only (b) and (c), one where it helps and one where it hurts,
                                for when the paper is short on space (6.5 x 1.9 in)
    depth_refinement.json       every number in them (the same values as docs/figures/depth_cp5/ablation.json)
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.patheffects as effects

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src import depth as D
import depth_ablation as A

# photo, close-up label in data/labels/depth_ablation.json, title in the figure, and zoom
# (zoom 1 shows the whole close-up box; 1.5 shows the middle two thirds, around the probe points)
PANELS = [
    {"photo": "coffee.jpg", "closeup": "mug handle", "title": "Mug handle against the wall: helps", "zoom": 1.5},
    {"photo": "landscape.jpg", "closeup": "pine top against the sky", "title": "Pine branches against the sky: helps", "zoom": 1.0},
    {"photo": "segmentation_1.jpg", "closeup": "hat brim and crown against the pale sky",
     "title": "Hat brim and crown against a pale sky: hurts", "zoom": 1.0},
    {"photo": "landscape.jpg", "closeup": "dark tree against the shadowed slope", "title": "Dark tree against a dark slope: hurts", "zoom": 1.0},
]
SMALL = [1, 2]        # the panels in depth_refinement_small.png: one where it helps, one where it hurts
HELPS = "#1a9a38"     # green ring = refinement helps at this point
HURTS = "#d42a2a"     # red ring = refinement hurts here

# layout in inches
WIDTH = 6.5
GAP = 0.04            # between the three tiles of a panel
PANEL_GAP = 0.22      # between the two panels of a row
TITLE_H = 0.19
LABEL_H = 0.14
VALUES_H = 0.29
BAR_H = 0.3


def square_box(box, probes, zoom, shape):
    """A square for one panel, kept inside the photo.

    zoom 1: the side is the close-up box's longer side, centered on the box.
    zoom > 1: a smaller square (side / zoom), centered on the probe points, so a shift of a
    few pixels is easier to see.
    """
    x0, y0, x1, y1 = box
    H, W = shape[:2]
    side = int(round(max(x1 - x0, y1 - y0) / float(zoom)))
    side = min(side, H, W)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    if zoom > 1 and len(probes) > 0:
        cx = float(np.mean([p["xy"][0] for p in probes]))
        cy = float(np.mean([p["xy"][1] for p in probes]))
    left = int(round(min(max(0, cx - side / 2.0), W - side)))
    top = int(round(min(max(0, cy - side / 2.0), H - side)))
    return left, top, left + side, top + side


def load_scene(name, args, scenes):
    """Photo, raw and refined depth at the working size, loaded once per photo."""
    if name not in scenes:
        path = os.path.join(args.photo_dir, name)
        rgb, scale = D.load_photo(path, args.max_side)
        raw, info = D.estimate_depth(rgb, photo_path=path, cache_dir=args.cache_dir, method="none")
        if info["raw"]["source"] != "cache":
            print("note: %s is not in %s, so the model ran" % (name, args.cache_dir))
        refined = D.refine_depth(rgb, raw)
        scenes[name] = {"rgb": rgb, "scale": scale, "raw": raw, "refined": refined}
    return scenes[name]


def make_panel(spec, config, args, scenes):
    """The three tiles of one panel, its probe points (in tile pixels) and their numbers."""
    name = spec["photo"]
    label = spec["closeup"]
    scene = load_scene(name, args, scenes)
    rgb = scene["rgb"]
    closeup = None
    for c in A.scaled_closeups(config[name], scene["scale"], rgb.shape):
        if c["label"] == label:
            closeup = c
    if closeup is None:
        raise ValueError("no close-up called %r for %s in %s" % (label, name, args.config))
    # the numbers come from the ablation's own close-up box, so they match ablation.json
    numbers = A.measure_closeup(rgb, scene["raw"], scene["refined"], closeup)
    x0, y0, x1, y1 = square_box(closeup["box"], closeup["probes"], spec.get("zoom", 1.0), rgb.shape)
    photo = rgb[y0:y1, x0:x1].astype(np.float32)
    photo_label = "Photo"
    if closeup["brighten"] != 1.0:
        photo = photo * closeup["brighten"]
        photo_label = "Photo (%gx brighter)" % closeup["brighten"]
    tiles = [np.clip(photo, 0, 255).astype(np.uint8),
             D.depth_to_color(scene["raw"][y0:y1, x0:x1]),
             D.depth_to_color(scene["refined"][y0:y1, x0:x1])]
    probes = []
    for p, n in zip(closeup["probes"], numbers["probes"]):
        probes.append({"x": p["xy"][0] - x0, "y": p["xy"][1] - y0, "effect": n["effect"], "label": n["label"],
                       "before": n["before"], "after": n["after"]})
    return {"photo": name, "closeup": label, "title": spec["title"], "tiles": tiles, "side": x1 - x0,
            "labels": [photo_label, "Raw depth", "Refined depth"], "probes": probes,
            "square_box_working_px": [int(x0), int(y0), int(x1), int(y1)]}


def draw(panels, out_png):
    """Two panels per row; each panel is photo / raw / refined with the probe rings and values."""
    tile = (WIDTH - 4 * GAP - PANEL_GAP) / 6.0
    row_h = TITLE_H + LABEL_H + tile + VALUES_H
    rows = (len(panels) + 1) // 2
    height = rows * row_h + BAR_H
    fig = plt.figure(figsize=(WIDTH, height), dpi=300)
    outline = [effects.withStroke(linewidth=2.2, foreground="white")]

    def axes(left, bottom, w, h):
        return fig.add_axes([left / WIDTH, bottom / height, w / WIDTH, h / height])

    for i, panel in enumerate(panels):
        row = i // 2
        col = i % 2
        left = col * (3 * tile + 2 * GAP + PANEL_GAP)
        top = height - row * row_h
        fig.text(left / WIDTH, (top - TITLE_H * 0.55) / height, "(%s) %s" % (panel["letter"], panel["title"]), fontsize=8.5,
                 fontweight="bold", va="center", ha="left")
        tile_bottom = top - TITLE_H - LABEL_H - tile
        for k in range(3):
            tl = left + k * (tile + GAP)
            fig.text((tl + tile / 2) / WIDTH, (top - TITLE_H - LABEL_H * 0.45) / height, panel["labels"][k],
                     fontsize=7, va="center", ha="center")
            ax = axes(tl, tile_bottom, tile, tile)
            # photo: smooth zoom; depth: nearest, so the real depth pixels show
            interp = "bicubic" if k == 0 else "nearest"
            ax.imshow(panel["tiles"][k], interpolation=interp, extent=(0, panel["side"], panel["side"], 0))
            ax.set_xlim(0, panel["side"])
            ax.set_ylim(panel["side"], 0)
            ax.axis("off")
            r = panel["side"] * 0.042
            for n, p in enumerate(panel["probes"]):
                color = HELPS if p["effect"] == "helps" else HURTS
                ax.add_patch(Circle((p["x"], p["y"]), r, fill=False, linewidth=2.6, edgecolor="white"))
                ax.add_patch(Circle((p["x"], p["y"]), r, fill=False, linewidth=1.3, edgecolor=color))
                ax.text(p["x"] + r * 1.15, p["y"] - r * 1.15, str(n + 1), fontsize=6.5, color=color,
                        fontweight="bold", ha="left", va="bottom", path_effects=outline)
        y = tile_bottom - 0.11
        for n, p in enumerate(panel["probes"]):
            color = HELPS if p["effect"] == "helps" else HURTS
            text = "%d: %s, %.2f raw, %.2f refined" % (n + 1, p["label"], p["before"], p["after"])
            fig.text(left / WIDTH, y / height, text, fontsize=7, color=color, va="center", ha="left")
            y -= 0.125

    # depth color scale
    bar_w = 1.6
    bar = axes((WIDTH - bar_w) / 2, BAR_H * 0.38, bar_w, 0.07)
    ramp = np.tile(np.linspace(0.0, 1.0, 256, dtype=np.float32), (8, 1))
    bar.imshow(D.depth_to_color(ramp), aspect="auto", interpolation="bilinear")
    bar.axis("off")
    mid = (BAR_H * 0.38 + 0.035) / height
    fig.text(((WIDTH - bar_w) / 2 - 0.06) / WIDTH, mid, "far (0)", fontsize=7, ha="right", va="center")
    fig.text(((WIDTH + bar_w) / 2 + 0.06) / WIDTH, mid, "near (1)", fontsize=7, ha="left", va="center")
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    return height


def main(argv=None):
    parser = argparse.ArgumentParser(description="Depth refinement figure for the paper (helps vs hurts).")
    parser.add_argument("--config", default=os.path.join("data", "labels", "depth_ablation.json"))
    parser.add_argument("--photo-dir", default=os.path.join("data", "input"))
    parser.add_argument("--cache-dir", default=os.path.join("data", "depth"), help="the team's saved model output")
    parser.add_argument("--out", default=os.path.join("docs", "figures", "depth_paper"))
    parser.add_argument("--max-side", type=int, default=960, help="same working size as the depth CLI and the ablation")
    args = parser.parse_args(argv)

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]

    with open(args.config) as f:
        config = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    scenes = {}
    panels = []
    for i, spec in enumerate(PANELS):
        panel = make_panel(spec, config, args, scenes)
        panel["letter"] = "abcdefgh"[i]
        panels.append(panel)
    out_png = os.path.join(args.out, "depth_refinement.png")
    height = draw(panels, out_png)
    small = [dict(panels[i]) for i in SMALL]
    for k in range(len(small)):
        small[k]["letter"] = "ab"[k]
    small_png = os.path.join(args.out, "depth_refinement_small.png")
    small_height = draw(small, small_png)

    record = {"figure": out_png.replace(os.sep, "/"), "size_inches": [WIDTH, round(height, 2)],
              "small_figure": small_png.replace(os.sep, "/"), "small_size_inches": [WIDTH, round(small_height, 2)],
              "small_panels": [panels[i]["letter"] for i in SMALL],
              "dpi": 300, "interface_version": D.INTERFACE_VERSION, "panels": []}
    for panel in panels:
        record["panels"].append({"letter": panel["letter"], "title": panel["title"], "photo": panel["photo"], "closeup": panel["closeup"],
                                 "square_box_working_px": panel["square_box_working_px"],
                                 "probes": [{"label": p["label"], "effect": p["effect"], "raw": p["before"],
                                             "refined": p["after"]} for p in panel["probes"]]})
    with open(os.path.join(args.out, "depth_refinement.json"), "w") as f:
        json.dump(record, f, indent=2)
    print("wrote %s (%.1f x %.1f in at 300 dpi) and %s (%.1f x %.1f in)" % (out_png, WIDTH, height, small_png, WIDTH, small_height))
    return record


if __name__ == "__main__":
    main()
