"""Generate CP5 portrait blur ablations and zoomed halo crops."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src import depth as depth_module
from src.portrait import render_depth_aware_portrait, render_portrait
from src.run_portrait import load_rgb, resize_coordinates, resize_rectangle, write_image
from src.segmentation import make_subject_alpha


STRENGTHS = {"low": 0.35, "high": 1.0}


def fit_image(image, width, height):
    image_height, image_width = image.shape[:2]
    scale = min(width / image_width, height / image_height)
    # INTER_AREA if shrinking, else INTER_LINEAR
    resized = cv2.resize(
        image,
        (
            max(1, round(image_width * scale)),
            max(1, round(image_height * scale)),
        ),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    canvas = np.full((height, width, 3), 36, dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def make_comparison(
    rgb,
    mask,
    depth,
    baseline_low,
    baseline_high,
    depth_low,
    depth_high,
):
    labels = (
        "Original",
        "Subject alpha",
        "Depth",
        "Gaussian low",
        "Gaussian high",
        "Depth-aware low",
        "Depth-aware high",
    )
    depth_gray = cv2.cvtColor(depth_module.depth_to_gray(depth), cv2.COLOR_GRAY2RGB)
    alpha_rgb = cv2.cvtColor(np.round(mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    images = (
        rgb,
        alpha_rgb,
        depth_gray,
        baseline_low,
        baseline_high,
        depth_low,
        depth_high,
    )

    cell_width, cell_height, label_height = 300, 360, 34
    sheet = np.full(
        (cell_height + label_height, cell_width * len(labels), 3),
        245,
        dtype=np.uint8,
    )
    for index, (label, image) in enumerate(zip(labels, images)):
        left = index * cell_width
        cv2.putText(
            sheet,
            label,
            (left + 8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        sheet[label_height:, left : left + cell_width] = fit_image(
            image, cell_width, cell_height
        )
    return sheet


def make_zoom_comparison(
    rgb,
    baseline,
    depth_result,
    focus_xy,
    zoom_rect=None,
):
    height, width = rgb.shape[:2]
    if zoom_rect is None:
        x, y = focus_xy
        crop_width = max(80, int(width * 0.30))
        crop_height = max(80, int(height * 0.30))
        x0 = max(0, min(width - crop_width, x - crop_width // 2))
        y0 = max(0, min(height - crop_height, y - crop_height // 2))
        crop = (x0, y0, crop_width, crop_height)
    else:
        crop = tuple(int(value) for value in zoom_rect)

    x, y, crop_width, crop_height = crop
    x1 = min(width, x + crop_width)
    y1 = min(height, y + crop_height)
    labels = ("Original crop", "Gaussian high", "Depth-aware high")
    images = (rgb[y:y1, x:x1], baseline[y:y1, x:x1], depth_result[y:y1, x:x1])

    cell_width, cell_height, label_height = 360, 260, 34
    sheet = np.full(
        (cell_height + label_height, cell_width * len(labels), 3),
        245,
        dtype=np.uint8,
    )
    for index, (label, image) in enumerate(zip(labels, images)):
        left = index * cell_width
        cv2.putText(
            sheet,
            label,
            (left + 8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        sheet[label_height:, left : left + cell_width] = fit_image(
            image, cell_width, cell_height
        )
    return sheet


def get_zoom_boxes(item, scale_x, scale_y):
    """Return labeled xywh crops scaled from the source image to the working size."""
    groups = item.get("zoom_boxes", [])
    if not isinstance(groups, list):
        raise ValueError("zoom_boxes must be a list of label-to-rectangle objects")

    boxes = []
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each zoom_boxes entry must map labels to rectangles")
        for label, rect in group.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Zoom box labels must be non-empty strings")
            try:
                scaled_rect = resize_rectangle(rect, scale_x, scale_y)
            except (TypeError, ValueError, IndexError) as error:
                raise ValueError(
                    f"Zoom box {label!r} must be [x, y, width, height]"
                ) from error
            boxes.append((label, scaled_rect))

    if boxes:
        return boxes
    return [("focus_area", None)]


def generate_cp5_portrait_results(
    config_path,
    output_dir,
    figures_dir,
    max_size=960,
    recompute_depth=False,
):
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    items = [
        item
        for item in config.get("images", [])
        if Path(item["input"]).stem in {"segmentation_1", "segmentation_2"}
    ]
    if len(items) != 2:
        raise ValueError("CP5 config must contain exactly two portrait inputs")

    rows = []
    for item in items:
        input_path = config_path.parent / item["input"]
        rgb, scale_x, scale_y = load_rgb(input_path, max_size)
        focus_xy = resize_coordinates(item["focus_xy"], scale_x, scale_y)
        grabcut_rect = item.get("grabcut_rect")
        scaled_rect = (
            resize_rectangle(grabcut_rect, scale_x, scale_y)
            if grabcut_rect is not None
            else None
        )
        zoom_boxes = get_zoom_boxes(item, scale_x, scale_y)

        start = time.perf_counter()
        if recompute_depth:
            depth, depth_info = depth_module.estimate_depth(rgb)
        else:
            depth, depth_info = depth_module.estimate_depth(
                rgb,
                photo_path=str(input_path),
                cache_dir="data/depth",
            )
        alpha = make_subject_alpha(
            rgb,
            depth,
            focus_xy,
            use_grabcut=True,
            grabcut_rect=scaled_rect,
        )

        gaussian_low = render_portrait(
            rgb, depth, focus_xy, STRENGTHS["low"], alpha=alpha
        )
        gaussian_high = render_portrait(
            rgb, depth, focus_xy, STRENGTHS["high"], alpha=alpha
        )
        depth_low = render_depth_aware_portrait(
            rgb, depth, focus_xy, STRENGTHS["low"], alpha
        )
        depth_high = render_depth_aware_portrait(
            rgb, depth, focus_xy, STRENGTHS["high"], alpha
        )
        runtime = time.perf_counter() - start

        name = Path(item["input"]).stem
        scene_dir = output_dir / name
        scene_dir.mkdir(parents=True, exist_ok=True)
        write_image(scene_dir / "original.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        write_image(
            scene_dir / "alpha.png",
            np.round(alpha * 255).astype(np.uint8),
        )
        np.save(scene_dir / "depth.npy", depth.astype(np.float32))
        write_image(
            scene_dir / "gaussian_low.png",
            cv2.cvtColor(gaussian_low, cv2.COLOR_RGB2BGR),
        )
        write_image(
            scene_dir / "gaussian_high.png",
            cv2.cvtColor(gaussian_high, cv2.COLOR_RGB2BGR),
        )
        write_image(
            scene_dir / "depth_aware_low.png",
            cv2.cvtColor(depth_low, cv2.COLOR_RGB2BGR),
        )
        write_image(
            scene_dir / "depth_aware_high.png",
            cv2.cvtColor(depth_high, cv2.COLOR_RGB2BGR),
        )

        comparison = make_comparison(
            rgb,
            alpha,
            depth,
            gaussian_low,
            gaussian_high,
            depth_low,
            depth_high,
        )
        comparison_path = figures_dir / f"{name}_comparison.png"
        write_image(comparison_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))

        for index, (label, zoom_rect) in enumerate(zoom_boxes, start=1):
            zoom = make_zoom_comparison(
                rgb,
                gaussian_high,
                depth_high,
                focus_xy,
                zoom_rect=zoom_rect,
            )
            zoom_path = figures_dir / (
                f"{name}_zoom_{index:02d}_{label}.png"
            )
            write_image(zoom_path, cv2.cvtColor(zoom, cv2.COLOR_RGB2BGR))

        metadata = {
            "input": str(input_path),
            "shape": [rgb.shape[0], rgb.shape[1]],
            "focus_xy": list(focus_xy),
            "grabcut_rect": None if scaled_rect is None else list(scaled_rect),
            "zoom_boxes": [
                {"label": label, "rect_xywh": rect}
                for label, rect in zoom_boxes
            ],
            "strengths": STRENGTHS,
            "runtime_seconds": round(runtime, 3),
            "depth": depth_info,
        }
        (scene_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        rows.append(
            {
                "scene": name,
                "shape": f"{rgb.shape[1]}x{rgb.shape[0]}",
                "low_strength": STRENGTHS["low"],
                "high_strength": STRENGTHS["high"],
                "runtime_seconds": round(runtime, 3),
            }
        )

    csv_path = figures_dir / "portrait_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=("scene", "shape", "low_strength", "high_strength", "runtime_seconds"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/portrait_test_points.json")
    parser.add_argument("--output-dir", default="outputs/cp5_portrait")
    parser.add_argument("--figures-dir", default="docs/figures/cp5_portrait")
    parser.add_argument("--max-size", type=int, default=960)
    parser.add_argument("--recompute-depth", action="store_true")
    args = parser.parse_args()
    generate_cp5_portrait_results(
        args.config,
        args.output_dir,
        args.figures_dir,
        args.max_size,
        args.recompute_depth,
    )


if __name__ == "__main__":
    main()
