"""Generate CP2 baseline and depth-aware portrait comparisons."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import depth as depth_module
from .portrait import render_depth_aware_portrait, render_portrait
from .run_portrait import (
    load_rgb,
    resize_coordinates,
    resize_rectangle,
    write_image
)
from .segmentation import make_subject_alpha


STRENGTHS = {
    "low": 0.35,
    "medium": 0.65,
    "high": 1.0
}


def get_depth(rgb, cache_path, recompute):
    if cache_path.is_file() and not recompute:
        cached_depth = depth_module.load_depth(cache_path)
        # A cache from a differently sized processed image cannot be reused.
        if cached_depth.shape == rgb.shape[:2]:
            return cached_depth

    predicted_depth = depth_module.predict_depth(rgb)
    refined_depth = depth_module.refine_depth(
        rgb,
        predicted_depth,
        method="bilateral",
        radius=4,
        iterations=1
    )
    depth_module.check_depth(refined_depth, rgb.shape)
    depth_module.save_depth(refined_depth, cache_path)
    return refined_depth


def fit_image(image, width, height):
    image_height, image_width = image.shape[:2]
    scale = min(width / image_width, height / image_height)
    resized = cv2.resize(
        image,
        (max(1, round(image_width * scale)), max(1, round(image_height * scale))),
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    # Center on a fixed-size canvas so every comparison column aligns.
    canvas = np.full((height, width, 3), 36, dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def make_comparison(images):
    """Create a labeled, fixed-layout strip of the CP2 outputs."""
    cell_width = 280
    cell_height = 360
    label_height = 34
    labels = (
        "Original",
        "Depth",
        "Gaussian baseline",
        "Depth-aware low",
        "Depth-aware medium",
        "Depth-aware high"
    )
    comparison_shape = (cell_height + label_height, cell_width * len(labels), 3)
    comparison = np.full(comparison_shape, 245, dtype=np.uint8)

    for index, (label, image) in enumerate(zip(labels, images)):
        left = index * cell_width
        comparison[:label_height, left : left + cell_width] = 245
        cv2.putText(
            comparison,
            label,
            (left + 8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA
        )
        comparison[label_height:, left : left + cell_width] = fit_image(
            image, cell_width, cell_height
        )
    return comparison


def generate_cp2_results(
    config_path,
    output_dir,
    max_size=960,
    recompute_depth=False,
):
    """Run depth-aware rendering for every photo in a focus-point JSON file."""
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    if max_size < 1:
        raise ValueError("max_size must be a positive integer")

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    images = config.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("config must contain a non-empty 'images' list")

    cache_dir = output_dir / "depth_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in images:
        try:
            input_path = config_path.parent / item["input"]
            focus_xy = item["focus_xy"]
            grabcut_rect = item["grabcut_rect"]
        except (TypeError, KeyError) as error:
            raise ValueError(
                "Each image needs 'input', 'focus_xy', and 'grabcut_rect' fields"
            ) from error

        rgb, scale_x, scale_y = load_rgb(input_path, max_size)
        # Focus points and rectangles are defined at the source image size.
        scaled_focus = resize_coordinates(focus_xy, scale_x, scale_y)
        scaled_rect = resize_rectangle(grabcut_rect, scale_x, scale_y)
        name = Path(item["input"]).stem

        depth = get_depth(rgb, cache_dir / f"{name}_depth.npy", recompute_depth)
        # Depth seeds the candidate foreground inside the user-selected rectangle.
        alpha = make_subject_alpha(
            rgb,
            depth=depth,
            focus_xy=scaled_focus,
            use_grabcut=True,
            grabcut_rect=scaled_rect,
            before_grabcut_path=output_dir / f"{name}_alpha_before_grabcut.png"
        )
        baseline = render_portrait(
            rgb,
            depth=None,
            focus_xy=scaled_focus,
            strength=STRENGTHS["medium"],
            alpha=alpha
        )

        depth_aware = {}
        for label, strength in STRENGTHS.items():
            depth_aware[label] = render_depth_aware_portrait(
                rgb,
                depth,
                scaled_focus,
                strength,
                alpha
            )

        write_image(
            output_dir / f"{name}_depth.png",
            depth_module.depth_to_gray(depth),
        )
        write_image(
            output_dir / f"{name}_alpha.png",
            np.round(alpha * 255).astype(np.uint8),
        )
        write_image(
            output_dir / f"{name}_baseline.png",
            cv2.cvtColor(baseline, cv2.COLOR_RGB2BGR),
        )
        for label, result in depth_aware.items():
            write_image(
                output_dir / f"{name}_depth_aware_{label}.png",
                cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
            )

        comparison = make_comparison(
            [
                rgb,
                np.repeat(depth_module.depth_to_gray(depth)[:, :, np.newaxis], 3, axis=2),
                baseline,
                depth_aware["low"],
                depth_aware["medium"],
                depth_aware["high"]
            ]
        )
        write_image(
            output_dir / f"{name}_comparison.png",
            cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
        )
        print(f"Saved CP2 portrait comparisons for {input_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/portrait_test_points.json",
        help="JSON file with image paths, focus points, and GrabCut rectangles"
    )
    parser.add_argument(
        "--output-dir",
        default="data/results/cp2-depth-aware-portrait-rendering",
        help="directory for depth maps and portrait comparisons"
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=960,
        help="maximum image dimension used for processing and output"
    )
    parser.add_argument(
        "--recompute-depth",
        action="store_true",
        help="run the depth model again instead of loading cached maps"
    )
    args = parser.parse_args()
    generate_cp2_results(
        args.config,
        args.output_dir,
        args.max_size,
        args.recompute_depth
    )


if __name__ == "__main__":
    main()
