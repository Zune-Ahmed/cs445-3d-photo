"""Generate shared-depth baseline and depth-aware portrait comparisons."""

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


def get_depth(rgb, photo_path, recompute):
    if recompute:
        depth, info = depth_module.estimate_depth(rgb)
    else:
        depth, info = depth_module.estimate_depth(
            rgb,
            photo_path=str(photo_path),
            cache_dir="data/depth",
        )
    return depth, info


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
    """Create a labeled, fixed-layout strip of the portrait outputs."""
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


def erode_alpha(alpha, pixels):
    """Shrink a binary alpha mask by the requested number of pixels."""
    if not isinstance(pixels, int) or pixels < 0:
        raise ValueError("erosion_pixels must be a non-negative integer")
    if pixels == 0:
        return alpha.copy()
    validate_mask = (alpha >= 0.5).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (pixels * 2 + 1, pixels * 2 + 1),
    )
    return (cv2.erode(validate_mask, kernel, iterations=1) > 0).astype(np.float32)


def make_eroded_comparison(original, eroded_5, eroded_10):
    """Create a six-column mask/result comparison for erosion experiments."""
    images = [
        np.repeat(original[0][:, :, np.newaxis], 3, axis=2),
        np.repeat(eroded_5[0][:, :, np.newaxis], 3, axis=2),
        np.repeat(eroded_10[0][:, :, np.newaxis], 3, axis=2),
        original[1],
        eroded_5[1],
        eroded_10[1],
    ]
    labels = (
        "Mask: 0 px",
        "Mask: 5 px",
        "Mask: 10 px",
        "Medium: 0 px",
        "Medium: 5 px",
        "Medium: 10 px",
    )

    cell_width = 280
    cell_height = 360
    label_height = 34
    comparison = np.full(
        (cell_height + label_height, cell_width * len(labels), 3),
        245,
        dtype=np.uint8,
    )
    for index, (label, image) in enumerate(zip(labels, images)):
        left = index * cell_width
        cv2.putText(
            comparison,
            label,
            (left + 8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        comparison[label_height:, left : left + cell_width] = fit_image(
            image,
            cell_width,
            cell_height,
        )
    return comparison


def generate_cp2_results(
    config_path,
    output_dir,
    max_size=960,
    recompute_depth=False,
    erosion_pixels=0,
):
    """Run portrait rendering for every photo in a focus-point JSON file."""
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    if max_size < 1:
        raise ValueError("max_size must be a positive integer")

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    images = config.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("config must contain a non-empty 'images' list")

    output_dir.mkdir(parents=True, exist_ok=True)

    for item in images:
        try:
            input_path = config_path.parent / item["input"]
            focus_xy = item["focus_xy"]
        except (TypeError, KeyError) as error:
            raise ValueError(
                "Each image needs 'input' and 'focus_xy' fields"
            ) from error

        rgb, scale_x, scale_y = load_rgb(input_path, max_size)
        # Focus points and rectangles are defined at the source image size.
        scaled_focus = resize_coordinates(focus_xy, scale_x, scale_y)
        grabcut_rect = item.get("grabcut_rect")
        scaled_rect = (
            resize_rectangle(grabcut_rect, scale_x, scale_y)
            if grabcut_rect is not None
            else None
        )
        name = Path(item["input"]).stem

        depth, depth_info = get_depth(rgb, input_path, recompute_depth)
        # Depth seeds the candidate foreground inside the user-selected rectangle.
        alpha = make_subject_alpha(
            rgb,
            depth=depth,
            focus_xy=scaled_focus,
            use_grabcut=True,
            grabcut_rect=scaled_rect,
            before_grabcut_path=output_dir / f"{name}_alpha_before_grabcut.png"
        )
        alpha = erode_alpha(alpha, erosion_pixels)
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
        np.save(output_dir / f"{name}_depth.npy", depth.astype(np.float32))
        (output_dir / f"{name}_depth_info.json").write_text(
            json.dumps(depth_info, indent=2),
            encoding="utf-8",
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
        print(f"Saved portrait comparisons for {input_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/portrait_test_points.json",
        help="JSON file with image paths, focus points, and GrabCut rectangles"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/portrait",
        help="directory for portrait outputs (depth maps and labeled comparisons)"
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
        help="run the depth model instead of using the shared data/depth cache"
    )
    parser.add_argument(
        "--erosion-pixels",
        type=int,
        default=0,
        help="shrink the subject alpha mask by this many pixels (default: 0)"
    )
    args = parser.parse_args()
    generate_cp2_results(
        args.config,
        args.output_dir,
        args.max_size,
        args.recompute_depth,
        args.erosion_pixels
    )


if __name__ == "__main__":
    main()
