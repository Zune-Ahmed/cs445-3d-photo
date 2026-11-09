"""Generate standalone CP1 subject masks and portrait-baseline images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .portrait import render_portrait
from .segmentation import make_subject_alpha


def resize_coordinates(point, scale_x, scale_y):
    return int(round(point[0] * scale_x)), int(round(point[1] * scale_y))


def resize_rectangle(rectangle, scale_x, scale_y):
    x, y = resize_coordinates(rectangle[:2], scale_x, scale_y)
    width = max(1, int(round(rectangle[2] * scale_x)))
    height = max(1, int(round(rectangle[3] * scale_y)))
    return x, y, width, height


def load_rgb(path, max_size):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read input image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    original_height, original_width = rgb.shape[:2]
    scale = min(1.0, max_size / max(original_height, original_width))
    if scale < 1.0:
        new_size = (
            max(1, int(round(original_width * scale))),
            max(1, int(round(original_height * scale))),
        )
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)

    scale_x = rgb.shape[1] / original_width
    scale_y = rgb.shape[0] / original_height
    return rgb, scale_x, scale_y


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write output image: {path}")


def generate_portrait_results(config_path, output_dir, max_size=1200, strength=1.0):
    """Run GrabCut-only segmentation for each image listed in a JSON config."""
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    if max_size < 1:
        raise ValueError("max_size must be a positive integer")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")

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
            grabcut_rect = item["grabcut_rect"]
        except (TypeError, KeyError) as error:
            raise ValueError(
                "Each image needs 'input', 'focus_xy', and 'grabcut_rect' fields"
            ) from error

        rgb, scale_x, scale_y = load_rgb(input_path, max_size)
        scaled_focus = resize_coordinates(focus_xy, scale_x, scale_y)
        scaled_rect = resize_rectangle(grabcut_rect, scale_x, scale_y)

        alpha = make_subject_alpha(
            rgb,
            depth=None,
            focus_xy=scaled_focus,
            use_grabcut=True,
            grabcut_rect=scaled_rect,
        )
        portrait = render_portrait(
            rgb,
            depth=None,
            focus_xy=scaled_focus,
            strength=strength,
            use_grabcut=True,
            grabcut_rect=scaled_rect,
        )

        name = Path(item["input"]).stem
        write_image(output_dir / f"{name}_alpha.png", np.round(alpha * 255).astype(np.uint8))
        write_image(
            output_dir / f"{name}_portrait_baseline.png",
            cv2.cvtColor(portrait, cv2.COLOR_RGB2BGR),
        )
        print(f"Saved mask and portrait baseline for {input_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/portrait_test_points.json",
        help="JSON file with image paths, focus points, and GrabCut rectangles",
    )
    parser.add_argument(
        "--output-dir",
        default="data/results/nikhil_cp1",
        help="directory for grayscale masks and portrait baselines",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1200,
        help="maximum image dimension used for processing and output",
    )
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    generate_portrait_results(args.config, args.output_dir, args.max_size, args.strength)


if __name__ == "__main__":
    main()
