import csv
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.parallax import render_parallax_frame
from src.inpaint import fill_holes


def render_cp1(rgb, depth, alpha, shift):
    h, w = depth.shape
    dx, dy = shift

    warped = np.zeros_like(rgb)
    holes = np.ones((h, w), dtype=bool)
    zbuf = np.full((h, w), -1.0, dtype='float32')

    for y in range(h):
        for x in range(w):
            x2 = int(round(x + dx * depth[y, x]))
            y2 = int(round(y + dy * depth[y, x]))

            if x2 < 0 or x2 >= w or y2 < 0 or y2 >= h:
                continue

            z = depth[y, x] + 0.01 * alpha[y, x]

            if z >= zbuf[y2, x2]:
                warped[y2, x2] = rgb[y, x]
                zbuf[y2, x2] = z
                holes[y2, x2] = False

    return warped, holes


def load_image(name, max_size=320):
    rgb = cv2.imread(f'data/input/{name}.jpg')
    depth = cv2.imread(f'docs/figures/depth_cp1/{name}_depth_refined.png', 0)

    if rgb is None or depth is None:
        raise FileNotFoundError(f'Missing image or depth map for {name}')

    h, w = rgb.shape[:2]
    scale = max_size / max(h, w)
    w = max(1, round(w * scale))
    h = max(1, round(h * scale))

    rgb = cv2.cvtColor(cv2.resize(rgb, (w, h)), cv2.COLOR_BGR2RGB)
    depth = cv2.resize(depth.astype('float32') / 255, (w, h))
    alpha = np.zeros((h, w), dtype='float32')

    return rgb, depth, alpha


def show_holes(rgb, holes):
    result = rgb.copy()
    result[holes] = [255, 0, 255]
    return result


def main():
    out = Path('outputs/cp4')
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in ['person', 'coffee', 'landscape']:
        rgb, depth, alpha = load_image(name)
        h, w = depth.shape

        for shift in [5.5, 10.5, 20.5]:
            start = time.perf_counter()
            old, old_holes = render_cp1(rgb, depth, alpha, (shift, 0))
            old_ms = (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            new, new_holes = render_parallax_frame(rgb, depth, alpha, (shift, 0))
            new_ms = (time.perf_counter() - start) * 1000

            rows.append([name, w, h, shift, int(old_holes.sum()),
                         int(new_holes.sum()), round(old_ms, 2), round(new_ms, 2)])
            print(f'{name}: shift={shift}, CP1 holes={old_holes.sum()}, '
                  f'CP2 holes={new_holes.sum()}, CP1={old_ms:.1f} ms, CP2={new_ms:.1f} ms')

            if shift != 10.5:
                continue

            filled = fill_holes(new, new_holes, method='telea')
            imgs = [rgb, show_holes(old, old_holes),
                    show_holes(new, new_holes), filled, new_holes]
            names = ['Original', 'CP1', 'CP2', 'CP2 + Inpainting', 'CP2 Holes']

            fig, axes = plt.subplots(1, 5, figsize=(16, 5))
            for ax, img, title in zip(axes, imgs, names):
                if img.ndim == 2:
                    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
                else:
                    ax.imshow(img)
                ax.set_title(title)
                ax.axis('off')

            plt.tight_layout()
            plt.savefig(out / f'{name}_comparison.png', dpi=150)
            plt.close()

    with open(out / 'results.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'width', 'height', 'shift', 'cp1_holes',
                         'cp2_holes', 'cp1_ms', 'cp2_ms'])
        writer.writerows(rows)

    print('Saved comparisons and results to', out)


if __name__ == '__main__':
    main()
