import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.segmentation import make_subject_alpha
from src.parallax import render_parallax_frame, make_camera_shifts
from src.inpaint import fill_holes
from src.video import export_animation


FOCUS = {
    'person': (768, 608),
    'coffee': (590, 770),
    'landscape': (480, 1128),
}

PAIR = {'person': 1, 'coffee': 0, 'landscape': 0}


def make_maps(depth, alpha):
    flat = np.ones_like(depth)
    two = np.where(alpha > 0.5, 1.0, 0.2).astype('float32')
    return {'Flat': flat, 'Two-plane': two, 'Depth-layered': depth}


def point_motion(depth, near, far, shift):
    nx, ny = near
    fx, fy = far
    return float(shift * depth[ny, nx]), float(shift * depth[fy, fx])


def load_scene(name, max_size=320):
    rgb = cv2.imread(f'data/input/{name}.jpg')
    depth = cv2.imread(f'docs/figures/depth_cp1/{name}_depth_refined.png', 0)
    if rgb is None or depth is None:
        raise FileNotFoundError(name)

    h0, w0 = rgb.shape[:2]
    scale = max_size / max(h0, w0)
    w = round(w0 * scale)
    h = round(h0 * scale)
    rgb = cv2.cvtColor(cv2.resize(rgb, (w, h)), cv2.COLOR_BGR2RGB)
    depth = cv2.resize(depth, (w, h)).astype('float32') / 255

    def point(p):
        return (min(w - 1, round(p[0] * w / w0)),
                min(h - 1, round(p[1] * h / h0)))

    alpha = make_subject_alpha(rgb, depth, point(FOCUS[name]))
    pairs = json.loads(Path('data/labels/near_far_points.json').read_text())
    pair = pairs[f'{name}.jpg'][PAIR[name]]
    return rgb, depth, alpha, point(pair['near']), point(pair['far']), pair['note']


def run_scene(name, out, shift=16):
    rgb, depth, alpha, near, far, note = load_scene(name)
    maps = make_maps(depth, alpha)
    rows = []
    imgs = [rgb]
    labels = ['Original']

    for method, d in maps.items():
        start = time.perf_counter()
        warped, holes = render_parallax_frame(rgb, d, alpha, (shift, 0))
        ms = (time.perf_counter() - start) * 1000
        filled = fill_holes(warped, holes, method='telea')
        near_px, far_px = point_motion(d, near, far, shift)
        ratio = near_px / far_px if far_px >= 0.1 else None
        rows.append([name, method, rgb.shape[1], rgb.shape[0], shift,
                     round(near_px, 2), round(far_px, 2), round(near_px - far_px, 2),
                     round(ratio, 2) if ratio is not None else 'N/A',
                     int(holes.sum()), round(float(100 * holes.mean()), 2), round(ms, 2)])
        imgs.append(filled)
        labels.append(f'{method} ({holes.mean() * 100:.2f}% holes)')
        print(f'{name}: {method}, near={near_px:.2f}, far={far_px:.2f}, '
              f'holes={holes.sum()}, warp={ms:.1f} ms')

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, img, label in zip(axes, imgs, labels):
        ax.imshow(img)
        ax.set_title(label)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out / f'{name}_comparison.png', dpi=150)
    plt.close()
    return rows, note


def make_video(out, shift=16):
    rgb, depth, alpha, near, far, note = load_scene('coffee')
    maps = make_maps(depth, alpha)
    shifts = make_camera_shifts(73, shift)[:-1]
    frames = []
    selected = [0, 9, 18, 45, 54]
    stills = []

    for i, (dx, dy) in enumerate(shifts):
        tiles = []
        for name, d in maps.items():
            warped, holes = render_parallax_frame(rgb, d, alpha, (dx, dy))
            filled = fill_holes(warped, holes, method='telea')
            header = np.zeros((28, rgb.shape[1], 3), dtype='uint8')
            cv2.putText(header, name, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.concatenate((header, filled), axis=0))
            if i in selected and name == 'Depth-layered':
                stills.append((f'dx={dx:.1f}', filled.copy()))

        frames.append(np.concatenate(tiles, axis=1))

    video = export_animation(frames, out / 'coffee_motion.mp4', fps=24)
    fig, axes = plt.subplots(1, 5, figsize=(15, 4))
    for ax, (label, img) in zip(axes, stills):
        ax.imshow(img)
        ax.set_title(label)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out / 'coffee_frames.png', dpi=150)
    plt.close()
    print('Saved video:', video)
    return video


def main():
    out = Path('outputs/cp5')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ['person', 'coffee', 'landscape']:
        result, note = run_scene(name, out)
        rows.extend(result)
    with (out / 'motion_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'method', 'width', 'height', 'shift', 'near_px',
                         'far_px', 'difference_px', 'near_far_ratio',
                         'holes', 'hole_percent', 'warp_ms'])
        writer.writerows(rows)
    make_video(out)
    print('Saved results to', out)


if __name__ == '__main__':
    main()
