import json
import time
from pathlib import Path

import cv2
import numpy as np

from .depth import load_photo, predict_depth, refine_depth
from .segmentation import make_subject_alpha
from .portrait import render_depth_aware_portrait
from .parallax import render_parallax_frame, make_camera_shifts
from .inpaint import fill_holes, make_background_plate, render_background_view
from .video import export_animation


def save_rgb(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

def read_depth(path, shape):
    path = Path(path)

    if path.suffix.lower() == '.npy':
        depth = np.load(path).astype('float32')
    else:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 2 or not np.issubdtype(img.dtype, np.integer):
            raise ValueError('Depth file must be a grayscale PNG or .npy')
        depth = img.astype('float32') / np.iinfo(img.dtype).max

    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError('Depth must be a finite 2D array')

    if depth.shape != shape:
        depth = cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)

    return np.clip(depth, 0, 1).astype('float32')

def make_comparison(rgb, depth, alpha, portrait, frame):
    imgs = [rgb, depth, alpha, portrait, frame]
    names = ['Original', 'Depth', 'Mask', 'Portrait', 'Parallax']
    tiles = []

    for name, img in zip(names, imgs):
        if img.ndim == 2:
            img = cv2.cvtColor((img * 255).astype('uint8'), cv2.COLOR_GRAY2RGB)

        h, w = img.shape[:2]
        img = cv2.resize(img, (240, int(240 * h / w)))
        header = np.zeros((28, 240, 3), dtype='uint8')
        cv2.putText(header, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.concatenate((header, img), axis=0))

    return np.concatenate(tiles, axis=1)

def run_pipeline(image_path, settings):
    start = time.time()
    out = Path(settings.get('out', 'outputs/cp3'))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'frames').mkdir(exist_ok=True)
    (out / 'holes').mkdir(exist_ok=True)

    rgb, scale = load_photo(str(image_path), max_side=settings.get('max_size', 640))
    h, w = rgb.shape[:2]
    rgb = rgb[:h - h % 2, :w - w % 2]
    h, w = rgb.shape[:2]

    if settings.get('depth_file'):
        depth = read_depth(settings['depth_file'], (h, w))
    else:
        depth = predict_depth(rgb)

    if settings.get('refine', True):
        depth = refine_depth(rgb, depth)

    focus = settings.get('focus')
    if focus is None:
        focus = (w // 2, h // 2)
    else:
        focus = (int(round(focus[0] * scale)), int(round(focus[1] * scale)))

    alpha = make_subject_alpha(rgb, depth, focus)
    portrait = render_depth_aware_portrait(rgb, depth, focus, settings.get('strength', 0.6), alpha)
    
    save_rgb(out / 'original.png', rgb)
    cv2.imwrite(str(out / 'depth.png'), (depth * 255).astype('uint8'))
    cv2.imwrite(str(out / 'alpha.png'), (alpha * 255).astype('uint8'))
    save_rgb(out / 'portrait.png', portrait)

    shifts = make_camera_shifts(settings.get('frames', 17), settings.get('shift', 12))
    method = settings.get('inpaint', 'telea')
    fps = settings.get('fps', 12)
    frames = []
    holes_total = 0

    if method == 'plate':
        bg, bg_depth, _ = make_background_plate(rgb, depth, alpha > 0.5)

    for i, shift in enumerate(shifts):
        warped, holes = render_parallax_frame(rgb, depth, alpha, shift)

        if method == 'plate':
            background = render_background_view(bg, bg_depth, shift)
            filled = fill_holes(warped, holes, background_rgb=background)
        else:
            filled = fill_holes(warped, holes, method=method)

        frames.append(filled)
        save_rgb(out / 'frames' / f'frame_{i:03d}.png', filled)
        cv2.imwrite(str(out / 'holes' / f'holes_{i:03d}.png'), holes.astype('uint8') * 255)
        holes_total += int(holes.sum())

    video_path = export_animation(frames, out / 'parallax.mp4', fps=fps)
    save_rgb(out / 'comparison.png', make_comparison(rgb, depth, alpha, portrait,
                                                   frames[len(frames) // 4]))

    result = {
        'input': str(image_path),
        'depth_source': str(settings['depth_file']) if settings.get('depth_file') else 'Depth Anything V2 Small',
        'focus_xy': list(focus),
        'image_size': [w, h],
        'frames': len(frames),
        'fps': fps,
        'shift': settings.get('shift', 12),
        'inpaint': method,
        'video': str(video_path),
        'missing_pixels': holes_total,
        'runtime_s': round(time.time() - start, 2),
    }
    (out / 'metadata.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result