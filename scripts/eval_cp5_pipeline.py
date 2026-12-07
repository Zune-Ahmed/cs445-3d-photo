import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.depth import load_photo, estimate_depth
from src.pipeline import run_pipeline
from scripts.validate_outputs import validate


SCENES = [
    ('segmentation_1', 'portrait', (3440, 5000)),
    ('segmentation_2', 'portrait', (2650, 3200)),
    ('coffee', 'object', (590, 770)),
    ('cup', 'object', (966, 1288)),
    ('landscape', 'landscape', (480, 1128)),
    ('person', 'challenging', (768, 608)),
]


def main():
    resume = '--resume' in sys.argv
    out = Path('outputs/cp5_pipeline')
    (out / 'depth').mkdir(parents=True, exist_ok=True)
    rows = []
    tiles = []

    for name, scene, focus in SCENES:
        photo = f'data/input/{name}.jpg'
        folder = out / name
        if resume and (folder / 'metadata.json').exists():
            result = json.loads((folder / 'metadata.json').read_text())
        else:
            rgb, _ = load_photo(photo, max_side=320)
            rgb = rgb[:rgb.shape[0] - rgb.shape[0] % 2,
                      :rgb.shape[1] - rgb.shape[1] % 2]
            depth, info = estimate_depth(rgb, photo, cache_dir='data/depth')
            depth_path = out / 'depth' / f'{name}.npy'
            np.save(depth_path, depth)

            result = run_pipeline(photo, {
                'out': str(folder),
                'depth_file': str(depth_path),
                'focus': focus,
                'frames': 73,
                'fps': 24,
                'shift': 12,
                'max_size': 320,
                'refine': False,
                'inpaint': 'telea',
            })
        check = validate(folder)
        pixels = result['image_size'][0] * result['image_size'][1] * result['frames']
        holes = 100 * result['missing_pixels'] / pixels
        rows.append([name, scene, result['image_size'][0], result['image_size'][1],
                     result['frames'], result['fps'], round(holes, 2),
                     result['runtime_s'], 'PASS' if check['ok'] else 'FAIL'])
        print(name, 'runtime:', result['runtime_s'], 's, holes:', round(holes, 2),
              '%, validation:', 'PASS' if check['ok'] else 'FAIL')
        if not check['ok']:
            print('Problems:', check['problems'])

        img = cv2.imread(str(folder / 'comparison.png'))
        h, w = img.shape[:2]
        tiles.append(cv2.resize(img, (720, round(720 * h / w))))

    with (out / 'pipeline_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'scene', 'width', 'height', 'frames', 'fps',
                         'hole_percent_before_fill', 'runtime_s', 'validation'])
        writer.writerows(rows)

    h = min(img.shape[0] for img in tiles)
    tiles = [cv2.resize(img, (720, h)) for img in tiles]
    grid = np.concatenate([np.concatenate(tiles[i:i + 2], axis=1)
                           for i in range(0, len(tiles), 2)], axis=0)
    cv2.imwrite(str(out / 'six_scenes.png'), grid)
    print('Saved results to', out)


if __name__ == '__main__':
    main()
