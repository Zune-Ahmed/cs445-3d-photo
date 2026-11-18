import cv2
import numpy as np

from src.pipeline import read_depth, run_pipeline

def test_read_depth(tmp_path):
    depth = np.zeros((20, 32), dtype='float32')
    depth[5:15, 10:20] = 1.0

    path = tmp_path / 'depth.npy'
    np.save(path, depth)

    result = read_depth(path, depth.shape)
    assert np.array_equal(depth, result)

def test_read_depth_png(tmp_path):
    depth = np.zeros((20, 32), dtype='uint8')
    depth[5:15, 10:20] = 255
    path = tmp_path / 'depth.png'
    cv2.imwrite(str(path), depth)

    result = read_depth(path, depth.shape)
    assert result.dtype == np.float32
    assert result[10, 15] == 1.0
    assert result[0, 0] == 0.0

def make_test_photo(tmp_path):
    rgb = np.full((40, 64, 3), [80, 150, 200], dtype='uint8')
    rgb[10:30, 20:40] = [230, 100, 60]

    depth = np.zeros((40, 64), dtype='float32')
    depth[10:30, 20:40] = 1.0

    img_path = tmp_path / 'photo.png'
    depth_path = tmp_path / 'depth.npy'
    cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(depth_path, depth)
    return img_path, depth_path

def test_pipeline_saved_depth(tmp_path):
    img_path, depth_path = make_test_photo(tmp_path)
    out = tmp_path / 'out'

    result = run_pipeline(img_path, {
        'out': str(out),
        'depth_file': str(depth_path),
        'focus': (25, 15),
        'frames': 5,
        'fps': 5,
        'shift': 6,
        'refine': False,
    })

    assert result['frames'] == 5
    assert result['missing_pixels'] > 0
    for name in ['original.png', 'depth.png', 'alpha.png', 'portrait.png',
                 'comparison.png', 'metadata.json']:
        assert (out / name).exists()

    assert len(list((out / 'frames').glob('*.png'))) == 5
    assert len(list((out / 'holes').glob('*.png'))) == 5
    assert (out / 'parallax.mp4').stat().st_size > 0

def test_pipeline_background_plate(tmp_path):
    img_path, depth_path = make_test_photo(tmp_path)
    out = tmp_path / 'out_plate'

    result = run_pipeline(img_path, {
        'out': str(out),
        'depth_file': str(depth_path),
        'focus': (25, 15),
        'frames': 5,
        'fps': 5,
        'shift': 6,
        'refine': False,
        'inpaint': 'plate',
    })

    assert result['frames'] == 5
    assert (out / 'parallax.mp4').exists()
    assert (out / 'comparison.png').exists()