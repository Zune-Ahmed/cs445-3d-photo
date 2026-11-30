import numpy as np

from scripts.eval_cp5_parallax import make_maps, point_motion
from src.parallax import render_parallax_frame


def test_cp5_maps():
    depth = np.array([[0.1, 0.7], [0.5, 0.9]], dtype='float32')
    alpha = np.array([[0, 1], [0, 1]], dtype='float32')
    maps = make_maps(depth, alpha)

    assert np.all(maps['Flat'] == 1)
    assert np.allclose(maps['Two-plane'], [[0.2, 1], [0.2, 1]])
    assert np.array_equal(maps['Depth-layered'], depth)


def test_cp5_motion():
    depth = np.array([[0.2, 0.8]], dtype='float32')
    near, far = point_motion(depth, (1, 0), (0, 0), 10)
    assert np.isclose(near, 8)
    assert np.isclose(far, 2)


def test_cp5_two_plane_warp():
    rgb = np.full((6, 10, 3), 100, dtype='uint8')
    depth = np.zeros((6, 10), dtype='float32')
    depth[1:5, 2:5] = 1
    alpha = depth.copy()
    maps = make_maps(depth, alpha)
    for d in maps.values():
        warped, holes = render_parallax_frame(rgb, d, alpha, (2, 0))
        assert warped.shape == rgb.shape
        assert holes.shape == depth.shape
        assert holes.dtype == bool
