import numpy as np
from src.parallax import render_parallax_frame, make_camera_shifts


def test_near_pixel_wins():
    rgb = np.array([[[255, 0, 0], [0, 0, 255], [0, 255, 0]]], dtype='uint8')
    depth = np.array([[1.0, 0.0, 0.0]], dtype='float32')
    alpha = np.array([[1.0, 0.0, 0.0]], dtype='float32')

    result, holes = render_parallax_frame(rgb, depth, alpha, (1, 0))

    assert np.array_equal(result[0, 1], [255, 0, 0])
    assert holes[0, 0]


def test_half_pixel_shift():
    rgb = np.array([[[255, 0, 0], [0, 0, 255], [0, 255, 0]]], dtype='uint8')
    depth = np.ones((1, 3), dtype='float32')
    alpha = np.ones((1, 3), dtype='float32')

    result, holes = render_parallax_frame(rgb, depth, alpha, (0.5, 0))

    assert np.array_equal(result[0, 1], [128, 0, 128])
    assert not holes[0, 1]
    assert result.dtype == rgb.dtype


def test_camera_shifts():
    shifts = make_camera_shifts(9, 10)

    assert len(shifts) == 9
    assert abs(shifts[0][0]) < 1e-5
    assert abs(shifts[-1][0]) < 1e-5
    assert max(x for x, y in shifts) == 10
    assert min(x for x, y in shifts) == -10
