import numpy as np
from src.parallax import render_parallax_frame

def make_test_image():
    h, w = 100, 160

    rgb = np.zeros((h, w, 3), dtype='uint8')
    rgb[:, :] = [100, 170, 220]

    # Rectangle represents the foreground object
    rgb[30:70, 50:90] = [240, 100, 70]

    depth = np.zeros((h, w), dtype='float32')
    depth[30:70, 50:90] = 1.0

    alpha = np.zeros((h, w), dtype='float32')
    alpha[30:70, 50:90] = 1.0

    return rgb, depth, alpha


def test_no_movement():
    rgb, depth, alpha = make_test_image()

    result, holes = render_parallax_frame(
        rgb, depth, alpha, (0, 0)
    )

    assert np.array_equal(rgb, result)
    assert holes.sum() == 0


def test_move_right():
    rgb, depth, alpha = make_test_image()

    result, holes = render_parallax_frame(
        rgb, depth, alpha, (20, 0)
    )

    assert result.shape == rgb.shape
    assert result.dtype == rgb.dtype
    assert holes.dtype == bool

    assert holes[50, 55]

    assert np.array_equal(result[50, 100], [240, 100, 70])

    assert np.array_equal(result[10, 10], rgb[10, 10])


def test_move_up():
    rgb, depth, alpha = make_test_image()

    result, holes = render_parallax_frame(
        rgb, depth, alpha, (0, -15)
    )

    assert holes[65, 60]
    assert np.array_equal(result[25, 60], [240, 100, 70])
    assert holes.sum() > 0