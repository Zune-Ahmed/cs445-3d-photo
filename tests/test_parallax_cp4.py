import numpy as np

from src.parallax import render_parallax_frame
from tests.demo_parallax_cp4 import render_cp1


def test_cp4_zero_shift():
    rgb = np.arange(60, dtype='uint8').reshape(4, 5, 3)
    depth = np.ones((4, 5), dtype='float32')
    alpha = np.zeros((4, 5), dtype='float32')

    old, old_holes = render_cp1(rgb, depth, alpha, (0, 0))
    new, new_holes = render_parallax_frame(rgb, depth, alpha, (0, 0))

    assert np.array_equal(old, rgb)
    assert np.array_equal(new, rgb)
    assert not old_holes.any()
    assert not new_holes.any()


def test_cp4_fractional_shift():
    rgb = np.array([[[255, 0, 0], [0, 0, 255], [0, 255, 0]]], dtype='uint8')
    depth = np.ones((1, 3), dtype='float32')
    alpha = np.ones((1, 3), dtype='float32')

    old, _ = render_cp1(rgb, depth, alpha, (0.5, 0))
    new, _ = render_parallax_frame(rgb, depth, alpha, (0.5, 0))

    assert np.array_equal(new[0, 1], [128, 0, 128])
    assert not np.array_equal(old[0, 1], new[0, 1])
