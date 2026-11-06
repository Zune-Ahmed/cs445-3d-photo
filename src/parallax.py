import numpy as np

def render_parallax_frame(rgb, depth, alpha, shift):

    h, w = depth.shape
    dx, dy = shift

    warped = np.zeros_like(rgb)
    hole_mask = np.ones((h, w), dtype=bool)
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
                hole_mask[y2, x2] = False

    return warped, hole_mask