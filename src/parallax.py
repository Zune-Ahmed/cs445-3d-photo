import numpy as np

def render_parallax_frame(rgb, depth, alpha, shift):

    h, w = depth.shape
    dx, dy = shift

    y, x = np.mgrid[:h, :w]
    x2 = x + dx * depth
    y2 = y + dy * depth

    x0 = np.floor(x2).astype(int)
    y0 = np.floor(y2).astype(int)
    z = depth + 0.01 * alpha

    zbuf = np.full((h, w), -1.0, dtype='float32')

    for oy in range(2):
        for ox in range(2):
            xx = x0 + ox
            yy = y0 + oy
            weight = (1 - abs(x2 - xx)) * (1 - abs(y2 - yy))
            good = (weight > 0) & (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)

            np.maximum.at(zbuf, (yy[good], xx[good]), z[good])

    colors = np.zeros((h, w, 3), dtype='float32')
    total = np.zeros((h, w), dtype='float32')

    for oy in range(2):
        for ox in range(2):
            xx = x0 + ox
            yy = y0 + oy
            weight = (1 - abs(x2 - xx)) * (1 - abs(y2 - yy))
            good = (weight > 0) & (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            sy, sx = np.nonzero(good)
            tx = xx[good]
            ty = yy[good]
            wt = weight[good]
            keep = z[good] >= zbuf[ty, tx] - 0.001

            np.add.at(colors, (ty[keep], tx[keep]), rgb[sy[keep], sx[keep]] * wt[keep, None])
            np.add.at(total, (ty[keep], tx[keep]), wt[keep])

    hole_mask = total == 0
    warped = np.zeros_like(rgb)
    warped[~hole_mask] = np.clip(
        np.rint(colors[~hole_mask] / total[~hole_mask, None]), 0, 255
    ).astype('uint8')

    return warped, hole_mask


def make_camera_shifts(n=17, distance=12):

    if n < 1:
        raise ValueError('n must be at least 1')

    shifts = []
    for t in np.linspace(0, 2 * np.pi, n):
        shifts.append((float(distance * np.sin(t)), 0.0))

    return shifts