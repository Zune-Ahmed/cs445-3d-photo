import numpy as np
import matplotlib.pyplot as plt

from src.parallax import render_parallax_frame

h, w = 200, 320

rgb = np.zeros((h, w, 3), dtype='uint8')
rgb[:, :] = [110, 175, 220]

rgb[50:150, 100:180] = [240, 110, 70]

depth = np.zeros((h, w), dtype='float32')
depth[50:150, 100:180] = 1.0

alpha = np.zeros((h, w), dtype='float32')
alpha[50:150, 100:180] = 1.0

warped, holes = render_parallax_frame(rgb, depth, alpha, (30, 0))

display_img = warped.copy()
display_img[holes] = [255, 0, 255]

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(rgb)
plt.title('Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(display_img)
plt.title('Warped Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(holes, cmap='gray')
plt.title('Hole Mask')
plt.axis('off')

plt.tight_layout()
plt.savefig('outputs/cp1_parallax_demo.png', dpi=150)
plt.show()

print('Missing pixels:', holes.sum())