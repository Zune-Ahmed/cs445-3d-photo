import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.parallax import render_parallax_frame


rgb = cv2.imread('data/input/person.jpg')
depth = cv2.imread('docs/figures/depth_cp1/person_depth_refined.png', 0)

if rgb is None or depth is None:
    raise FileNotFoundError('Could not find the person image or depth map')

h, w = depth.shape
rgb = cv2.cvtColor(cv2.resize(rgb, (w, h)), cv2.COLOR_BGR2RGB)
depth = depth.astype('float32') / 255
alpha = np.zeros((h, w), dtype='float32')

warped, holes = render_parallax_frame(rgb, depth, alpha, (15.5, 0))

show = warped.copy()
show[holes] = [255, 0, 255]

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(rgb)
plt.title('Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(show)
plt.title('Warped')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(holes, cmap='gray')
plt.title('Hole Mask')
plt.axis('off')

plt.tight_layout()
plt.savefig('outputs/cp2_parallax_person.png', dpi=150)
plt.show()

print('Missing pixels:', holes.sum())
