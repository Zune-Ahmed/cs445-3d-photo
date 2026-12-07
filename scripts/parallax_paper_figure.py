from pathlib import Path

import matplotlib.pyplot as plt

from scripts.eval_cp5_parallax import load_scene, make_maps
from src.parallax import render_parallax_frame
from src.inpaint import fill_holes


def main():
    rgb, depth, alpha, _, _, _ = load_scene('coffee')
    maps = make_maps(depth, alpha)
    out = Path('docs/figures/cp6_parallax_paper.png')
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    x1, y1, x2, y2 = 65, 100, 155, 210

    for i, (name, d) in enumerate(maps.items()):
        warped, holes = render_parallax_frame(rgb, d, alpha, (16, 0))
        filled = fill_holes(warped, holes, method='telea')

        axes[0, i].imshow(filled)
        axes[0, i].set_title(f'{name} ({100 * holes.mean():.2f}% holes)', fontsize=11)
        axes[0, i].plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], 'y-', linewidth=1.5)
        axes[1, i].imshow(filled[y1:y2, x1:x2])
        axes[1, i].set_title('Mug edge (close-up)', fontsize=10)

        for ax in axes[:, i]:
            ax.axis('off')

    plt.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out)


if __name__ == '__main__':
    main()
