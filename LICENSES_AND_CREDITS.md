
# Licenses and Credits

## Course Materials

This project is being developed for CS445: Computational Photography at the University of Illinois Urbana-Champaign.

Course lectures, assignments, and project guidelines are used as references.

## Python Libraries

The project uses the following libraries:

- NumPy
- SciPy
- OpenCV
- Matplotlib
- Pillow
- pytest
- imageio
- imageio-ffmpeg
- PyTorch (runs the depth model)
- Hugging Face Transformers (loads the depth model)

Additional dependencies will be documented as they are introduced.

## Pretrained Models

### Depth Anything V2 Small (used in `src/depth.py`)

- Model name and version: Depth Anything V2, Small (ViT-S), Hugging Face checkpoint `depth-anything/Depth-Anything-V2-Small-hf`, with the weights pinned to commit `5426e4f0f36572d16453bbda7a8389317b1bef99` (`MODEL_REVISION` in `src/depth.py`). Every depth report records it (`weights_commit`), and the saved depth in `data/depth` was made with it.
- Original repository: https://github.com/DepthAnything/Depth-Anything-V2
- License: Apache-2.0. This covers the Small model only; the Base and Large models are CC-BY-NC-4.0, so we do not use them.
- Citation: Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao. "Depth Anything V2." NeurIPS 2024. arXiv:2406.09414.
- Modifications: none to the model. We use the pretrained weights for inference only (no training or fine-tuning). Our own code resizes the output back to the input size, normalizes it to 0-1 (1 = near), and refines it with an edge-aware filter.

## Images and Videos

Images used for testing and evaluation will be documented with their original sources and licenses.
| File | Source | License / permission |
|---|---|---|
| `data/input/segmentation_1.jpg` | Unsplash (https://unsplash.com) | Unsplash License (free to use; attribution not required) |
| `data/input/segmentation_2.jpg` | Unsplash (https://unsplash.com) | Unsplash License (free to use; attribution not required) |


### Depth test photos (`data/input/`, CP1)

| File | Source | License / permission |
|---|---|---|
| `data/input/person.jpg` | Unsplash (https://unsplash.com) | Unsplash License (free to use, attribution not required) |
| `data/input/coffee.jpg` | Unsplash (https://unsplash.com) | Unsplash License (free to use, attribution not required) |
| `data/input/landscape.jpg` | Unsplash (https://unsplash.com) | Unsplash License (free to use, attribution not required) |

## Team Contributions

Individual responsibilities are documented in `docs/contributions.md`.
