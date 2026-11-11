# Depth module notes (`src/depth.py`, Akshar)

## What it does (CP1)

- `predict_depth(rgb) -> depth`: runs Depth Anything V2 Small, resizes its output back to the input size, and stretches it to 0-1 with 1 = near.
- `refine_depth(rgb, depth) -> depth`: a joint bilateral filter that smooths depth only across pixels of similar color in the photo, so it cleans up noise without washing out object boundaries. This is the CP1 baseline.

The pretrained model is a dependency. Our part is the wrapper, the normalization, the near/far check, the input/output checks, and the refinement.

## Conventions (guide section 0.4)

| Name | Shape / type | Convention |
|---|---|---|
| `rgb` | (H, W, 3) uint8 | RGB order, 0-255 (float 0-1 also accepted) |
| `depth` | (H, W) float32 | 0-1, **1 = near, 0 = far**, same size as `rgb` |
| points | (x, y) | x = column, y = row |

`check_rgb(rgb)` and `check_depth(depth, rgb.shape)` raise a clear error when something breaks these rules, so other modules can call them too.

## Setup

```
pip install torch transformers pillow opencv-python numpy pytest
```

- Model: `depth-anything/Depth-Anything-V2-Small-hf` on Hugging Face (the transformers port of the official Small checkpoint from https://github.com/DepthAnything/Depth-Anything-V2).
- License: **Apache-2.0, for the Small model only.** Base and Large are CC-BY-NC-4.0, so we do not use them.
- Citation: Yang et al., "Depth Anything V2", NeurIPS 2024.
- Weights (about 100 MB) download to `~/.cache/huggingface` on the first run, so nothing big goes into the repo. The exact weights commit is saved in `depth_meta.json` as `weights_commit`, and `MODEL_REVISION` at the top of `src/depth.py` pins it so everyone loads the same weights.
- Device: uses a CUDA GPU if there is one, otherwise CPU (the Small model is fine on CPU). Set `CS445_DEPTH_DEVICE=cpu` to force CPU.

## Run it

```
python -m src.depth --input data/input/portrait.jpg data/input/objects.jpg data/input/landscape.jpg \
    --labels data/labels/near_far_points.json
```

For each photo this writes `outputs/depth/<name>/`:

| File | What it is |
|---|---|
| `depth_raw.png` | raw model output, plain min/max stretch |
| `depth_normalized.png` | after normalization to 0-1, near = white |
| `depth.png`, `depth.npy` | after the bilateral refinement; this is the map for the other modules |
| `depth_meta.json` | model, weights commit, device, settings, runtimes, near/far checks |

The photo is shrunk to 960 px on its longer side first (`--max-side`), since our working size is 640x480 to 720p.

`outputs/` is in the team's `.gitignore`, so these stay on your machine. The CP1 results that are committed live in `docs/figures/depth_cp1/`: the raw, normalized and refined maps for the 3 test photos, an overview image per photo, and `results.md` with the near/far checks.

## Using it from other modules

```python
from src.depth import predict_depth, refine_depth, load_depth

depth = refine_depth(rgb, predict_depth(rgb))           # needs torch
depth = load_depth("outputs/depth/portrait/depth.npy")   # cached, no torch needed
```

## Checking near vs far

Depth Anything gives relative inverse depth (bigger = closer), so normalization does not flip anything. To confirm that on real photos instead of assuming it, we label a couple of obvious near/far point pairs per photo in `data/labels/near_far_points.json` (format in `near_far_points.example.json`). Coordinates are (x, y) in the original photo's pixels; the code scales them when it shrinks the photo. The CLI prints how many pairs come out right, and the opt-in test checks at least 80% (the team target).

## Normalization

- Stretch between the 2nd and 98th percentiles of the raw output, then clip to 0-1, so a few extreme pixels cannot squash everything else.
- Flat output (no depth information) becomes a constant 0.5 map instead of dividing by zero.
- NaN or inf from the model become 0 (far).

## Refinement (CP1 baseline)

Joint bilateral filter. Radius = short side / 40 (12 px at 480p, 18 px at 720p), sigma_color = 0.1, 2 passes. It takes about 1 s at 640x480 and about 2.5 s at 960x720 on CPU.

On a synthetic 640x480 test scene (a red disk on a striped background, with model-style edges that are soft and 2 px off), it cuts the depth error near the object boundary by about 42% and keeps the object and background levels where they were.

## Limitations and failure notes

- Relative depth only, not meters. It is a 2.5D effect, not a 3D reconstruction.
- Thin things that are under about 2 px at the model's 518 px resolution (hair strands, branches, railings) are missing from the model output, and refinement cannot bring them back.
- Where the subject and background are the same color, the filter has no photo edge to follow, so the depth edge stays soft there.
- Sky, glass, mirrors and shiny surfaces are where monocular models usually go wrong. The percentile stretch limits the damage, but it cannot fix a wrong prediction.
- The percentile stretch clips the nearest and farthest 2% of pixels to exactly 1 and 0.

Seen on our CP1 photos: on the landscape, the bilateral refinement smears the bottoms of the trees a little, because the dark trees and the dark ground are almost the same color. The near/far order is still right everywhere (`docs/figures/depth_cp1/results.md`).

## Tests

```
python -m pytest tests/test_depth.py -v                              # 15 tests, about 2 s, no torch needed
RUN_DEPTH_MODEL_TESTS=1 python -m pytest tests/test_depth.py -v      # also runs the real model on our labeled photos
```

## Status

- CP1 (this push): model wrapper, normalization to near = 1, near/far check, bilateral baseline, tests, and depth maps on 3 photos (`docs/figures/depth_cp1/`).
- CP2 (next): a guided-filter refinement compared against the bilateral, a near/far calibration pair that can flip a backwards map, and `depth_comparison.png` figures on 3+ photos.
