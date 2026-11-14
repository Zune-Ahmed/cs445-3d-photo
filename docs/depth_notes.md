# Depth module notes (`src/depth.py`, Akshar)

## What it does

- `predict_depth(rgb) -> depth`: runs Depth Anything V2 Small, resizes its output back to the input size, and stretches it to 0-1 with 1 = near. By default the stretch goes between the 2nd and 98th percentiles. For unstable photos you can pass a near/far calibration pair instead (CP2).
- `refine_depth(rgb, depth) -> depth`: edge-aware cleanup with the photo as the guide. The default is a joint bilateral filter, which smooths depth only across pixels of similar color, so noise gets cleaned up without washing out object boundaries. A guided filter is there as a faster option (CP2).

The pretrained model is a dependency. Our part is the wrapper, the normalization and calibration, the near/far check, the input/output checks, the refinement, and the comparisons in `docs/depth_cp2.md`.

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
python -m src.depth --input data/input/person.jpg data/input/coffee.jpg data/input/landscape.jpg \
    --labels data/labels/near_far_points.json --zooms data/labels/zoom_boxes.json
```

Add `--raw-from docs/figures/depth_cp1` to reuse the saved CP1 model output instead of running the model (no torch needed). Add `--calibrate` to normalize with the first near/far pair of each photo.

For each photo this writes `outputs/depth/<name>/`:

| File | What it is |
|---|---|
| `depth_raw.png`, `depth_raw16.png` | raw model output, plain min/max stretch (8-bit for viewing, 16-bit for `--raw-from`) |
| `depth_normalized.png` | after normalization to 0-1, near = white |
| `depth_bilateral.png`, `depth_guided.png` | the two refinements |
| `depth.png`, `depth.npy` | the refined map for the other modules (`--method`, bilateral by default) |
| `depth_color.png` | `depth.png` with a colormap, for slides |
| `depth_comparison.png` | photo, raw, normalized and both refinements, plus zoomed crops |
| `depth_normalization.png` | min/max vs percentiles vs the near/far pair, with clipped shares and the near-far gap |
| `depth_mask.png` | a quick depth-threshold mask from each map, to see where refinement moves the subject outline |
| `depth_meta.json` | model, weights commit, device, every setting, scores, runtimes, near/far checks |

The photo is shrunk to 960 px on its longer side first (`--max-side`), since our working size is 640x480 to 720p.

`outputs/` is in the team's `.gitignore`, so these stay on your machine. The committed results live in `docs/figures/depth_cp1/` (CP1 maps and near/far checks) and `docs/figures/depth_cp2/` (CP2 comparison, normalization and mask figures).

## Using it from other modules

```python
from src.depth import predict_depth, refine_depth, load_depth

depth = refine_depth(rgb, predict_depth(rgb))           # needs torch
depth = load_depth("outputs/depth/person/depth.npy")     # cached, no torch needed

# unstable photo: calibrate with one near and one far (x, y) point
depth = refine_depth(rgb, predict_depth(rgb, near_xy=(400, 650), far_xy=(100, 120)))
```

## Checking near vs far

Depth Anything gives relative inverse depth (bigger = closer), so normalization does not flip anything. To confirm that on real photos instead of assuming it, we label a couple of obvious near/far point pairs per photo in `data/labels/near_far_points.json` (format in `near_far_points.example.json`). Coordinates are (x, y) in the original photo's pixels; the code scales them when it shrinks the photo. The command line prints how many pairs come out right, and the opt-in test checks at least 80% (the team target).

## Normalization

Default: stretch between the 2nd and 98th percentiles of the raw output, then clip to 0-1. A few extreme pixels can't squash everything else, a scene with a narrow depth range still gets the whole 0-1 range, and only about 2% of pixels clip at each end.

Optional calibration pair (`near_xy`, `far_xy`, or `--calibrate`): the far point goes to at most 0.1 and the near point to at least 0.9, so the subject and background get pulled apart. Whatever is in front of the near point or behind the far point keeps its order in the leftover 0.1 at each end (`headroom`), instead of getting clipped flat. A backwards map gets turned around, and a pair whose two points are at almost the same depth is ignored.

Other rules:

- Flat model output (no depth information) becomes a constant 0.5 map instead of dividing by zero.
- NaN or inf from the model become 0 (far).
- `normalize_with_info` returns the map plus a dict of what it did (mode, the raw-to-depth points, clipped shares). That dict goes into `depth_meta.json`.

Measured results and when to use the pair: `docs/depth_cp2.md`, section 2.

## Refinement

Joint bilateral filter by default. Radius = short side / 80 (6 px at 480p, 9 px at 720p), sigma_color = 0.1, 2 passes. It takes about 3-7 s at 960 px on CPU.

CP1 used short side / 40. On our photos that sharpened edges slightly more but also wiped out thin parts that are the same color as what is behind them (the bird's dark wing, the shadowed side of the head), so CP2 halved it. `method="guided"` is more than 10x faster but copies photo texture into the depth. `method="none"` gives back the normalized map. Full comparison: `docs/depth_cp2.md`, sections 1 and 3.

## Limitations and failure notes

- Relative depth only, not meters. It is a 2.5D effect, not a 3D reconstruction.
- Thin things that are under about 2 px at the model's 518 px resolution (hair strands, branches, railings) are missing from the model output, and refinement cannot bring them back.
- Refinement can only follow color edges. Where the subject and what's behind it are the same color, it averages their depths together: thin parts get pulled into the background and gaps fill in (flat patches). Seen on our photos: the bird's dark feathers against dark trees, and the dark tree bottoms against the dark slope in the landscape.
- Sky, glass, mirrors and shiny surfaces are where monocular models usually go wrong. The percentile stretch limits the damage, but it cannot fix a wrong prediction.
- The percentile stretch clips the nearest and farthest 2% of pixels to exactly 1 and 0.

## Tests

```
python -m pytest tests/test_depth.py -v                              # 36 tests, a few seconds, no torch needed
RUN_DEPTH_MODEL_TESTS=1 python -m pytest tests/test_depth.py -v      # also runs the real model on our labeled photos
```

## Status

- CP1: model wrapper, normalization to near = 1, near/far check, bilateral baseline, tests, and depth maps on 3 photos (`docs/figures/depth_cp1/`).
- CP2: calibration pair with headroom, the guided filter comparison, a smaller default radius, comparison / normalization / mask figures on 3 photos (`docs/figures/depth_cp2/`), and the write-up in `docs/depth_cp2.md`.
- Next (CP3): plug into the end-to-end pipeline and help tune it on the team's test photos.
