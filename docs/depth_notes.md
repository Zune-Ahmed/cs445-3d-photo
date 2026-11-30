# Depth module notes (`src/depth.py`, Akshar)

## What it does

The interface below is frozen since the CP4 feature lock (Nov 20): the arguments, defaults, model checkpoint and settings are written down in `FROZEN_SETTINGS` and checked by the tests. See `docs/depth_cp4.md`.

- `estimate_depth(rgb, photo_path, cache_dir="data/depth") -> (depth, info)`: the one call for the pipeline (CP3).
  - Uses the team's saved depth in `data/depth` when it has the photo, and otherwise runs the model.
  - Then runs normalization and the checks, refines the depth, and returns a JSON report for `metadata.json`.
- `predict_depth(rgb) -> depth`: runs Depth Anything V2 Small, resizes its output back to the input size, and stretches it to 0-1 with 1 = near.
  - By default the stretch goes between the 2nd and 98th percentiles. For unstable photos you can pass a near/far calibration pair instead (CP2).
  - It also runs the backwards and flat checks (CP3).
- `refine_depth(rgb, depth) -> depth`: edge-aware cleanup, with the photo as the guide.
  - The default is a joint bilateral filter. It smooths depth only across pixels of similar color, so noise gets cleaned up without washing out object boundaries.
  - A guided filter is there as a faster option (CP2).

The pretrained model is a dependency. Our part is everything around it:

- the wrapper and the shared depth cache
- normalization and calibration
- the near/far, backwards, flat and mirror checks
- the input/output checks and the CPU fallback
- the refinement
- the comparisons in `docs/depth_cp2.md` and `docs/depth_cp3.md`

## Conventions (guide section 0.4)

| Name | Shape / type | Convention |
|---|---|---|
| `rgb` | (H, W, 3) uint8 | RGB order, 0-255 (float 0-1 also accepted) |
| `depth` | (H, W) float32 | 0-1, **1 = near, 0 = far**, same size as `rgb` |
| points | (x, y) | x = column, y = row |

`check_rgb(rgb)` and `check_depth(depth, rgb.shape)` raise a clear error when something breaks these rules, so other modules can call them too.

## Setup

```
pip install -r requirements.txt
```

- **Model:** `depth-anything/Depth-Anything-V2-Small-hf` on Hugging Face (the transformers port of the official Small checkpoint from https://github.com/DepthAnything/Depth-Anything-V2).
- **License:** **Apache-2.0, for the Small model only.** Base and Large are CC-BY-NC-4.0, so we do not use them.
- **Citation:** Yang et al., "Depth Anything V2", NeurIPS 2024.
- **Weights:**
  - About 100 MB. They download to `~/.cache/huggingface` on the first run, so nothing big goes into the repo.
  - `MODEL_REVISION` at the top of `src/depth.py` pins the exact commit (`5426e4f0...`), so everyone loads the same weights. It is recorded as `weights_commit` in every report.
- **Device:**
  - Uses a CUDA GPU if there is one, otherwise the CPU (the Small model is fine on a CPU).
  - Set `CS445_DEPTH_DEVICE` to `cpu`, `cuda` or `mps` to force one.
  - If the GPU can't be used, or runs out of memory, the model moves to the CPU by itself.
- **No torch?** Anything in `data/depth` still works without it.

## Run it

```
python -m src.depth --input data/input/*.jpg --cache-dir data/depth \
    --labels data/labels/near_far_points.json --zooms data/labels/zoom_boxes.json
```

- `--cache-dir data/depth` uses the team's saved depth. Add `--save-cache` to write it after running the model.
- `--raw-from docs/figures/depth_cp1` reuses the saved CP1 model output instead (no torch needed).
- `--calibrate` normalizes with the first near/far pair of each photo.
- `--flip auto|always|never`, `--no-flat-check` and `--no-tta` change the CP3 checks (`docs/depth_cp3.md`).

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
| `depth_check.png` | photo, depth and the photo-vs-mirror disagreement, with the CP3 checks and any warnings |
| `depth_meta.json` | model, weights commit, device, every setting, the checks, scores, runtimes, near/far checks |

The photo is shrunk to 960 px on its longer side first (`--max-side`), since our working size is 640x480 to 720p. One photo that fails (unreadable, or a label outside the photo) is skipped and the rest keep going.

`outputs/` is in the team's `.gitignore`, so these stay on your machine. The committed results are in:

- `docs/figures/depth_cp1/`: CP1 maps and near/far checks
- `docs/figures/depth_cp2/`: comparison, normalization and mask figures
- `docs/figures/depth_cp3/`: the evaluation photos, the check figures, the stress tests and the integration check
- `docs/figures/depth_cp4/`: raw vs refined with near/far checks on a portrait and a layered photo, the limitation figure, and the frozen settings. Made with `python scripts/depth_compare.py --photos data/input/segmentation_1.jpg data/input/coffee.jpg` (no torch needed)
- `docs/figures/depth_cp5/`: the depth ablation on four scenes: the labeled before/after figure (`depth_ablation.png`), a bigger look at each scene, and every number (`ablation.md`). Made with `python scripts/depth_ablation.py` (no torch needed). The close-ups and probe points are in `data/labels/depth_ablation.json`
- `docs/figures/depth_paper/`: the depth figure for the paper (`depth_refinement.png`, and `depth_refinement_small.png` for when the paper is short on space) and its numbers. Made with `python scripts/depth_paper_figure.py` (no torch needed)

## Using it from other modules

```python
from src.depth import estimate_depth, predict_depth, refine_depth, load_depth

depth, info = estimate_depth(rgb, photo_path="data/input/person.jpg", cache_dir="data/depth")   # the pipeline call
depth = refine_depth(rgb, predict_depth(rgb))           # same idea, without the cache or the report (needs torch)
depth = load_depth("outputs/depth/person/depth.npy")     # a saved map, no torch needed

# unstable photo: calibrate with one near and one far (x, y) point
depth = refine_depth(rgb, predict_depth(rgb, near_xy=(400, 650), far_xy=(100, 120)))
```

`info["warnings"]` is a list of plain sentences, and it is empty for a normal photo.

## The shared depth (`data/depth`)

There's one entry per evaluation photo:

- `<photo>_raw16.png` is the model's own output at its resolution, stretched to 16 bits.
- `<photo>_raw.json` has the real min and max, a SHA-1 of the photo file, the model, the weights commit and the mirror-check scores.

An entry is skipped automatically if the photo file changed or the photo passed in has a different shape (cropped). Then the model runs instead. After adding or changing a photo, rebuild its entry with `--save-cache`.

## Checking near vs far

Depth Anything gives relative inverse depth (bigger = closer), so normalization does not flip anything. To confirm that on real photos instead of assuming it, we label a couple of obvious near/far point pairs per photo in `data/labels/near_far_points.json` (format in `near_far_points.example.json`).

- Coordinates are (x, y) in the original photo's pixels. The code scales them when it shrinks the photo.
- The command line prints how many pairs come out right, and the opt-in test checks at least 80% (the team target).
- On the CP3 run, 6 of 6 pairs came out right.

## Normalization and the CP3 checks

**Default normalization:** stretch between the 2nd and 98th percentiles of the raw output, then clip to 0-1. A few extreme pixels can't squash everything else, and only about 2% of pixels clip at each end.

**Optional calibration pair** (`near_xy`, `far_xy`, or `--calibrate`):

- The far point goes to at most 0.1 and the near point to at least 0.9.
- Whatever is in front of the near point or behind the far point keeps its order in the leftover 0.1 at each end (`headroom`).
- A backwards map gets turned around. A pair whose two points are at almost the same depth is ignored.

**CP3 checks** (details and real numbers in `docs/depth_cp3.md`):

- **Backwards check:** the bottom of a photo is usually nearer than the top, and sky is far. The map is turned around only when both rules agree, and otherwise you get a warning.
- **Flat check:**
  - A photo with almost no detail (a blank wall, open sky) gets flat depth instead of the slope the model makes up for it.
  - Raw output that is almost one value is treated the same way.
- **Photo vs mirror:** the model also runs on the mirrored photo and the two are averaged. If more than 5% of the depth changes by over 5% of its range, you get a warning that the model is unsure about those parts.
- **Clean resizing:** the model's output is resized with bicubic interpolation, kept inside each pixel's 3x3 neighborhood, so there are no rings at sharp edges.

**Other rules:**

- Flat model output (no depth information) becomes a constant 0.5 map instead of dividing by zero.
- NaN or inf from the model become 0 (far), with a warning.
- `normalize_with_info` returns the map plus a dict of what it did. That dict goes into the reports.

## Refinement

- **Default:** joint bilateral filter. Radius = short side / 80 (6 px at 480p, 9 px at 720p), sigma_color = 0.1, 2 passes.
- **Time:** 19 to 35 s per photo at 960 px on Colab's free CPU (about 3 to 8 s on a faster CPU). 640 px is 5 to 7 times faster.
- **Radius history:** CP1 used short side / 40. On our photos that sharpened edges slightly more but also wiped out thin parts that are the same color as what is behind them, so CP2 halved it.
- **Other methods:** `method="guided"` is more than 10x faster but copies photo texture into the depth. `method="none"` gives back the normalized map.

## Limitations and failure notes

- **Relative depth only, not meters.** It is a 2.5D effect, not a 3D reconstruction.
- **Thin things are missing.** Anything under about 2 px at the model's 518 px resolution (hair strands, branches, railings) is missing from the model output, and refinement cannot bring it back.
- **Refinement can only follow color edges.** Where the subject and what's behind it are the same color, it averages their depths together, so thin parts get pulled into the background and gaps fill in. CP5 measured where this helps and where it hurts on four scenes (`docs/depth_cp5.md`).
- **The model makes up depth for blank areas.** The flat check handles a photo that is blank overall, but not a blank region inside a normal photo, like the wall behind the cup.
- **Hard photos:** the mirror check flags where the model is unsure (the near trees in the landscape, the nearest people in the crowd), but doesn't fix it.
- **Sky, glass, mirrors and shiny surfaces** are where monocular models usually go wrong.
- **Hair, a thin hat brim and a white shirt against a pale sky** (`segmentation_1`, CP4): the model's outline is too smooth, and refinement fixes part of it but pushes parts of the subject toward the sky's depth where their colors match. This is the limitation for the paper: `docs/depth_cp4.md`, section 3.

## Tests

```
python -m pytest tests/test_depth.py -v                              # 84 tests, a few seconds, no torch needed
RUN_DEPTH_MODEL_TESTS=1 python -m pytest tests/test_depth.py -v      # also the 2 real-model tests
```

## Status

- **CP1:** model wrapper, normalization to near = 1, near/far check, bilateral baseline, tests, and depth maps on 3 photos.
- **CP2:**
  - the calibration pair with headroom, the guided filter comparison and a smaller default radius
  - the comparison, normalization and mask figures, and the write-up (`docs/depth_cp2.md`)
- **CP3:**
  - `estimate_depth`, input/output checks and the CPU fallback
  - the backwards, flat and mirror checks, and clean resizing
  - shared depth for the 7 evaluation photos in `data/depth`
  - the integration check with the other modules, and the write-up (`docs/depth_cp3.md`)
- **CP4:**
  - raw vs refined depth on a portrait and a layered photo, with 11 near/far checks (all correct in both maps)
  - the frozen interface: `FROZEN_SETTINGS`, the model checkpoint and settings, and tests that lock them
  - the hat and hair limitation, and draft paragraphs for the paper (`docs/depth_cp4.md`)
- **CP5:**
  - the depth ablation on four scenes (guide 8.1): one labeled before/after figure, 18 near/far pairs (all correct before and after), and probe points where refinement helps or hurts (`docs/depth_cp5.md`)
  - runtime and hardware for the four photos, and the model configuration (frozen at CP4)
- **CP6:**
  - the final sign-off: the final `main` checked against the CP3 real-model run that made `data/depth` (the saved depth, the model code, every photo, all tests, the figures and the pipeline) (`docs/depth_cp6.md`, with the record in `docs/depth_signoff.json`)
  - the paper figure, and the depth text for the paper with the attribution and limitations (`docs/depth_cp6.md`)
  - the pinned weights commit in `LICENSES_AND_CREDITS.md`
