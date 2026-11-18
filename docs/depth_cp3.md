# CP3: depth for the integrated pipeline (Akshar)

This covers my line in README section 5.2. Short version:

- **One call for the pipeline:** `depth, info = estimate_depth(rgb, photo_path, cache_dir="data/depth")`. The depth is ready for every other module, and `info` is plain JSON for `metadata.json`.
- **Consistent depth for the evaluation photos:** the model's output for the 7 photos on main is saved in `data/depth`. Anyone who loads it gets the same depth as running the model (at most 0.000012 apart), with no torch and no model run.
- **Checks:** clear errors for bad inputs, a CPU fallback, a backwards check, a flat check, and a check for parts of the depth the model is unsure about. All of them were tested with the real model on Colab (section 3).
- **What the real run changed:** the first version of the flat check never fired, because Depth Anything makes up a slope even for a blank photo. The flat check now also looks at how much detail the photo has (section 3.3).

## 1. Using it from the pipeline

```python
from src.depth import estimate_depth, depth_to_gray

depth, depth_info = estimate_depth(rgb, photo_path=args.input, cache_dir="data/depth")
cv2.imwrite(os.path.join(args.out, "depth.png"), depth_to_gray(depth))   # the depth.png from guide 5.3
metadata["depth"] = depth_info
```

- `rgb` is the photo at the pipeline's working size, (H, W, 3) uint8 RGB. `depth` comes back as (H, W) float32 in [0, 1], 1 = near, same size as `rgb`, already refined.
- If `data/depth` has this photo, its saved model output is used. Otherwise the model runs, on the GPU if there is one and on the CPU if not. The saved output is at the model's own resolution, so it works for any working size. It gets skipped automatically if the photo file changed or was cropped.
- `depth_info` has:
  - where the depth came from (`raw.source` is "cache" or "model")
  - the model and pinned weights commit, and the device
  - the normalization, the backwards / flat / mirror checks, and the refinement settings
  - timings
  - `warnings`, plain sentences that are empty for a normal photo
- `predict_depth(rgb)` and `refine_depth(rgb, depth)` still work the same, and now include the backwards and flat checks too.

## 2. The evaluation photos and their shared depth

The 7 photos on main, suggested as the team's fixed set:

| Photo | What it tests |
|---|---|
| `person.jpg` | portrait, man from behind with a bird |
| `segmentation_1.jpg` | portrait, woman on a desert road |
| `can_closet.jpg` | layered, can in front of clothes |
| `coffee.jpg` | layered, mug on a desk |
| `cup.jpg` | layered, cup in front of a plain wall |
| `segmentation_2.jpg` | hard, crowded street |
| `landscape.jpg` | hard, mostly far away |

![shared depth for all 7 photos](figures/depth_cp3/eval_depth_sheet.png)

Each photo has `data/depth/<photo>_raw16.png` and `<photo>_raw.json`:

- The PNG holds the model's own output at its resolution (about 518 px), stretched to 16 bits.
- The JSON holds the real min and max, a SHA-1 fingerprint of the photo file, the model and its pinned weights commit (`5426e4f0...`), whether mirror averaging was on, and the mirror check scores.

All 7 together are 2.5 MB. They were made in one Colab run (CPU) with:

```
python -m src.depth --input data/input/*.jpg --cache-dir data/depth --save-cache
```

## 3. Results from the real model (Colab, CPU, 960 px)

| Photo | Model, photo + mirror | Same result twice | Cache vs model | Backwards check (ground, sky) | Raw spread | Edges | Changed > 5% when mirrored |
|---|---|---|---|---|---|---|---|
| person | 9.7 s | identical | 0.000005 | ok (-0.45, -0.05) | 1.00 | 5.5% | 0.9% |
| segmentation_1 | 9.7 s | identical | 0.000012 | ok (-0.82, no sky) | 1.00 | 11.8% | 0.4% |
| can_closet | 17.9 s (incl. loading the model) | identical | 0.000007 | ok (-0.77, no sky) | 0.97 | 4.9% | 0.2% |
| coffee | 7.1 s | identical | 0.000006 | ok (-0.80, no sky) | 0.96 | 4.3% | 2.8% |
| cup | 9.2 s | identical | 0.000008 | ok (-0.40, -0.18) | 0.86 | 13.0% | 1.0% |
| segmentation_2 | 10.1 s | identical | 0.000006 | ok (-0.48, -0.18) | 1.00 | 21.2% | **9.3%** |
| landscape | 8.3 s | identical | 0.000006 | ok (-0.81, -0.65) | 1.00 | 5.8% | **18.1%** |

"Cache vs model" is the largest difference in the final 0-1 depth between running the model and loading `data/depth`. "Edges" is the share of the photo that is edges (`photo_detail`). I measured it afterwards on the same photos, since that check came after this run (3.3). The hand-picked near/far pairs on person, coffee and landscape came out right 6 of 6. None of the 7 photos got flipped or flattened, which is what the two real-model tests check.

### 3.1 Consistency

- **Same photo twice:** identical on the CPU (difference 0).
- **Shared cache vs running the model:** at most 0.000012 apart (from the 16-bit storage).
- **GPU vs CPU:** not measured yet. This run used a CPU runtime. The notebook compares the two automatically on a GPU runtime.

### 3.2 Backwards depth

The check uses two everyday rules: the bottom of a photo is usually nearer than the top, and sky is far away. It only turns the map around when both rules agree, and otherwise it warns. Scores below 0 mean the photo looks the right way around.

- **Real photos:** all 7 came out "ok". None were flipped.
- **A backwards model:** I turned the model's output around, as if a model used bigger = farther.
  - On the landscape, both rules fired, the map got turned back automatically, and it matched the normal depth.
  - On the other 6 there is no clear sky, so only the ground rule fired. The check warns and doesn't flip. The fix is a near/far pair or `flip="always"`.
  - Depth Anything never came out backwards on any of our 7 photos, so this is a safety net. It matters most if the team ever plugs in another model's depth.
- **Upside-down photos:** I ran the model on each photo turned 180 degrees. All 7 came out "suspect" (only the ground rule fired) and none got flipped. That's what the two-rule design is for: the depth is right, the photo is just upside down.

![stress tests](figures/depth_cp3/stress_tests.png)

The top row shows the backwards model on the landscape, with no fix and after the check. The other rows are the flat inputs from 3.3.

### 3.3 Flat depth

**First version.** It looked at the raw spread, (98th - 2nd percentile) / the larger of the two. All 7 photos are at 0.86 to 1.00, so none were touched. But on four flat inputs it never fired either:

| Input | Raw spread | Edges |
|---|---|---|
| sky crop | 1.00 | 0.0% |
| plain white wall crop | 0.64 | 0.0% |
| blank gray image | 0.91 | 0.0% |
| rock texture crop | 0.57 | 32% |

The figure above shows why: the model makes up a ground-like slope, or even an oval blob for the blank gray image. Stretching that to 0-1 would make the parallax move a blank wall like a 3D scene.

**Now.** The flat check also looks at the photo's detail, meaning how much of it is edges:

- Below 0.05% the depth becomes a constant 0.5.
- Above 0.3% it is left alone.
- In between, the depth contrast is scaled down partway.

The sky, wall and blank gray (0%) now get flat depth and a warning. The rock (32%) and all 7 photos (4.3% to 21%) are untouched. The raw-spread rule is still there, but on Depth Anything it only catches output that is almost one value. The `stress_tests.png` figure is from the run before this change, so its "after the flat check" column still shows the made-up depth.

### 3.4 Parts the model is unsure about (photo vs mirror)

By default the model also runs on the mirrored photo, and the two runs are averaged.

- **The averaging itself barely changes anything.** The normalized depth moves by 0.1% to 1.1% of its range. Edge alignment after refinement is within 0.012 either way, slightly lower on 5 of 7 photos. So it doesn't make edges sharper.
- **Its real value is the disagreement check.** It flagged exactly the two hard photos:
  - the landscape: 18% of the depth changed by more than 5% of its range, mostly in the near trees
  - the crowd: 9%, mostly the nearest people

  The bright parts of the third panel in each check figure show where.
- **It's not just an overall scale difference** between the two runs. The same amount of difference is still there after normalization, so the model is unsure about those parts themselves.
- **Warning threshold:** it warns when more than 5% of the depth changes. That puts the warning on those two photos only.
- **Cost:** twice the model time, and only for photos that aren't in `data/depth`.

![landscape check](figures/depth_cp3/landscape_depth_check.png)
![crowd check](figures/depth_cp3/segmentation_2_depth_check.png)

The warning text in these figures is from the first run; it was reworded afterwards.

### 3.5 Clean resizing at edges

The model works at about 518 px, and its output gets resized to the photo. Plain bicubic resizing overshoots at sharp edges. On our photos it would leave values outside the nearby range on 0.15% to 0.8% of the pixels, by up to 4% to 12% of the depth range (worst: the landscape tree edges). `upsample_raw` keeps each pixel inside the min and max of its 3x3 neighborhood, so those rings are gone.

### 3.6 Inputs, outputs and CPU fallback

- **Odd inputs, tested on Colab:**
  - a grayscale photo works, with no warnings
  - an RGBA PNG loads as RGB
  - a 10x10 image gives "only 10x10 pixels, too small to use"
- **Other input errors, covered by tests:** a missing file, a HEIC photo ("export it as JPG"), grayscale or RGBA arrays passed straight in, and empty arrays.
- **Photo warnings:** a photo that is almost one color, mostly black or mostly blown out, or bigger than 2500 px.
- **Output:** every depth still goes through `check_depth`: shape, float32, 0-1, no NaN or inf. NaN or inf from the model is set to far and reported.
- **Bad photos in a batch:** the command line skips a broken photo or a near/far point outside the photo and keeps going with the rest.
- **CPU fallback:**
  - If the GPU can't be used, or runs out of memory during a run, the model moves to the CPU and tries again.
  - `CS445_DEPTH_DEVICE` (cpu, cuda or mps) is checked for typos.
  - Without torch, the error says to `pip install -r requirements.txt`, or to use `data/depth`.
  - This Colab run was on a CPU, so the GPU-to-CPU switch is only covered by tests (a simulated out-of-memory error), not by a real GPU yet.
- **Weights version:** the first run left `weights_commit` empty, because pinned downloads aren't stored under "main" in the Hugging Face cache. `model_info()` now records the pinned commit, and the 7 JSON files in `data/depth` were updated to match.

### 3.7 Timing (Colab's free CPU, 960 px)

- **The model** (photo + mirror): 7 to 10 s per photo, and 18 s for the first one because of loading the weights. 0 s when the photo is in `data/depth`.
- **Refinement** (joint bilateral filter): 19 to 35 s per photo on Colab's CPU, and about 3 to 8 s on a faster machine. Working at 640 px is 5 to 7 times faster (fewer pixels and a smaller filter radius). `method="guided"` takes about 1 s but copies photo texture into the depth (see `docs/depth_cp2.md`).

## 4. It works with the other modules

![integration check](figures/depth_cp3/integration_check.png)

On 4 of the evaluation photos, I passed the shared depth from `data/depth` through Nikhil's `make_subject_alpha` and `render_portrait`, Zunaid's `render_parallax_frame` (camera moved by plus or minus 2% of the width), and Alexander's `fill_holes`.

- Every output has the photo's size and type, with nothing undefined (NaN).
- The holes after warping cover 1.2% to 4.1% of each frame, and the fill handles them.
- All 107 tests in the repo pass with this depth code: 69 depth (plus 2 opt-in real-model tests), 3 parallax, 8 portrait and 27 inpainting.

Two things I noticed for the other modules:

- **Mask:** the mask keeps everything at least as near as the focus point. So the desk in front of the can and the ground in front of the woman count as "subject" and stay sharp.
- **Speed:** the warp loops over pixels in Python, about 0.6 to 0.9 s per frame at 640 px. A 72-frame clip takes about a minute at that size.

## 5. Settings

| Setting | Default | Notes |
|---|---|---|
| `USE_TTA` | True | also run the model on the mirrored photo and average; `--no-tta` |
| `FLAT_SPREAD`, `FULL_SPREAD` | 0.05, 0.25 | raw-spread part of the flat check |
| `LOW_DETAIL`, `FULL_DETAIL` | 0.0005, 0.003 | detail part of the flat check (share of the photo that is edges) |
| `BACKWARDS_LEVEL` | 0.2 | how strongly a rule must disagree before it counts |
| `UNSTABLE_WARN` | 0.05 | warn when more than this share of the depth changes by over 5% when mirrored |
| `flip` | "auto" | "auto" flips only when both rules agree; "always" or "never"; `--flip` |
| `flat_check` | True | `--no-flat-check` turns it off |
| `cache_dir` | None | the team's is `data/depth`; `--cache-dir`, and `--save-cache` to write it |
| `CS445_DEPTH_DEVICE` | not set | force cpu, cuda or mps |

CP1 and CP2 settings (normalization, calibration pair, refinement) are unchanged; see `docs/depth_notes.md`.

## 6. Limits

- **Backwards depth is only fixed automatically when there's a clear sky.** Otherwise it's a warning.
- **The flat check works on the whole photo.** It flattens photos that are blank overall. It doesn't flatten a blank region inside a normal photo, such as the wall behind the cup. The model still invents a gentle slope there.
- **The mirror check finds where the model is unsure but doesn't fix it.** It reports it.
- **GPU vs CPU** results haven't been compared yet.
- **Relative depth only.** The guide's landscape test (the effect shouldn't look exaggerated) mostly comes down to the camera-shift strength in the pipeline. On our depth the sky is a flat 0 and the mountain stays far, so with a small shift only the trees move much.

## 7. Remake

From the repo root:

- **Tests** (no torch needed):

  ```
  python -m pytest tests/test_depth.py -v
  ```

  The result should be 69 passed, 2 skipped. `RUN_DEPTH_MODEL_TESTS=1` runs the two real-model tests too.
- **Check figures from the shared depth** (no torch needed):

  ```
  python -m src.depth --input data/input/*.jpg --cache-dir data/depth
  ```

  They land in `outputs/depth/<photo>/depth_check.png`.
- **Rebuild `data/depth` with the real model:**

  ```
  python -m src.depth --input data/input/*.jpg --cache-dir data/depth --save-cache
  ```

## References

- L. Yang et al., "Depth Anything V2", NeurIPS 2024 (arXiv:2406.09414). The depth model.
- C. Godard, O. Mac Aodha and G. Brostow, "Unsupervised Monocular Depth Estimation with Left-Right Consistency", CVPR 2017. Running the model on the mirrored image and combining the two (their "post-processing" step).
- J. Canny, "A Computational Approach to Edge Detection", IEEE PAMI, 1986. The edges used by the detail check.
