# CP6 - Parallax Final Sign-off (Zunaid)

## 1. Final check

For CP6, I checked my parallax code against the latest merged `main` (`7a99488`). I didn't change `src/parallax.py` or `src/pipeline.py` because the CP5 implementation was already working. This checkpoint is for verifying the results and handing off my part of the paper.

I ran the full test suite again. It finished with **198 passed and 2 skipped**. Both skips are the optional real depth-model tests in `tests/test_depth.py`, which only run when `RUN_DEPTH_MODEL_TESTS=1`. There were no failed tests.

I also reran the CP5 comparison and the complete six-scene pipeline from a fresh copy of the merged repository. All six scenes passed the existing output validator. Each scene generated a 73-frame video at 24 FPS, along with its portrait, depth, mask, parallax frames, and comparison image. The longest side was set to 320 pixels for these evaluation runs. These are the scenes I checked:

| Scene | Holes before filling | Validation |
|---|---:|---|
| `segmentation_1` | 1.35% | PASS |
| `segmentation_2` | 1.09% | PASS |
| `coffee` | 1.24% | PASS |
| `cup` | 1.21% | PASS |
| `landscape` | 1.77% | PASS |
| `person` | 0.66% | PASS |

The percentages are the fraction of pixels missing after warping, before inpainting. The validator checks saved frames, hole masks, video decoding, frame count, and consistency with the metadata. It does not measure how realistic the new view looks compared with a real second camera.

## 2. Figure for the paper

![Parallax comparison and mug-edge close-ups](figures/cp6_parallax_paper.png)

**Figure caption:** Three ways of moving the same photo by a nominal 16-pixel horizontal shift. Flat translation moves everything together, while the two-plane method gives the subject and background different depths. Our depth-layered method uses the predicted depth at each pixel. The bottom row shows the mug edge more closely. The percentages are missing pixels before inpainting; the displayed images use Telea inpainting. The two-plane output has a doubled left edge, while the depth-layered output changes that artifact but still distorts details on the mug.

The figure comes from the existing `coffee.jpg` evaluation image and the same renderer used in CP5. It can be reproduced with:

```powershell
python -m scripts.parallax_paper_figure
```

The original wider CP5 comparison is `docs/figures/cp5_coffee_comparison.png`. The six-scene result is `docs/figures/cp5_six_scenes.png`. Both are already in `main`.

## 3. Text for the paper

### Approach: parallax rendering

For the parallax part, I used the relative depth map to shift pixels by different amounts instead of moving the whole photo equally. A pixel at `(x, y)` moves to `(x + dx * depth, y + dy * depth)`, with depth normalized between 0 and 1. I splat pixels onto neighboring positions and use a Z-buffer so nearer pixels have priority when multiple pixels land at the same place. This leaves holes where parts of the background were hidden in the original photo. I pass those holes to Alexander's inpainting code before saving the animation.

### Results: parallax comparison

I compared flat translation, a two-plane foreground/background depth map, and the refined per-pixel depth map on three images. The coffee image shows the difference clearly. For a nominal 16-pixel shift, the flat method moves both marked points 16 pixels, the two-plane method moves them 16 and 3.2 pixels, and the depth-layered method moves them 9.04 and 0.88 pixels. The depth-layered version has a more gradual change around the mug, while the two-plane version has a visible doubled edge. The missing-pixel rates before inpainting were 6.25%, 3.77%, and 3.39%, respectively. These point shifts come from the predicted depth values, not from tracking a real camera view.

### Limitations

The result is still a 2.5D effect made from one image. It doesn't know what is actually behind the mug or other foreground objects, so filling holes can only guess those regions. Depth errors can also stretch boundaries and lettering. On the landscape image, depth-layered motion actually left more missing pixels than the two-plane version (4.47% versus 1.61%). I wouldn't use the hole percentage alone to claim one method is always better, especially because the depth maps do not move every pixel by the same distance. We don't have ground-truth photos taken from the shifted viewpoints.

### Contribution and attribution

I implemented `src/parallax.py` (depth-based warping, camera shifts, and Z-buffer) and worked on integration in `src/pipeline.py`. My CP5 work added the parallax and full-pipeline evaluation scripts, tests, figures, and results. This CP6 handoff adds the paper figure and verifies the merged pipeline. Akshar's code provides the relative depth maps, Nikhil's code provides the subject masks and portrait effect, and Alexander's code fills holes and exports video. The depth predictor is the pretrained Depth Anything V2 Small model, not a model we trained. The coffee photo and other evaluation images are credited in `LICENSES_AND_CREDITS.md`.

## 4. Short version for the paper

We create 2.5D camera movement by shifting each image pixel proportionally to its predicted relative depth. Our renderer splats pixels to nearby output positions and uses a Z-buffer to keep nearer surfaces visible, then fills holes with inpainting. On the coffee image, a nominal 16-pixel camera shift moves the marked mug and wall points by 9.04 and 0.88 pixels, compared with 16 pixels each for flat translation. The depth-layered result avoids the abrupt two-plane depth boundary but can distort lettering and thin edges. It isn't a true second view because the hidden background has to be estimated from one image (Figure X).

## 5. Reproducing my results

From the repository root:

```powershell
python -m pytest -q
python -m scripts.eval_cp5_parallax
python -m scripts.eval_cp5_pipeline
python -m scripts.parallax_paper_figure
```

The first command checks the full merged code. The second saves comparisons, a CSV, and a 72-frame video under `outputs/cp5/`. The third creates six complete outputs and checks them under `outputs/cp5_pipeline/`. The last command regenerates the figure for the paper. The project already contains cached depth maps and evaluation images, so these runs don't require downloading the model weights.

For a short README entry, the parallax and pipeline examples can be run with `python -m scripts.eval_cp5_parallax` and `python -m scripts.eval_cp5_pipeline`. The saved results are in `outputs/`, while the figures and CSVs committed for the report are in `docs/figures/` and `docs/`.

## 6. Handoff

My parallax and integration portion is ready for the team to combine with the other CP6 write-ups. This sign-off is for my part, not for the whole team's final submission. The team still needs to finish the paper, check image and model credits, review the README, and package the final files together.
