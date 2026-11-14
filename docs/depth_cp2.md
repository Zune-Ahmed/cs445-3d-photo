# CP2: depth refinement and normalization (Akshar)

This covers README section 4.1. Short version:

- **Refinement:** the joint bilateral filter stays the default, but with **half the CP1 radius** (short side / 80 instead of / 40). The guided filter we tried is more than 10x faster but copies photo texture into the depth, so it is only an option.
- **Normalization:** the percentile 2-98 stretch stays the default. The new optional **near/far calibration pair** spreads the subject and background apart, and its **headroom** keeps it from clipping big parts of the photo flat.
- **When refinement helps or hurts:** it can only follow color edges. It cleans up boundaries where the subject and the background have different colors. Where they are the same color, it averages them together, so thin parts disappear and gaps fill in (flat patches).

All figures are in `docs/figures/depth_cp2/` and can be remade without the model (see the end of this file).

## Setup

- Photos: the 3 CP1 photos, `person.jpg` (man from behind with a bird on his shoulder), `coffee.jpg` (mug on a desk) and `landscape.jpg` (pines, a mountain and sky). All are from Unsplash, see `LICENSES_AND_CREDITS.md`.
- Model output: the CP1 run of Depth Anything V2 Small (`docs/figures/depth_cp1/*_depth_raw.png`), loaded with `--raw-from`, so no model or torch is needed. Working size is 960 px on the longer side.
- Zoom boxes (`data/labels/zoom_boxes.json`) are on the boundaries the guide asks about: head and shoulder vs trees, the bird's thin feathers, the mug rim and handle vs the wall, tree tops vs sky, the mountain ridge, and dark trees vs dark ground.
- Methods compared:
  - raw model output (plain min/max stretch, just for viewing)
  - normalized (percentile 2-98, no refinement)
  - joint bilateral, CP2 radius (short side / 80) and CP1 radius (short side / 40), sigma_color 0.1, 2 passes
  - color guided filter (He, Sun and Tang 2010), same radius as the CP2 bilateral, eps 1e-3, 2 passes
- Two ways of scoring:
  - **Edge alignment:** the share of the depth map's edge strength that sits within 2 px of an edge in the photo (1.0 = every depth edge is on a photo edge). It is only a rough check, see the caveats at the end.
  - **Quick mask:** depth >= the level halfway between the near and far points of the first labeled pair. It stands in for "which pixels count as the subject", so we can see how a portrait mask would move. It is not Nikhil's `make_subject_alpha`. "Kept" is how much of the unrefined mask survives refinement, "added" is how much new area joins it.

## 1. Raw depth vs edge-aware refinement

![person comparison](figures/depth_cp2/person_depth_comparison.png)
![coffee comparison](figures/depth_cp2/coffee_depth_comparison.png)
![landscape comparison](figures/depth_cp2/landscape_depth_comparison.png)

Whole-photo edge alignment and time (CPU, this machine):

| Photo | Working size | Radius CP2 / CP1 | normalized | bilateral (CP2) | bilateral (CP1 radius) | guided | bilateral time | guided time |
|---|---|---|---|---|---|---|---|---|
| person.jpg | 640x960 | 8 / 16 px | 0.81 | 0.78 | 0.79 | 0.77 | 3.5 s | 0.3 s |
| coffee.jpg | 768x960 | 10 / 19 px | 0.91 | 0.95 | 0.97 | 0.92 | 6.8 s | 0.3 s |
| landscape.jpg | 960x720 | 9 / 18 px | 0.90 | 0.96 | 0.97 | 0.90 | 4.7 s | 0.2 s |

Per zoom (edge alignment, then the quick mask):

| Photo | Zoom | Edge alignment: normalized / bilateral / bilateral CP1 radius / guided | Mask kept: bilateral / CP1 radius / guided | Mask added: bilateral / CP1 radius / guided |
|---|---|---|---|---|
| person | 1. head and shoulder vs trees | 0.96 / 0.97 / 0.99 / 0.97 | 98% / 97% / 95% | 0% / 1% / 1% |
| person | 2. bird on the shoulder (thin feathers) | 1.00 / 1.00 / 1.00 / 1.00 | 85% / 79% / 74% | 2% / 3% / 3% |
| coffee | 1. mug rim and handle vs wall | 0.99 / 1.00 / 1.00 / 1.00 | 99% / 97% / 96% | 3% / 8% / 6% |
| coffee | 2. mug left edge vs bottle and wall | 0.98 / 1.00 / 1.00 / 0.96 | 99% / 99% / 99% | 0% / 0% / 0% |
| landscape | 1. tree tops vs sky | 1.00 / 1.00 / 1.00 / 0.99 | 98% / 98% / 96% | 2% / 2% / 2% |
| landscape | 2. mountain ridge, trees vs mountain | 1.00 / 1.00 / 1.00 / 0.96 | 93% / 93% / 90% | 6% / 7% / 4% |
| landscape | 3. dark tree bottoms vs dark ground | 0.73 / 0.80 / 0.88 / 0.74 | 98% / 98% / 99% | 1% / 3% / 2% |

What we see:

- The model's own edges are already close. Before any refinement, 81-91% of the depth edge strength is within 2 px of a photo edge. Refinement mostly fixes the last few pixels and the blobby outlines of thin shapes.
- On high-contrast boundaries the bilateral filter clearly helps. Tree tops against the blue sky and the trees against the orange mountain get their real jagged outline instead of round blobs, and the soft halo around the mug rim goes away. Coffee goes from 0.91 to 0.95 and the landscape from 0.90 to 0.96.
- On the person photo none of the filters raise the score (0.81 before, 0.77 to 0.79 after). A lot of the man's outline is dark hair, skin in shadow and dark clothes against dark green trees, so there are weak color edges to follow, and the filter pulls depth across the boundary instead (section 3).
- The **guided filter** is more than 10x faster (0.2-0.3 s against 3-7 s), but it copies photo texture into the depth: the hair on the head, the rock texture on the mountain (landscape zoom 2), the highlight on the mug handle and, faintly, the printed text on the mug. It also scores lower than the bilateral filter on every photo. It stays as `method="guided"` for when speed matters more than quality.
- The **CP1 radius** scores a bit higher on edge alignment, but it costs more of the thin parts: the bird zoom keeps 79% of its mask instead of 85%, and on the mug handle it cuts slivers along the highlight and spreads the mask into the desk below (8% added instead of 3%). The edge alignment score can't see that (the bird zoom is 1.00 for every method), so we went with the masks: **CP2 uses half the radius**.

## 2. Normalization

![person normalization](figures/depth_cp2/person_depth_normalization.png)
![coffee normalization](figures/depth_cp2/coffee_depth_normalization.png)
![landscape normalization](figures/depth_cp2/landscape_depth_normalization.png)

"Gap" is depth at the near point minus depth at the far point, using the first labeled pair. A bigger gap means more visible portrait blur and parallax between the two. "Clipped" is the share of pixels stuck at exactly 0 (far) / exactly 1 (near).

| Photo | Pair | plain min/max | percentile 2-98 (default) | pair, no headroom | pair, 10% headroom |
|---|---|---|---|---|---|
| person.jpg | backpack vs trees | gap 0.39, clipped 0.0% / 0.0% | gap 0.45, clipped 1.6% / 2.0% | gap 1.00, clipped 1.6% / 15.2% | gap 0.90, clipped 1.6% / 2.0% |
| coffee.jpg | mug vs back wall | gap 0.46, clipped 0.0% / 0.0% | gap 0.51, clipped 1.9% / 2.0% | gap 1.00, clipped 13.7% / 34.7% | gap 0.84, clipped 1.9% / 2.0% |
| landscape.jpg | trees vs sky | gap 0.75, clipped 0.0% / 0.0% | gap 0.98, clipped 0.4% / 1.8% | gap 1.00, clipped 0.4% / 2.8% | gap 0.98, clipped 0.4% / 1.8% |

**Percentiles (default).** We stretch the 2nd percentile of the raw output to 0 and the 98th to 1. A few extreme pixels can't squash everything else, and a scene whose depth sits in a narrow slice of the model's range still gets the whole 0-1 range. The unit test `test_narrow_depth_range_still_uses_the_full_range` makes a scene that only uses 2% of the range plus one very near speck. Plain min/max leaves the object and background less than 0.05 apart there, and the percentile stretch keeps them more than 0.8 apart. Only the outer ~2% of pixels get clipped at each end (1.6-2.0% on our photos).

**The narrow-range case we actually hit.** On the person and coffee photos the subject ends up in the middle of the range, because something nearer is in the frame: the keyboard and desk in front of the mug, and the blurry shoulder in the bottom right of the person photo. The subject-to-background gap is only 0.45-0.51, so portrait blur and parallax between them would be about half as strong as they could be.

**Calibration pair (optional, for unstable photos).** You give one point you know is near and one you know is far. The far point goes to (at most) 0.1 and the near point to (at least) 0.9, with a straight line in between.

- If the model's map came out backwards (the near point is behind the far one), it gets turned around.
- If the two points are at almost the same depth (less than 5% of the 2-98 range apart), the pair is ignored and we use percentiles, since stretching between them would only blow up noise.

**Why the headroom.** Our first version put the pair at exactly 1 and 0 ("no headroom"). It does give a gap of 1.00, but everything nearer than the near point clips to the same flat 1: 15% of the person photo, and 35% of the coffee photo (the whole desk and keyboard, plus 14% clipped flat at the far end). Those regions would get no depth differences at all, so no blur change and no parallax inside them. With 10% headroom, the stuff in front of the near point and behind the far point keeps its order in the leftover 0.1 at each end. Clipping drops back to the same ~2% as percentiles, and the gap is still 0.84-0.90. On the landscape the pair is already at the ends, so it changes nothing there (0.98).

The headroom part only ever squeezes the depth of what's beyond the two points; it never stretches it. An earlier version gave that part a share of the range based on how many pixels were there. That stretched the noise on a flat background behind the far point (2.6x on the test scene), so it got replaced. `test_calibration_does_not_blow_up_noise_on_flat_regions` checks for this.

When to use the pair:

- the near/far check fails (the map looks backwards)
- the subject sits in the middle of the range and the effects look weak
- the sky or a reflection grabbed one end of the range

Pick the near point on the subject and the far point on the background you want blurred the most. With `--calibrate` the command line uses the first pair for each photo in `--labels`.

## 3. When refinement improves the mask, and when it makes flat patches

![person mask](figures/depth_cp2/person_depth_mask.png)
![coffee mask](figures/depth_cp2/coffee_depth_mask.png)
![landscape mask](figures/depth_cp2/landscape_depth_mask.png)

Green is the quick mask (depth >= halfway between the near and far points), yellow is its outline.

**Refinement improves the mask when the subject and the background have different colors.**

- *Tree tops vs sky (landscape zoom 1).* The unrefined mask has round bubbles along the tree edge. After refinement the outline follows the actual branches against the blue sky.
- *Trees vs the mountain (landscape zoom 2).* Same thing against the orange rock: the mask takes the tree's real shape.
- *Mug rim and handle (coffee zooms 1 and 2).* The unrefined mask sticks out past the rim by a couple of pixels (a halo of wall that would stay sharp in portrait mode). After refinement it sits right on the rim and the handle.
- *Synthetic check.* On the test scene, where we know the true outline, the mask's overlap with the true disk goes from 0.98 to 1.00 (`test_refinement_makes_a_cleaner_mask_on_a_clean_edge`).

**Refinement makes flat patches when the subject and what's behind it have the same color.** The filter averages depth over pixels with similar colors. When the near thing and the far thing look alike, their depths get averaged into one even value, so the edge between them smears and thin parts lose.

- *Dark tree bottoms vs dark ground (landscape zoom 3).* The dark trees and the dark slope behind them get smoothed into one bright smooth blob in the depth map. The gaps between the trees partly fill in (the mask grows by 1% at the CP2 radius and 3% at the CP1 radius). The edge alignment goes *up* here (0.73 to 0.80) even though depth detail was lost, because the edges that vanished had no photo edge under them.
- *The bird's wing and tail (person zoom 2).* The thin dark gray feathers sit in front of dark green trees. Refinement pulls them toward the background depth, so 15% of the mask in that zoom drops out at the CP2 radius, 21% at the CP1 radius and 26% with the guided filter.
- *The shadowed side of the head (person zoom 1).* Dark skin and hair against dark trees: at the CP1 radius the right edge of the head gets cut out of the mask, and the CP2 radius mostly keeps it (98% kept).
- *Texture holes (guided filter).* Hair, the mug's highlight and the rock texture punch small holes and specks into the guided filter's mask.

This trade-off is why the radius got halved: a smaller window has fewer same-colored background pixels to average with, so thin parts survive better. And the boundaries we care most about (subject vs sky, wall, or a differently colored background) still get cleaned up.

**What this means for the other modules.**

- Portrait (Nikhil): depth alone, refined or not, can't separate thin parts that are the same color as the background. Combining it with segmentation is the way to keep those.
- Parallax and inpainting (Zunaid, Alexander): use `depth.npy` or `refine_depth(rgb, depth)` as before. If a photo has thin dark parts in front of a dark background, `method="none"` keeps the model's blockier but complete shapes.

## Settings

| Setting | Default | How to change it | Notes |
|---|---|---|---|
| percentiles | 2 / 98 | `low_pct`, `high_pct`; `--low-pct`, `--high-pct` | raw values past them clip to 0 / 1 |
| calibration pair | off | `near_xy`, `far_xy`; `--calibrate` (first pair in `--labels`) | flips a backwards map; ignored if the two points are less than 5% of the range apart |
| headroom | 0.1 | `headroom`; `--headroom` | 0 = the near/far points go to exactly 1 and 0; capped at 0.4 |
| flat model output | 0.5 everywhere | (built in) | no depth information, so everything is "middle" |
| NaN / inf from the model | 0 (far) | (built in) | |
| refinement method | `bilateral` | `method`; `--method bilateral / guided / none` | `none` returns the normalized map |
| radius | short side / 80 (6 px at 480p, 9 px at 720p) | `radius`; `--radius` | CP1 used short side / 40 |
| bilateral color sigma | 0.1 (colors in 0-1) | `sigma_color` | smaller = stops at weaker color edges |
| passes | 2 | `iterations`; `--iterations` | |
| guided filter eps | 1e-3 | `eps`; `--eps` | only for `method="guided"` |
| working size | 960 px on the longer side | `--max-side` | the command line only |
| quick mask level | halfway between the first near/far pair, else Otsu | `--mask-level` | only used for `depth_mask.png` |

Everything that was used gets saved in `outputs/depth/<photo>/depth_meta.json`: normalization mode, the raw-to-depth points, clipped shares, radii, scores and timings.

## Caveats

- These figures were made from the CP1 model output saved as 8-bit PNGs (256 levels). A fresh run with the model also saves `depth_raw16.png` with 65536 levels. The maps look the same, but small numbers like the clipped shares can move a little.
- The edge alignment score is a rough check. It rewards depth edges copied from texture (a logo, a highlight) as much as real boundaries. It doesn't notice when a depth edge disappears completely (the bird zoom stays at 1.00 while its mask shrinks). It also goes up when the normalization adds contrast (the person photo scores 0.94 with the calibration pair against 0.81 with percentiles), so only compare scores of maps with the same normalization.
- Our portrait is from behind, so there is no face in the test set yet. A front-facing portrait would be a good 4th photo.
- Three photos is not a lot. The numbers show the trend, they are not a benchmark.

## Remake everything

From the repo root, no torch needed:

```
python -m src.depth --input data/input/person.jpg data/input/coffee.jpg data/input/landscape.jpg \
    --raw-from docs/figures/depth_cp1 --labels data/labels/near_far_points.json \
    --zooms data/labels/zoom_boxes.json
```

The figures land in `outputs/depth/<photo>/` (`depth_comparison.png`, `depth_normalization.png`, `depth_mask.png`) and were copied here as `docs/figures/depth_cp2/<photo>_depth_*.png`. Drop `--raw-from` to run the real model instead. Add `--calibrate` to use the near/far pairs.

## References

- L. Yang et al., "Depth Anything V2", NeurIPS 2024 (arXiv:2406.09414). The depth model.
- K. He, J. Sun and X. Tang, "Guided Image Filtering", ECCV 2010. The guided filter (our own NumPy version).
- G. Petschnigg et al., "Digital Photography with Flash and No-Flash Image Pairs", SIGGRAPH 2004, and J. Kopf et al., "Joint Bilateral Upsampling", SIGGRAPH 2007. The joint bilateral filter and using it to clean up upsampled depth.
- N. Otsu, "A Threshold Selection Method from Gray-Level Histograms", IEEE Trans. SMC, 1979. The fallback level for the quick mask.
