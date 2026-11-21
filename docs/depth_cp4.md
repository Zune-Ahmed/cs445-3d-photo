# Depth at CP4: comparison and freeze (Akshar)

Guide section 7.1 asks for three things before the feature lock:

1. raw vs refined depth on one portrait and one layered-object photo, with a labeled comparison and near/far ordering checks
2. freeze `predict_depth` / `refine_depth`, and record the model checkpoint and settings
3. one difficult depth edge that stays for the limitations section

Everything here comes from the team's saved model output in `data/depth`, so it doesn't need torch or a GPU. To make it all again from the repo root:

```
python scripts/depth_compare.py --photos data/input/segmentation_1.jpg data/input/coffee.jpg
```

It writes `docs/figures/depth_cp4/`: the two comparison figures, the limitation figure, `checks.md` / `checks.json` with every number below, and `settings.json` (the frozen settings). The near/far points and zoom boxes it uses are in `data/labels/`. The CP5 depth ablation (guide 8.1, three scenes) can reuse the same script with one more photo.

## 1. Raw vs refined depth

| | Portrait | Layered objects |
|---|---|---|
| Photo | `segmentation_1.jpg`: a woman in a cowboy hat on a desert road, a tanker truck behind her | `coffee.jpg`: keyboard, mug, bottle and wall on a desk |
| Working size | 640x960 | 768x960 |
| Figure | `segmentation_1_raw_vs_refined.png` | `coffee_raw_vs_refined.png` |

- **Raw** is the model output stretched to 0-1 between its 2nd and 98th percentiles (with the backwards and flat checks), before refinement.
- **Refined** is `refine_depth` with the frozen defaults: a joint bilateral filter guided by the photo, radius = short side / 80 (8 px and 10 px here), sigma_color 0.1, 2 passes.

Each figure shows the photo with numbered near (red) and far (blue) points, both depth maps with the same marks, zoomed crops of the edges, and the ordering checks typed out underneath.

### Near/far ordering

I picked the pairs from the photos alone, before looking at the depth, and only kept pairs where the order is obvious. I dropped "mouse vs mug" on the desk: the mouse is in front of the mug's base, but the mug's raised front is about as close to the camera, so there is no clear answer. Depth is 0-1 with 1 = near, and the margin is near minus far.

| Photo | Pair (near vs far) | Raw | Refined |
|---|---|---|---|
| portrait | her back vs the tanker truck | 0.76 vs 0.18 (+0.58) | 0.77 vs 0.18 (+0.58) |
| portrait | her leg vs the road beside it | 0.78 vs 0.55 (+0.23) | 0.78 vs 0.54 (+0.24) |
| portrait | road at the bottom edge vs her boots | 0.97 vs 0.79 (+0.19) | 0.97 vs 0.78 (+0.19) |
| portrait | tanker truck vs sky | 0.17 vs 0.00 (+0.17) | 0.16 vs 0.00 (+0.16) |
| portrait | right hat brim vs the sky next to it | 0.57 vs 0.00 (+0.57) | 0.56 vs 0.00 (+0.56) |
| layered | mug vs back wall | 0.56 vs 0.06 (+0.51) | 0.56 vs 0.06 (+0.51) |
| layered | keyboard vs wall on the right | 0.87 vs 0.02 (+0.85) | 0.87 vs 0.02 (+0.85) |
| layered | keyboard vs mug | 0.77 vs 0.59 (+0.18) | 0.77 vs 0.58 (+0.18) |
| layered | mug vs bottle on the left | 0.56 vs 0.31 (+0.25) | 0.56 vs 0.31 (+0.25) |
| layered | bottle vs back wall | 0.31 vs 0.07 (+0.23) | 0.31 vs 0.07 (+0.23) |
| layered | mug handle vs the wall seen through it | 0.47 vs 0.12 (+0.35) | 0.47 vs 0.12 (+0.34) |

All 11 pairs are in the right order in both maps, and refinement changes the margins by at most 0.007. That is what it should do: refinement only moves depth near edges, so the order of whole objects comes from the model. The smallest margins are the tanker truck vs the sky (+0.16) and the keyboard vs the mug (+0.18), and both are still clear.

The new pairs are in `data/labels/near_far_points.json` (original photo pixels), so the opt-in real-model test (`RUN_DEPTH_MODEL_TESTS=1`) checks them too.

### Edges

| | Edge alignment, raw | Refined |
|---|---|---|
| portrait, whole photo | 0.99 | 0.98 |
| portrait, hat and hair zoom | 0.997 | 0.994 |
| portrait, right arm and waist zoom | 0.97 | 0.97 |
| layered, whole photo | 0.90 | 0.94 |
| layered, mug rim and handle zoom | 0.99 | 1.00 |
| layered, mug left edge zoom | 0.99 | 1.00 |

Edge alignment is the share of the depth map's edge strength within 2 px of a photo edge. It is only a rough check: CP2 showed that it rewards copied texture and doesn't notice edges that vanish, so the zooms matter more.

- **Where refinement helps:** on the desk the raw edges are soft (the model runs at about 518 px and we upsample), and refinement snaps the mug's left side and handle onto the photo edges (0.90 to 0.94 for the whole photo). On the portrait it brings back the edge of her left shoulder that the raw map cut off (0.25 to 0.64) and pulls many loose hair strands forward.
- **Where it doesn't help:** the portrait's raw edges already line up (0.99), so there is little to gain, and around the hat it makes new mistakes (section 3).
- **Cost:** about 4 s (portrait) and 7 s (desk) per photo on a 4-core CPU, since the model output comes from the cache. Colab's CPU was slower (20-35 s at this size in CP3).

## 2. Frozen interface (CP4 feature lock)

These are the calls teammates use. Their arguments and defaults are now fixed:

```python
predict_depth(rgb, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None,
              headroom=0.1, flip="auto", flat_check=True) -> depth
refine_depth(rgb, depth, method="bilateral", radius=None, sigma_color=0.1,
             iterations=2, eps=1e-3) -> depth
estimate_depth(rgb, photo_path=None, cache_dir=None, save_cache=False, method="bilateral",
               near_xy=None, far_xy=None, flip="auto", flat_check=True, tta=None) -> (depth, info)
```

- `rgb` is (H, W, 3) uint8 RGB. `depth` is (H, W) float32 in [0, 1], 1 = near, the same size as `rgb`. Points are (x, y) = (column, row).
- `predict_depth(rgb)` and `refine_depth(rgb, depth)` work exactly like in `docs/interfaces.md`. Everything else is an optional keyword.
- The pipeline should use `estimate_depth(rgb, photo_path=path, cache_dir="data/depth")`. It takes the saved model output when the photo is in `data/depth` (no torch needed), runs the checks and the refinement, and returns `info` for `metadata.json`.

**Model checkpoint**

| | |
|---|---|
| Model | Depth Anything V2 Small, `depth-anything/Depth-Anything-V2-Small-hf` on Hugging Face |
| Weights | commit `5426e4f0f36572d16453bbda7a8389317b1bef99` (`MODEL_REVISION` in `src/depth.py`) |
| License | Apache-2.0, for the Small model only (Base and Large are CC-BY-NC-4.0, so we don't use them) |
| How it runs | the model's own processor (about 518 px), on the photo and on its mirror image, averaged, then resized back to the photo |
| Citation | Yang et al., "Depth Anything V2", NeurIPS 2024, arXiv:2406.09414 |

**Settings**

| Step | Frozen setting |
|---|---|
| Normalization | 2nd to 98th percentile stretch, 1 = near; optional near/far calibration pair with 0.1 headroom |
| Backwards check | flips the map only when the ground rule and the sky rule both say "backwards" by more than 0.2 |
| Flat check | turns the contrast down when the raw spread is under 0.25 (flat at 0.05), or when edges cover under 0.3% of the photo (flat at 0.05%) |
| Mirror check | warns when over 5% of the pixels change by over 5% of the depth range |
| Refinement | joint bilateral, radius = short side / 80, sigma_color 0.1, 2 passes (`guided` and `none` are options) |
| Command line | `--max-side 960`, `--method bilateral`, `--low-pct 2`, `--high-pct 98`, `--iterations 2` |
| Shared depth | `data/depth/<photo>_raw16.png` + `<photo>_raw.json`: the 16-bit model output, the photo's SHA-1 and the model info |

**How the freeze is kept**

- `FROZEN_SETTINGS` and `INTERFACE_VERSION = "cp4-2026-11-20"` at the top of `src/depth.py` write all of this down, with the values typed out. A copy is in `docs/figures/depth_cp4/settings.json`, and every report says which version made it (`interface_version` in the info from `estimate_depth` and in `depth_meta.json`).
- 9 new tests in `tests/test_depth.py` fail if an argument, a default, the model or its commit, the radius, a check level or a command line default changes, or if `settings.json` doesn't match the code. I checked that they really catch changes: setting `iterations=3`, the revision to `"main"`, `--max-side 640`, `FLAT_SPREAD = 0.04` or the radius divisor to 40 each made a test fail.
- After the lock, a change has to be a bug fix that comes with a test. It updates `FROZEN_SETTINGS` and `settings.json` in the same PR, and the team hears about it.

**Checked against main:** all 149 tests of main + this PR pass. Nikhil's `src/run_portrait_cp2.py` calls `predict_depth(rgb)` and `refine_depth(rgb, depth, method="bilateral", radius=4, iterations=1)`, which still works. That is a lighter refinement than the default (8-10 px, 2 passes), and it runs the model instead of reading `data/depth`, so for the final results it would be good if the portrait took its depth from `estimate_depth` like the other modules. Then every effect uses the same map.

## 3. Hard depth edge for the limitations section

**The hat brim, loose hair and white shirt against the pale, hazy sky** in `segmentation_1.jpg`. Figure: `docs/figures/depth_cp4/segmentation_1_limitation.png` (photo, raw, refined, where refinement moved the depth, and the quick depth >= 0.47 mask from both maps).

- **The model's raw depth is one smooth outline** around the head and hat. It doesn't follow fine structure: the sky between the loose hair strands comes out as near as the woman, and part of her left shoulder edge is cut off (0.25, while the rest of her is 0.65 to 0.78).
- **Refinement fixes some of that and breaks other parts.** It follows the photo's colors, so it pulls the shoulder edge (0.25 to 0.64) and many strands forward: 280 far pixels in this crop move forward by more than 0.1. But where the subject is close to the pale sky's color, it pushes the subject back instead: the thin tip of the left brim, notches at the top of the crown, a dotted crack along the lower edge of the brim, and the white shirt collar next to the sky (0.71 to 0.39). In all, 381 near pixels in the crop (5.6%) move back by more than 0.1.
- **So neither map gets this boundary right.** The quick mask keeps 96% of its area, but its outline gets ragged around the hair, and the brim tip drops out.
- **What it means for the other modules:** the portrait mask and blur will cut into or halo the hair, brim tip and collar here (Nikhil's GrabCut step may fix part of it), the parallax will tear the loose strands, and the hole filling will get thin holes along the hair.
- **Why it stays:** a real fix needs a proper hair matte (alpha matting) or a higher-resolution depth model, and both would be new features after the lock. It goes in the paper's limitations, with this figure.

**Final-figure candidates from depth** (for the team's numbered figure folder): `coffee_raw_vs_refined.png` (raw vs refined with the ordering checks) and `segmentation_1_limitation.png` (the limitation).

## Draft paragraphs for the paper

**Method (depth).** We estimate relative depth with Depth Anything V2 Small [Yang et al. 2024], a pretrained model we use without changes (the Apache-2.0 checkpoint, with the weights pinned to one commit). We run it on the photo and on its mirror image, average the two, resize the result back to the photo and stretch it to [0, 1] between its 2nd and 98th percentiles, with 1 = near. Two checks catch bad maps: a backwards check (sky and ground rules) that flips an inverted map, and a flat check that turns down the contrast for scenes with almost no depth or detail. Because the model works at about 518 px, its depth edges are soft and can sit a few pixels off the object, so we refine the map with a joint bilateral filter guided by the photo (radius = short side / 80, two passes). The model output for every evaluation photo is saved in the repository, so all modules use exactly the same depth.

**Results (depth).** On a portrait and a layered desk scene, both the raw and the refined depth put all 11 hand-picked near/far pairs in the right order, and refinement changes their depth gaps by at most 0.007. Refinement raises the edge alignment on the desk scene from 0.90 to 0.94, where the mug's soft edges snap to the photo, and leaves the already aligned portrait about the same (0.99 vs 0.98). Its main weakness is thin structure whose color is close to the background: around the cowboy hat and loose hair against a pale sky, it recovers some hair strands and a shoulder edge that the model cut off, but it pushes the brim tip and the shirt collar back toward the sky.
