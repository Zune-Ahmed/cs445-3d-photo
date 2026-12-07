# Depth at CP6: sign-off and paper material (Akshar)

Guide section 9.1 gives me three things for the final submission: the depth write-up for the paper, the raw/refined figures, and the model attribution and limitations. Section 9.4 is my final sign-off: "Depth model reproducible with credited weights; depth outputs verified". This covers all of it:

- **Sign-off:** section 1. The final `main` checked against the real-model run that made `data/depth`. The record is `docs/depth_signoff.json`.
- **Paper figure:** section 2, `docs/figures/depth_paper/depth_refinement.png`.
- **Paper text:** section 3, ready to paste into the paper.
- **Attribution:** section 4. The model entry in `LICENSES_AND_CREDITS.md` now names the pinned weights commit.
- **README:** section 5 is a depth part for the README.

Nothing in `src/` changes.

## 1. Final sign-off

The real model can't run on the machine I used for the final check (a 4-core Linux machine with no GPU and no internet, so no PyTorch and no model download). So the sign-off has two parts: the real-model run on Colab in CP3, which made `data/depth`, and a check of the final `main` (2026-11-30) showing that nothing since then changed the depth. The record is `docs/depth_signoff.json`.

### The real-model run (Colab, Nov 16)

The CP3 notebook ran Depth Anything V2 Small on a Colab CPU runtime (torch 2.14.1+cpu, no GPU). It loaded the weights with `revision=MODEL_REVISION`, so exactly the pinned commit `5426e4f0`. The files it wrote into `data/depth` are stamped 2026-11-17 because Colab's clock is in UTC.

| Photo | Model, photo + mirror | Same result twice | Saved depth vs the model |
|---|---|---|---|
| `can_closet.jpg` | 17.9 s (incl. loading the weights) | identical | 0.000007 apart |
| `coffee.jpg` | 7.1 s | identical | 0.000006 apart |
| `cup.jpg` | 9.2 s | identical | 0.000008 apart |
| `landscape.jpg` | 8.3 s | identical | 0.000006 apart |
| `person.jpg` | 9.7 s | identical | 0.000005 apart |
| `segmentation_1.jpg` | 9.7 s | identical | 0.000012 apart |
| `segmentation_2.jpg` | 10.1 s | identical | 0.000006 apart |

### The final main (2026-11-30)

| Check | Result |
|---|---|
| `data/depth` vs the files that run wrote | 7 of 7 `_raw16.png` files byte-identical; 7 of 7 `_raw.json` files differ only in `weights_commit`, which was filled in with the pinned commit after the run (`docs/depth_cp3.md`, section 3.6) |
| The code that runs the model and reads or writes `data/depth` (`MODEL_ID`, `MODEL_REVISION`, `USE_TTA`, `load_model`, `_forward_once`, `predict_raw_lowres`, `upsample_raw`, `predict_raw`, `get_raw`, `cache_paths`, `save_raw_cache`, `load_raw_cache`) | all unchanged since that run. The changes after it: the flat check's detail rule (CP3), the report fields and warning text, and the CP4 freeze record |
| Each photo vs its saved depth (960 px) | 7 of 7: the SHA-1 matches, the saved depth is used, the pinned commit is recorded, nothing is flipped and the contrast is full. The only warnings are the expected mirror warnings on `landscape.jpg` (18%) and `segmentation_2.jpg` (9%) |
| All tests | passed 189, failed 0, skipped 2 (the 2 skipped are the real-model tests, which need the model download) |
| The 2 real-model tests, fed the model's saved output | passed 2, failed 0, skipped 0: all 18 near/far pairs in the right order, and no photo flipped or flattened |
| Depth command line from `data/depth`, without torch | 7 photos written, near/far 18/18 |
| CP4 and CP5 depth figures remade from `data/depth` | 8 of 8 byte-identical |
| One-command pipeline (`python -m src.main`), with the saved depth standing in for the live model | coffee finished, 17-frame MP4; person finished, 17-frame MP4 |

**Signed off (guide 9.4):** the depth outputs on the final `main` are verified, and they are exactly what the real model made with the credited weights (Depth Anything V2 Small, Apache-2.0, pinned commit `5426e4f0`), with no change since then to the code that runs it.

**Not re-checked:** a brand-new install that downloads the model with this week's PyTorch and Transformers, since `requirements.txt` doesn't pin their versions. Running the 2 real-model tests on a clean install covers it (`RUN_DEPTH_MODEL_TESTS=1 python -m pytest tests/test_depth.py -k real_model`, which downloads the model), and that fits into Zunaid's clean run (his 9.4 item).

## 2. The paper figure

```
python scripts/depth_paper_figure.py
```

It writes `docs/figures/depth_paper/` in about 20 seconds (no torch needed, it reads `data/depth`):

- `depth_refinement.png`: four close-ups from the CP5 ablation, 6.5 in wide at 300 dpi (the text width with 1 in margins). Two show where refinement helps (the mug handle, pine branches against the sky) and two where it hurts (the hat brim and crown against a pale sky, a dark tree against a dark slope). Each one is photo / raw / refined, with the depth at its probe points written underneath.
- `depth_refinement_small.png`: only the pine branches and the hat, about half as tall, for when the paper is short on space.
- `depth_refinement.json`: every number in them. They are the same values as `docs/figures/depth_cp5/ablation.json`, and a test checks that.

The four panels are listed at the top of the script, and their close-ups and probe points come from `data/labels/depth_ablation.json`. The mug handle is zoomed in 1.5x, so the few-pixel shift of its edge is easier to see.

![paper figure](figures/depth_paper/depth_refinement.png)

## 3. Text for the paper

Each part says where it goes in the paper outline (guide 9.2). The citations are numbered [1] to [7] (list at the end of this section) and need renumbering when the paper is put together. Every number comes from `docs/depth_cp3.md` and `docs/depth_cp5.md`.

### Approach: depth estimation and refinement (section 2)

We estimate depth with Depth Anything V2 Small [1], a pretrained monocular network that we use without changes. It predicts relative inverse depth (bigger is closer, no metric scale) at about 518 px. We run it on the photo and its mirror image and average the two [6], resize the result to the photo (bicubic, clamped to each pixel's 3x3 low-resolution neighborhood so sharp edges do not ring), and stretch it to [0, 1] between its 2nd and 98th percentiles, with 1 = near. Two checks protect the later stages: a backwards check flips the map only when a ground rule (the bottom of a photo is usually nearer) and a sky rule (sky is far) both say it is inverted, and a flat check lowers the depth contrast for photos with almost no detail, where the model invents a slope. The model's depth edges are soft and can sit a few pixels off the object, so we refine the map with a joint bilateral filter guided by the photo [2, 3, 4]: each depth value becomes an average of nearby depths, weighted toward pixels of similar color, so depth edges move onto color edges (radius 1/80 of the short side, color sigma 0.1, two passes).

For the pipeline diagram, the depth box could read: Depth: Depth Anything V2 Small on the photo and its mirror → percentile normalization and checks → joint bilateral refinement guided by the photo → depth map (1 = near), shared by the portrait and parallax stages.

### Implementation details: depth (section 3)

The depth module (src/depth.py) uses Python, NumPy and OpenCV; PyTorch and Hugging Face Transformers only run the network. We use the Apache-2.0 checkpoint depth-anything/Depth-Anything-V2-Small-hf, with the weights pinned to commit 5426e4f0 (the Base and Large models are CC-BY-NC-4.0, so we did not use them). Only the network and its weights are external; the wrapper, normalization, checks, refinement (our own NumPy joint bilateral and guided filters), depth cache and tests are ours. The network's output for every evaluation photo is saved in the repository as a 16-bit PNG with the photo's SHA-1 hash, so all modules use the same depth (within 0.000012 of a fresh run) without PyTorch or a GPU. On a Colab CPU runtime, the network with mirror averaging takes 7 to 10 s per photo at our 960 px working size and refinement takes 19 to 35 s (3 to 8 s on a 4-core Linux machine, and 5 to 7 times faster at the pipeline's 640 px). The settings were frozen at the feature lock and are checked by 81 unit tests and 2 real-model tests.

### Results: depth refinement ablation (section 4)

We compared the raw depth (normalized, not refined) with the refined depth on four scenes: a portrait with a cowboy hat, a desk with layered objects, a landscape, and a person with a bird on his shoulder (Table X). Both maps put all 18 hand-picked near/far pairs in the right order, and refinement changed any pair's depth gap by at most 0.007, so the order of whole objects comes from the network. Refinement only changes a thin band along edges (0.1% to 1.9% of the pixels move by more than 0.1). Where an object and its background differ in color, it fixes edges that the network placed a few pixels off or drew as blobs (Figure X a, b): the wall seen through the mug handle goes from 0.43 to 0.13 and the sky between pine branches from 0.65 to 0.11. Where their colors match, it makes the depth worse (Figure X c, d): the cream hat brim and crown are pushed toward the pale sky (0.56 to 0.27 and 0.64 to 0.27), and a correct edge between a dark tree and a dark slope is smeared (0.85 to 0.66). An edge-alignment score [7] rises on the desk (0.90 to 0.94) and the landscape (0.90 to 0.96), but it is already 0.99 to 1.00 in five of our six close-ups, so we rely on the close-ups and probe points instead.

**Figure X.** Raw and refined depth (1 = near) in close-ups from three test photos. Rings mark probe points; the depth at each one (the median of a small patch) is listed below the panel. Green: refinement moves the depth toward what the photo shows. Red: it moves the depth away from it. (a, b) Where object and background differ in color, refinement moves the handle's misplaced edge onto the handle and carves the sky out from between the branches. (c, d) Where they match, it pushes the cream brim and crown toward the pale sky and smears a correct edge between a dark tree and a dark slope. Photo (d) is shown 3x brighter.

| Scene | Near/far right, raw | Near/far right, refined | Edge alignment, raw | Edge alignment, refined | Pixels changed by more than 0.1 |
|---|---|---|---|---|---|
| Portrait (hat, loose hair) | 5/5 | 5/5 | 0.99 | 0.98 | 0.35% |
| Desk (layered objects) | 6/6 | 6/6 | 0.90 | 0.94 | 0.10% |
| Landscape | 3/3 | 3/3 | 0.90 | 0.96 | 1.90% |
| Person with a bird | 4/4 | 4/4 | 0.80 | 0.77 | 0.30% |

**Table X (optional).** Raw vs refined depth on the four ablation scenes. Near/far: hand-picked point pairs in the right order. Edge alignment: the share of depth-edge strength within 2 px of a photo edge. The person photo scores lower in both maps mostly because of a blurry, out-of-focus arm in the front corner, which has no sharp photo edge to line up with.

### Limitations: depth (section 4, failure cases)

Our depth is relative, not metric, so all effects are 2.5D. Structures thinner than about 2 px at the network's resolution, such as single hair strands, are missing from its output, and refinement cannot bring them back. Refinement can only follow color edges, so same-colored boundaries stay wrong: the hat brim and crown against the pale sky (Figure X c), and the loose hair and white collar in the same photo. The portrait and parallax results also show errors at these edges. The network invents gentle slopes in blank regions such as a plain wall, and our mirror check flags where it is unsure (18% of the landscape and 9% of a crowded street change by more than 5% of the depth range when the photo is mirrored) but does not fix it. Thin, same-colored boundaries would need alpha matting or a higher-resolution depth model.

### Challenge and innovation: depth (section 5)

The depth network is pretrained and is not our contribution, and joint bilateral filtering is a known technique [3, 4]. Our depth work was making a monocular model dependable inside a photo pipeline and measuring when edge-aware refinement helps. Stress tests with the real model shaped the design. The network invented a slope, or an oval blob, even for a blank gray image, so our first flat check (based on the spread of the depth) never fired, and we added a rule based on the photo's detail. When we inverted the output on purpose, the backwards check turned it back where both direction rules apply and only warned elsewhere, and upside-down photos were flagged instead of flipped. On real photos, a guided filter [5] was over 10 times faster but copied hair and rock texture into the depth, and twice our radius erased more of the thin parts, such as the bird's feathers. The ablation reports where refinement helps and where it hurts, not just an average score.

### Contributions and attribution: depth (section 6)

Akshar Patel: depth estimation (src/depth.py), including the network wrapper, normalization, the backwards, flat and mirror checks, edge-aware refinement, the shared depth cache (data/depth) and the depth command line; 81 depth unit tests and 2 real-model tests; the depth comparison, ablation and paper-figure scripts and figures; and the final depth check from a clean copy of the repository.

Outside sources for depth: Depth Anything V2 Small [1], pretrained weights used for inference only (Hugging Face checkpoint depth-anything/Depth-Anything-V2-Small-hf, commit 5426e4f0, Apache-2.0), run with PyTorch and Hugging Face Transformers. The four ablation photos are from Unsplash (Unsplash License).

### Short version (if the paper is over the page limit)

This replaces the approach, results and limitations parts above. Use it with `depth_refinement_small.png`.

We estimate relative depth with the pretrained Depth Anything V2 Small model [1] (Apache-2.0, weights pinned to one commit, used without changes), averaged over the photo and its mirror image, resized to the photo and normalized to [0, 1] (1 = near) between its 2nd and 98th percentiles. Checks flip an inverted map (only when a ground rule and a sky rule agree) and flatten photos with almost no detail, where the model invents a slope. Because the model's edges are soft and can sit a few pixels off, we refine the map with our own joint bilateral filter guided by the photo [3, 4]. The model output for every test photo is saved in the repository, so all modules use identical depth without a GPU.

On four scenes, the raw and refined maps put all 18 hand-picked near/far pairs in the right order, and refinement changes only a thin band along edges. It fixes misplaced or blobby edges where the object and background differ in color (the wall seen through a mug handle goes from 0.43 to 0.13, the sky between pine branches from 0.65 to 0.11), but it hurts where they match: a cream hat brim against a pale sky is pushed back from 0.56 to 0.27 (Figure X). Thin, same-colored structures such as hair remain our main depth limitation; fixing them would need alpha matting or a higher-resolution model.

**Figure X** (small version). Raw and refined depth (1 = near) in two close-ups. (a) Where the pine branches differ in color from the sky, refinement carves the sky out from between them (0.65 to 0.11 at the ring). (b) Where the cream hat matches the pale sky, it pushes the brim and crown back toward the sky (0.56 to 0.27 and 0.64 to 0.27).

### References

- [1] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao. Depth Anything V2. In Advances in Neural Information Processing Systems (NeurIPS), 2024. arXiv:2406.09414.
- [2] C. Tomasi and R. Manduchi. Bilateral filtering for gray and color images. In Proc. IEEE International Conference on Computer Vision (ICCV), pages 839-846, 1998.
- [3] G. Petschnigg, R. Szeliski, M. Agrawala, M. Cohen, H. Hoppe, and K. Toyama. Digital photography with flash and no-flash image pairs. ACM Transactions on Graphics (SIGGRAPH), 23(3):664-672, 2004.
- [4] J. Kopf, M. F. Cohen, D. Lischinski, and M. Uyttendaele. Joint bilateral upsampling. ACM Transactions on Graphics (SIGGRAPH), 26(3):96, 2007.
- [5] K. He, J. Sun, and X. Tang. Guided image filtering. In Proc. European Conference on Computer Vision (ECCV), pages 1-14, 2010.
- [6] C. Godard, O. Mac Aodha, and G. J. Brostow. Unsupervised monocular depth estimation with left-right consistency. In Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 270-279, 2017.
- [7] J. Canny. A computational approach to edge detection. IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6):679-698, 1986.

## 4. Attribution

- **Model:** Depth Anything V2 Small [1], pretrained weights used for inference only, with no training or fine-tuning. Hugging Face checkpoint `depth-anything/Depth-Anything-V2-Small-hf`, weights commit `5426e4f0f36572d16453bbda7a8389317b1bef99`, Apache-2.0 (the Small model only; Base and Large are CC-BY-NC-4.0, so we don't use them).
- **Where it is recorded:** the Pretrained Models entry in `LICENSES_AND_CREDITS.md` (updated in this PR), `MODEL_REVISION` and `FROZEN_SETTINGS` in `src/depth.py`, and `weights_commit` in every depth report and in `data/depth/<photo>_raw.json`.
- **What is ours:** everything else in the depth part: `src/depth.py`, `tests/test_depth.py`, `scripts/depth_compare.py`, `scripts/depth_ablation.py`, `scripts/depth_paper_figure.py` and the labels in `data/labels/`. The saved depth in `data/depth` is the model's output, made and stored by our code. The joint bilateral and guided filters are our own NumPy versions of published methods [2-5].
- **Photos in the depth figures:** `segmentation_1.jpg`, `coffee.jpg`, `landscape.jpg` and `person.jpg`, all from Unsplash and already credited in `LICENSES_AND_CREDITS.md`.
- **Still missing (not mine to fill in):** `can_closet.jpg` and `cup.jpg` are in `data/input` and `data/depth` but have no credit rows yet. Whoever took them should add one, for example "own photo, taken by (name), used with permission".

## 5. Depth part for the README

Zunaid, this is for the README (guide 9.3, item 6). Use whatever fits:

````markdown
### Depth model

- `pip install -r requirements.txt` also installs PyTorch and Hugging Face Transformers for the depth model, Depth Anything V2 Small. Its weights (about 100 MB) download from Hugging Face on the first run, into `~/.cache/huggingface`, pinned to commit `5426e4f0` (`MODEL_REVISION` in `src/depth.py`).
- No GPU needed. On a CPU the model takes about 7 to 10 s per photo (it also runs on the mirrored photo). It uses a CUDA GPU when there is one, and `CS445_DEPTH_DEVICE=cpu`, `cuda` or `mps` forces a device.
- The model output for the evaluation photos is saved in `data/depth`. Code that calls `estimate_depth(rgb, photo_path, cache_dir="data/depth")` uses it and works without torch.
- Depth only: `python -m src.depth --input data/input/coffee.jpg --cache-dir data/depth` writes `outputs/depth/coffee/`. `depth.png` is the refined depth (near = white), and `depth_meta.json` records the model, the weights commit and every setting. Details: `docs/depth_notes.md`.
- Limitations: the depth is relative, not in meters, and thin edges that are the same color as the background (hair or a hat brim against a pale sky) come out wrong. See `docs/depth_cp5.md`.
- Credit: Depth Anything V2 (Yang et al., NeurIPS 2024), Apache-2.0, used without changes. See `LICENSES_AND_CREDITS.md`.
````

## 6. Final depth limitations

These are in the paper text above. Where each one is shown:

- **Relative depth only, not meters:** every effect is 2.5D (`docs/depth_notes.md`).
- **Thin, same-colored boundaries:** hair, the hat brim and the white collar against a pale sky, and a dark tree against a dark slope. Refinement pushes them toward the background (`docs/depth_cp4.md` section 3, `docs/depth_cp5.md`, panels (c) and (d) of the paper figure).
- **Made-up slopes in blank regions inside a photo,** like the wall behind the cup (`docs/depth_cp3.md` section 3.3).
- **Unsure parts:** the mirror check flags 18% of the landscape and 9% of the crowded street, but doesn't fix them (`docs/depth_cp3.md` section 3.4).
- **GPU vs CPU:** every real run so far was on a CPU, so a GPU might give slightly different depth than `data/depth`.
