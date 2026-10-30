---
title: "CS 445 Final Project - 3D Photo & Portrait Mode"
subtitle: "Team Implementation Guide | Four-Member Project | Fall 2026"
author: "Team: Zunaid Ahmed, Akshar, Nikhil, Alexander"
date: "October 29, 2026"
geometry: margin=0.76in
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
header-includes:
 - \usepackage{fancyhdr}
 - \pagestyle{fancy}
 - \fancyhead[L]{CS 445 | Final Project}
 - \fancyhead[R]{3D Photo and Portrait Mode}
 - \fancyfoot[C]{\thepage}
 - \setlength{\headheight}{14pt}
---

# CS 445 Final Project: 3D Photo and Portrait Mode from One Image

**Project type:** Computational photography / single-view 2.5D rendering  
**Team:** Zunaid Ahmed, Akshar, Nikhil, Alexander  
**Proposal due:** **Friday, October 30, 2026**  
**Final due:** **Sunday, December 13, 2026 (no late submissions)**  
**Internal completion and submission-ready deadline:** **Saturday, December 5, 2026**  
**Feature lock:** **Friday, November 20** | **Release candidate:** **Thursday, December 3**  
**Planning budget:** around **15-20 hours of actual work per person**; this is a team plan, **not** an official assignment handout. The team aims to finish by **Dec 5**, eight days before the course deadline.

## Project overview

Build a small computational-photography program that takes **one regular photograph** and produces two outputs: (1) a **portrait-mode image** with depth-dependent background blur, and (2) a **short 2.5D parallax animation** in which a virtual camera shifts and nearer objects move more than distant ones. The program predicts a *relative* depth map with a pretrained model, then uses team-written image-processing and rendering code for depth cleanup, segmentation, blur, warping, disocclusion handling, and export.

**Central question:** How convincingly can we turn one flat image into a depth-aware photo and simulated camera movement, and what improvement do edge refinement and hole filling make over simple baselines?

**Core deliverables (must work):** One runnable command/pipeline for an input JPG/PNG; a saved depth map; a depth-aware portrait image; a 3-second parallax MP4/GIF; comparisons against simpler baselines; a reproducible repository and a short paper.

**Stretch work (only if the Nov 20 feature lock is met early):** interactive focus control, faster video rendering or higher-resolution output. No custom training, live GUI, or other late features after Nov 20.

**Important conceptual limit:** A monocular depth network predicts relative scene structure, not guaranteed metric distances. The result is a **2.5D photo effect**, not a true multiview 3D reconstruction. New background surfaces hidden in the original photo must be estimated; they cannot be perfectly recovered.

## 0. Before you start

### 0.1 Official constraints and grading

The Fall 2026 CS445 final-project description says:

- **Four-person teams are allowed**, but each person must write implementation code, not just report/design work. The expected scope is about **15-20 hours per person** and should be substantial for four people.
- Proposal: about **half a page**, covering motivation, milestones, evaluation, resources, and individual contributions. The **proposal rubric totals 20 points**.
- Final submission: a **2-4 page short paper**, optionally an additional page for references/figures, in **11- or 12-point Times New Roman**; **ZIP with code and a README**; **link to data**. A results video link is optional.
- Final rubric: **paper 30 points** and **implementation 70 points**, of which **20 points** are for challenge/innovation. External code/models/data must be attributed and original work clearly delineated.

The exact handout and schedule links appear in Section 11. The final paper requirements above are **for the actual course submission**, not the length of this internal guide.

### 0.2 Scope decisions made now

| Decision | Team default | Reason |
|:--|:--|:--|
| Input | 1 RGB image, JPG/PNG | Controlled, reproducible |
| Prototype image size | 640 x 360 or 640 x 480 | Faster iteration |
| Final demo output | 720p if practical | Good quality, manageable cost |
| Depth model | Depth Anything V2 **Small**, pretrained | Strong lightweight starting point; Apache-2.0 for Small |
| Image ops | Python, NumPy, OpenCV, PyTorch | Familiar course tools |
| Animation | 3 seconds, 24 fps, gentle side-to-side motion | Enough to show parallax without huge holes |
| Minimum dataset | 6 photos, at least 2 portrait + 2 layered scenes + 2 challenging cases | Meaningful evaluation |
| Training | None | Time belongs in original rendering and evaluation |

The pretrained model is **a dependency, not our novel contribution**. The team's work is the image-processing pipeline and experiments built around it.

### 0.3 Team ownership

| Member | Main technical ownership | Secondary responsibility | Target time |
|:--|:--|:--|:--|
| **Akshar** | Depth estimation wrapper, normalization, edge-aware depth refinement | Depth evaluation and depth comparisons | 18 h |
| **Nikhil** | Foreground/subject mask, depth-aware bokeh/portrait rendering | Portrait tests and halo reduction | 18 h |
| **Zunaid** | 2.5D geometry, camera motion, depth-layer warping and occlusion ordering | Interface contracts and core integration | 19 h |
| **Alexander** | Disocclusion detection, hole filling, background reconstruction | Video export and quality evaluation | 19 h |

**Everyone** contributes code, tests, example outputs, and a short write-up of their work. Names/roles are an initial assignment to approve at the first meeting; swap by agreement if someone's interests differ.

### 0.4 Shared interface contract (agree before coding)

All functions operate on the same input image resolution unless noted.

| Name | Shape/type | Convention |
|:--|:--|:--|
| `rgb` | `(H, W, 3)` `uint8` | RGB channel order, values 0-255 |
| `depth` | `(H, W)` `float32` | normalized 0-1; **1 = near, 0 = far** |
| `alpha` | `(H, W)` `float32` | 1 = subject/foreground, 0 = background |
| `hole_mask` | `(H, W)` `bool` | True = missing target pixel after warping |
| `focus_xy` | `(x, y)` | image coordinates: x = column, y = row |
| `frames` | list of RGB `uint8` arrays | same W/H for all frames |

Depth model output direction must be **checked on test images**, not assumed. Normalize once and document near/far conventions in code. Never mix OpenCV's BGR with RGB without converting. All processing can use float arrays internally, but file/CLI outputs follow the table.

### 0.5 Planned functions (interfaces, not starter code)

| Module | Main interface | Owned by |
|:--|:--|:--|
| `depth.py` | `predict_depth(rgb) -> depth` and `refine_depth(rgb, depth) -> depth` | Akshar |
| `portrait.py` | `make_subject_alpha(rgb, depth, focus_xy) -> alpha`; `render_portrait(rgb, depth, focus_xy, strength) -> rgb` | Nikhil |
| `parallax.py` | `render_parallax_frame(rgb, depth, alpha, shift) -> (rgb, hole_mask)` | Zunaid |
| `inpaint.py` | `fill_holes(warped_rgb, hole_mask, background_rgb) -> rgb` | Alexander |
| `video.py` | `export_animation(frames, output_path, fps)` | Alexander |
| `main.py` | `run_pipeline(image_path, settings)`; writes all outputs | Shared integration; Zunaid merges |

For early checkpoints, functions may return **dummy/test outputs** with the right dimensions. This is deliberate: it lets every member test separately while other modules are being written.

### 0.6 Suggested repository

```text
cs445-3d-photo/
  README.md
  requirements.txt
  LICENSES_AND_CREDITS.md
  config.json
  src/
    __init__.py
    depth.py            # Akshar
    portrait.py         # Nikhil
    parallax.py         # Zunaid
    inpaint.py          # Alexander
    video.py            # Alexander
    main.py             # shared entry point
    io_utils.py
  tests/
    test_depth.py
    test_portrait.py
    test_parallax.py
    test_inpaint.py
    test_pipeline.py
  data/
    input/              # six approved test photographs
    labels/             # optional simple hand masks/near-far points
  outputs/
    depth/
    portrait/
    video/
    comparisons/
  docs/
    proposal.pdf
    figures/
    experiments.md
    contributions.md
    final_paper.pdf
```

Store downloaded model weights outside Git (or use a scripted download). Use a `.gitignore` for large checkpoints, videos, caches, and environments. Use branches named `akshar-depth`, `nikhil-portrait`, `zunaid-parallax`, `alexander-inpaint` and merge tested pull requests into `main`.

### 0.7 Definition of done for every task

A task is done only when its owner supplies **(1) working function/module, (2) at least one test, (3) a sample output, (4) short notes on a failure/limitation, and (5) a merged commit**. A notebook screenshot by itself does not count.

---

\newpage

## 1. Checkpoint map and accelerated project calendar

**Team completion target: Saturday, December 5, 2026.** This is an **internal** deadline. The official course deadline remains **Sunday, December 13, 2026**. Complete the implementation and most experiments **before fall break**; Dec 1-5 is reserved for reproducibility, final figures, writing, and final checks. This accounts for **CS445 Project 5 due Dec 2**.

| Checkpoint | Internal deadline | Result that must exist |
|:--|:--|:--|
| **CP0 - Proposal & setup** | **Oct 30 (Fri)** | Submit proposal; repository, roles and shared interfaces |
| **CP1 - Independent modules** | **Nov 5 (Thu)** | Real depth maps, subject mask/blur baseline, synthetic warp, basic hole fill |
| **CP2 - Working individual effects** | **Nov 12 (Thu)** | Depth-aware portrait results, real parallax frames, repaired-background demo |
| **CP3 - End-to-end integration** | **Nov 18 (Wed)** | New image -> depth + portrait + playable parallax video |
| **CP4 - Feature lock & first comparisons** | **Nov 20 (Fri)** | Stable code, initial ablations on 2 scenes, frozen features, draft figures |
| **Fall break / contingency** | **Nov 21-29** | No required new features; use only if blocked or for light writing |
| **CP5 - Final results & paper draft** | **Dec 3 (Thu)** | Six-image evaluation, all ablations, final figures, near-final paper and README |
| **CP6 - Project complete** | **Dec 5 (Sat)** | Final tests, frozen Git commit, ZIP, paper PDF, data link, playable demo |
| **Official university deadline** | **Dec 13 (Sun)** | Final course deadline - not the team's working deadline |

**Hard gates:** If a component fails CP1, its owner supplies an agreed dummy output so others keep working. By **Nov 18** there must be a complete working pipeline, even with imperfect visuals. After **Nov 20**, no new algorithms or GUI features; fixes must be tied to an existing test or clearly visible artifact. Submit early on **Dec 5** if the portal is open; otherwise hold the completed package unchanged until submission is available.

**Workload plan:** budget about **6-7 h/person through CP2**, **5-6 h/person for CP3-CP4**, and **4-6 h/person for CP5-CP6**. Members record their real contribution, not just their assigned task.

---

## 2. Checkpoint 0 - Proposal, repository and test plan (Oct 29-30)

**Goal:** Agree on a narrow first version and submit a credible half-page proposal tomorrow. Do not spend proposal day implementing a complex algorithm.

### 2.1 Tasks to be done

**Akshar - depth preparation**
1. Verify that Depth Anything V2 Small can run in the chosen environment (local CUDA GPU or CPU fallback).
2. Identify the exact model repository/version and licensing; record installation and weight download in README.
3. Provide one depth-map example or model sample; no refinement required yet.

**Nikhil - portrait preparation**
1. Choose two portrait/foreground images with visibly separated backgrounds.
2. Decide how to initialize an alpha mask: simple depth threshold and/or user-selected rectangle + GrabCut.
3. Define what the portrait baseline will look like (e.g. fixed-radius background Gaussian blur).

**Zunaid - geometry and integration**
1. Create Git repo skeleton and record the common data conventions of Section 0.4.
2. Make a one-image end-to-end diagram with expected module inputs and outputs.
3. Draft project milestones, team contribution breakdown, and proposal skeleton.

**Alexander - hole filling and evaluation preparation**
1. Choose two photos containing obvious occlusions (person, tree, railing or object in foreground).
2. Define a simple missing-pixel mask format and baseline OpenCV inpainting comparison.
3. Create evaluation sheet: image name, scene type, output type, artifacts, runtime, and notes.

### 2.2 Group deliverables

- **Proposal PDF (about half a page)** with project motivation, roles, milestones, evaluation, resources.
- Working Git repository, README, initial `requirements.txt`, agreed interface table.
- Six candidate photos gathered or assigned (with origin and allowed use recorded).
- Meeting decision: core deliverables first; animation background repair is the main risk.

**CP0 acceptance:** All four members agree on scope and ownership; the PDF is submitted before the course deadline; repo can be cloned by all four.

---

## 3. Checkpoint 1 - Independent working modules (due Nov 5)

**Goal:** Each member delivers one independently testable building block with an image output. Do not wait for one another's final implementations.

### 3.1 Akshar - relative depth estimation

1. Load the pretrained **Depth Anything V2 Small** model using a documented, repeatable version.
2. Implement `predict_depth(rgb)` and verify output shape and no NaNs/infinities.
3. Convert model predictions to the shared **near = 1 / far = 0** convention. Confirm direction with a known foreground/background example.
4. Produce `depth_raw.png` and `depth_normalized.png` on three images (portrait, objects, landscape).
5. Add a basic `refine_depth` baseline (e.g. bilateral smoothing without washing out object boundaries).

**Tests:** output `(H,W)` float32; range `[0,1]`; same resolution as input; near object ordered ahead of far background on hand-chosen sample points.

### 3.2 Nikhil - subject mask and portrait baseline

1. Implement a simple subject mask: focus-point depth threshold and an optional GrabCut foreground mask, without depending on Akshar's final depth file.
2. Generate a synthetic circular mask for unit tests and a real subject mask on two sample portraits.
3. Produce baseline `portrait_baseline.png` using ordinary Gaussian background blur and a binary subject cutout.
4. Save the alpha mask as a viewable grayscale PNG.

**Tests:** alpha shape `(H,W)` and range `[0,1]`; selected subject stays mostly unblurred; background visibly blurred; transparent edge convention correct.

### 3.3 Zunaid - basic parallax transform

1. Create an artificial two-plane scene (near square, far background) with a hand-made depth map.
2. Implement a small horizontal virtual-camera shift. Near pixels must move **more** than far pixels.
3. Implement depth-ordering/z-buffer logic or a layered compositing equivalent so the background does not draw over the foreground.
4. Mark missing output pixels in `hole_mask` instead of silently painting them black.
5. Save images for negative, zero, and positive shifts.

**Tests:** zero shift reproduces input (or differs only at documented boundaries); near layer has greater movement; no flipped image axes or swapped RGB channels.

### 3.4 Alexander - missing-pixel filling baseline

1. Implement detection of holes produced by the warp as a boolean mask.
2. Compare two fill strategies: simple nearby color propagation and `cv2.inpaint` as a baseline.
3. Make a **team-written** hole-mask expansion/cleanup step so the baseline does not just paint isolated dark pixels.
4. Save `holes_before.png`, `holes_mask.png`, `holes_after.png`, and a comparison sheet.

**Tests:** pixels outside the hole mask remain unchanged; output has no undefined pixels; a synthetic 10-30 px gap is filled without changing the rest of the image.

### 3.5 Checkpoint 1 submission package

| Member | Files / evidence |
|:--|:--|
| Akshar | `src/depth.py`, `tests/test_depth.py`, 3 depth maps |
| Nikhil | `src/portrait.py`, `tests/test_portrait.py`, 2 masks + baseline images |
| Zunaid | `src/parallax.py`, `tests/test_parallax.py`, synthetic warps + holes |
| Alexander | `src/inpaint.py`, `tests/test_inpaint.py`, before/after fills |

**CP1 acceptance:** Each module executes in isolation, outputs conform to the shared interface, and the repo has no merge conflicts.

---

## 4. Checkpoint 2 - Make the effects look like real photography (due Nov 12)

**Goal:** Improve the individual components and produce convincing first examples. Do not aim for a perfect animation yet.

### 4.1 Akshar - depth refinement

1. Compare raw model depth with bilateral/edge-aware refinement near faces, shoulders, trees, and sky boundaries.
2. Refine normalization so a scene with a narrow depth range still produces visible effects without clipping everything.
3. Allow one optional near/far calibration pair or percentile normalization for unstable photos.
4. Write visual examples explaining when refinement improves the mask and when it creates flat patches.

**Deliverable:** `depth_comparison.png` for at least three photos, plus documented normalization settings.

### 4.2 Nikhil - actual depth-aware portrait rendering

1. Choose a focus point or subject depth band.
2. Make blur radius increase gradually with difference from the chosen focus depth (not a single uniform background radius).
3. Prevent foreground bleeding/halos by compositing separately blurred background and crisp foreground with a soft alpha boundary.
4. Compare standard Gaussian background blur with depth-aware blur and note the difference.
5. Produce results at low/medium/high blur strength.

**Deliverable:** 2 portrait images, each with raw / baseline / depth-aware comparisons, and a short artifact analysis.

### 4.3 Zunaid - real-image parallax frames

1. Replace synthetic depth with Akshar's model depth; use the near/far convention exactly.
2. Warp at least 3-5 real images using a small virtual camera motion; keep displacement conservative.
3. Use layered ordering to handle near and far pixels correctly. Save intermediate layers and hole maps.
4. Build a tiny set of camera positions that reverses smoothly to avoid abrupt jumps at animation ends.
5. Feed hole masks into Alexander's module, even if the filling is not yet ideal.

**Deliverable:** a clean set of `frame_000.png` style frames from one real input and a movement sanity test.

### 4.4 Alexander - occlusion-aware inpainting and video export

1. Distinguish holes in the **background revealed behind foreground subjects** from invalid pixels around the outside frame.
2. Implement a background-first filling strategy (inpaint background before placing foreground) and compare it with filling only after the warp.
3. Use OpenCV inpainting as a **reference baseline**, but contribute original logic for mask construction, neighborhood propagation/layer fill, or a depth-guided choice of fill region.
4. Implement saving a sequence of RGB frames into an MP4 (or GIF fallback) with consistent dimensions and frame rate.
5. Test for black holes, frame ordering, and duplicate/skipped frames.

**Deliverable:** `inpaint_comparison.png` and a short playable test animation.

**CP2 acceptance:** Portrait blur works on a real portrait, multi-frame parallax exists, and hole filling reduces at least one visible artifact. Each member has testable visual results.

---

## 5. Checkpoint 3 - First fully integrated demo (due Nov 18)

**Goal:** One shared command runs the whole pipeline on a new image. This checkpoint is mandatory before any extra features.

### 5.1 Core pipeline

```text
Input photograph
     |
     +--> Depth Anything V2 Small --> Normalize --> Refine depth ------+
     |                                                               |
     +--> Subject segmentation --> Alpha mask ---------------------+   |
     |                                                           |   |
     +--> Depth-aware blur + foreground composite --> portrait.jpg  |
     |                                                               |
     +--> Layered depth warp --> hole mask --> fill disocclusions --> frames
                                                                     |
                                                            MP4 / GIF export
```

### 5.2 Integration tasks

**Akshar:** handle images where raw depth is inverted, flattened, or contains unstable boundaries; add clear input/output checks and CPU fallback. Deliver consistent depth maps for the team's fixed evaluation dataset.

**Nikhil:** finish focus control and alpha compositing; confirm no strange color fringe around the foreground; add baseline comparisons.

**Zunaid:** own `main.py` pipeline wiring, ensure consistent shapes/channels, expose camera-shift strength and a default motion path; integrate all modules through a clean CLI.

**Alexander:** connect disocclusion filling to warped frames, integrate `video.py`, and add automated output checks plus a reproducible test log.

### 5.3 Minimum working command behavior

The completed program should conceptually support an input such as `python -m src.main --input data/input/photo01.jpg --out outputs/photo01` (the team may choose another CLI). It should save:

- `depth.png` - predicted and normalized depth visualization;
- `alpha.png` - selected subject mask;
- `portrait.png` - background blurred with subject preserved;
- `parallax.mp4` - short side-to-side motion;
- `comparison.png` - original, depth, portrait, and still frames;
- `metadata.json` - input file, settings, model checkpoint, runtime.

### 5.4 Required end-to-end tests

1. One portrait with a clearly separated person and background.
2. One object with obvious foreground occlusion (plant, sculpture, chair, etc.).
3. One landscape with mostly distant surfaces - verify that effect does not become exaggerated.
4. All frames have identical dimensions and no NaNs or shape mismatches.
5. Another teammate can clone, install, and run the pipeline from README alone.

**CP3 acceptance:** At least **one new photograph** successfully produces **both a portrait image and a playable short animation** through the integrated pipeline. This is the earliest point at which the project could be submitted as a basic working system.

---

## 6. Fall break and contingency buffer (Nov 21-29)

The **minimum working demo and feature lock must already exist by Nov 20**, before this buffer. This period is not needed to meet a new functionality requirement.

**Do not plan major features here.** Only critical bug fixes, small refactors, or documentation work. If the team is behind, use the following rescue priorities:

1. Depth model load / predict must work.
2. Portrait output must exist (a depth-aware photo is the easiest polished deliverable).
3. Parallax must generate multiple ordered frames, even with modest shifts.
4. Hole filling should reduce artifacts; if it fails on hard cases, document those cases.
5. Do not add a GUI, diffusion model, full 3D mesh, or extensive training as a last-minute detour.

---

## 7. Checkpoint 4 - Feature lock and first experiments (due Nov 20)

**Goal:** Finish the coding-heavy work **before fall break**. The demo from CP3 must work reliably on two photographs, with enough comparative evidence to write a useful report. After this checkpoint, the team should improve existing code, not add new features.

### 7.1 Akshar - depth comparison and freeze

- Test raw and refined depth on one portrait and one layered-object photo. Capture a labeled comparison and near/far ordering checks.
- Freeze the `predict_depth`/`refine_depth` interfaces; record model checkpoint and settings.
- Identify one difficult depth edge that remains for the limitations section.

### 7.2 Nikhil - portrait comparison and freeze

- Compare uniform Gaussian background blur against depth-aware blur at two strengths.
- Inspect hair/shoulder boundaries; apply the smallest necessary alpha/halo fix.
- Save final mask and portrait output for at least one showcase image.

### 7.3 Zunaid - parallax comparison and freeze

- Compare flat translation, two-plane motion and depth-layered motion on the same image.
- Confirm near surfaces move more than far surfaces; save 3-5 representative frames and a short video.
- Lock CLI arguments and module interfaces; merge the team's stable branches into `main`.

### 7.4 Alexander - hole repair comparison and freeze

- Compare no filling, OpenCV baseline and team-written repair on one occlusion-heavy photograph.
- Verify filled frames have no unexplained black patches and the MP4 plays correctly.
- Save before/after holes, failure notes and missing-pixel statistics.

### 7.5 CP4 handoff package

- A **working end-to-end demo on two different photos**, including one portrait and one layered/occlusion-heavy scene.
- First comparison figures for each member's method and a shared folder of numbered final-figure candidates.
- A paper outline and attribution checklist, with each member assigned one short method/results paragraph.
- A `feature-lock` Git tag. Anything not working now is documented as a limitation or removed from the final scope.

**CP4 acceptance:** Two scenes run from a fresh checkout; depth, portrait, and playable video exist; core comparisons are captured; no late feature development is required.

---

## 8. Checkpoint 5 - Full evaluation and release candidate (due Dec 3)

**Goal:** Complete the final measurements and nearly all writing. Dec 4-5 is for verification and packaging, **not** major debugging. Since **CS445 Project 5 is due Dec 2**, the best plan is to collect most inputs/figures before the November break and use Dec 3 for final reviews.

### 8.1 Akshar - depth ablation

Compare **raw depth vs. refined depth** on at least three scenes. Include edge details, sample near/far values, and examples where refinement helps or hurts. Provide one figure with labeled before/after maps.

### 8.2 Nikhil - portrait blur ablation

Compare **uniform background Gaussian blur vs. depth-aware blur** with at least two blur strengths on two portraits. Look at hair, shoulders, glasses, and near background. Make a zoomed-in crop showing halo improvement or failure.

### 8.3 Zunaid - motion/parallax ablation

Compare **simple flat translation**, **two-layer foreground/background parallax**, and **the refined depth-layer approach** on the same photo. Measure near-vs-far motion difference at selected points. Provide 3-5 representative frames for the paper.

### 8.4 Alexander - inpainting ablation

Compare **no filling**, **basic OpenCV inpainting**, and **team hole-filling/background reconstruction** on at least two occlusion-heavy scenes. Report missing-pixel fraction before/after filling and include zoomed crops with honest failure cases.

### 8.5 Common evaluation set

Select at least **6 input photos**:

| Scene | Why it is included | Main checks |
|:--|:--|:--|
| Portrait A | Person close to camera | Foreground boundary, halo |
| Portrait B | Hair/shoulder details | Mask detail and foreground sharpness |
| Object A | Foreground object, deep background | Occlusion and parallax |
| Object B | Multiple depth layers | Layer ordering |
| Landscape | Gradual depth | Stable low-parallax background |
| Challenging scene | Thin branches, transparent objects, or large occlusion | Failure analysis |

Whenever possible, use team-owned photos; if downloaded, keep photographer/source and license recorded. Never quietly remove difficult failures from the dataset.

### 8.6 Evaluation measurements (team targets, not course grading rules)

| Metric | How to assess | Suggested acceptance target |
|:--|:--|:--|
| Correct depth order | Hand-pick 10 near/far point pairs across scenes | At least 8 ordered sensibly |
| Subject mask | Compare three masks against quick manual annotations | Foreground IoU ~0.75 or better on simple scenes |
| Parallax | Compare movement at selected near/far points | Foreground shift at least 1.5x far shift on layered scene |
| Hole filling | Count remaining invalid pixels within valid output viewport | Under 2% on chosen showcase images |
| Animation | Inspect a 3-second / 24fps playback | No skipped frames, severe flicker, black gaps |
| Reproducibility | Clean environment, README command | Two teammates reproduce outputs |
| Portrait visual quality | Blind side-by-side ratings from teammates | Depth-aware preferable to baseline on 2 portrait scenes |

These are **internal target metrics**, not promises of accuracy. For a failed metric, show the failure and explain why. Runtime and hardware should be recorded for at least three images.

**CP5 acceptance:** Run the final pipeline on all 6 scenes, complete all ablation tables/figures, record failures honestly, and have the paper at approximately 90% completion. No unmerged feature branches or unknown output file paths remain.

### 8.7 Team deliverables due Dec 3

| Member | Required artifact | Reviewer |
|:--|:--|:--|
| **Akshar** | Raw/refined depth figure, model configuration, 3-scene depth analysis | Nikhil |
| **Nikhil** | Portrait baseline vs depth-aware comparison, mask/halo crop, 2-scene analysis | Akshar |
| **Zunaid** | Flat/two-plane/depth-layered comparisons, motion measures, stable CLI/README | Alexander |
| **Alexander** | Inpainting comparison, remaining-hole table, final MP4 and validation log | Zunaid |

Every reviewer tests the other member's module from the documented command. Differences in image resolution, dtype, and RGB/BGR order must be corrected before Dec 4.

---

## 9. Checkpoint 6 - Final report, tests and project complete (due Dec 5)

**Goal:** Finish **everything** by Saturday, Dec 5. The repository, PDF, ZIP, example outputs, and external data link must be validated. Do not rely on Dec 6-13 for ordinary team work.

### 9.1 Everyone's final responsibility

| Member | Required contribution to final submission |
|:--|:--|
| **Akshar** | Depth pipeline write-up; raw/refined figures; model attribution and limitations |
| **Nikhil** | Portrait/mask/bokeh write-up; portrait comparisons and crop figures |
| **Zunaid** | Parallax geometry explanation; integrated system diagram; reproducible run commands; merge/freeze |
| **Alexander** | Inpainting + export write-up; artifact comparisons; evaluation table; demo video compilation |

Each member writes approximately 1-2 paragraphs for the paper and contributes labeled figures; one editor may combine and shorten the paper to fit the course page limit. The authors should review their own contributions before final submission.

### 9.2 Final paper outline (follow the actual course requirements)

**Use 11- or 12-point Times New Roman. Write 2-4 pages**, with at most one extra page for figures/references if needed.

1. **Motivation / impact:** Why single-image depth-aware photography is useful.
2. **Approach:** Depth prediction, normalization/refinement, subject mask, portrait rendering, parallax, hole filling, video output. Include a pipeline diagram.
3. **Implementation details:** Python/NumPy/OpenCV/PyTorch, model version, runtime/hardware, primary modules; explicitly state which parts were pretrained or external.
4. **Results:** showcase outputs plus compact ablation comparisons, metrics and failure cases.
5. **Challenge / innovation:** explain which extensions were hard and original (boundary-aware blur; layered occlusion, background reconstruction, controlled ablations). Justify an honest self-assessment of the innovation portion.
6. **Contributions and attribution:** describe all four members' code ownership and outside sources.

### 9.3 Submission-ready checklist

1. Run the pipeline from a clean clone, with only requirements and downloaded model weights.
2. Run tests and save results/logs; fix import, path, and OS-specific bugs.
3. Generate final depth/portrait/animation examples from at least six inputs.
4. Save side-by-side images sized for the report; choose 2-3 strong scenes and 1 failure.
5. Save an optional **30-60 second silent demo video** with before/after and parallax examples. This is a team enhancement, not a required course deliverable.
6. Write `README.md` with installation, model download, one-command run, input/output folders, known limitations, and attribution.
7. Create ZIP with Python source, configs, README, test scripts, and any small sample data needed; **do not rely on untracked local files**.
8. Provide a **shareable data link** as required by the course handout; make sure permissions work without logging into a private account.
9. Export final paper PDF and confirm page count, font size, figures, and citations.
10. Freeze the code by Dec 5, archive the validated commit, and submit early if permitted.

### 9.4 Final sign-off on Dec 5

| Owner | Final sign-off |
|:--|:--|
| **Akshar** | Depth model reproducible with credited weights; depth outputs verified |
| **Nikhil** | Portrait output/mask reproducible; no major halo on showcase image |
| **Zunaid** | Integrates final reviewed commits; runs clean pipeline and tags release; verifies ZIP and CLI |
| **Alexander** | MP4 plays after clean run; hole filling and evaluation artifacts are included |

All four inspect the paper and ZIP. One person performs the actual submission when allowed; everyone keeps the same frozen commit/hash and PDF. **The course deadline remains Dec 13**, but the internal definition of done is **Dec 5**.

**CP6 acceptance:** Final paper PDF, runnable project ZIP, README, permitted data link, demo outputs, and attribution are complete. Two team members reproduce the project in a clean environment, and there are no missing figures or unreviewed modules.

---

## 10. Project risk register and fallback plan

| Risk | Early warning | Fallback by deadline |
|:--|:--|:--|
| Model weights / CUDA fail | Cannot create depth map by Nov 2 | CPU execution or cached depth maps for demo images; document how created |
| Wrong depth orientation | Near objects move less than far | Check anchor points and invert convention in one place |
| Portrait halo around hair | Hard light/dark outline | Softer alpha, smaller blur, background-only preblur |
| Depth map over-smooths edges | Foreground gets cut away | Keep raw depth as baseline, segment alpha separately |
| Exposed holes too large | Black gaps on 3+ frames | Reduce camera displacement; fill background before warping; show limitations |
| Foreground ordering artifacts | Background paints over subject | Use z-buffer/layer compositing and deterministic tests |
| Team members blocked | One owner cannot proceed | Stub outputs at agreed interfaces; branch-based integration |
| Insufficient time due to other MPs | No full demo by Nov 18 | Freeze extras by Nov 20; prioritize a reproducible portrait and a simple parallax animation by Dec 5 |
| Video codec unavailable | MP4 cannot be opened | PNG frame sequence or GIF fallback; document codec |
| Scope too close to pretrained demo | Only model wrapper written | Emphasize four independently implemented classical image-processing modules and ablations |

### Final definition of success (by Dec 5)

The team has finished if a new photo can be processed into (1) a sensible relative-depth visualization, (2) a depth-aware portrait rendering, and (3) a short parallax animation, **without manually editing the individual frames**, and the repository reproduces those outputs. Some artifacts are expected; the report should explain them and demonstrate why the team's additions outperform simple baselines on at least some examples.

### 10.1 Team working rules

- Meet **twice per week for 15 minutes**: once to unblock code and once to review images/merge progress.
- Open a small PR per module change. Each PR includes the command run and an output image.
- **Never change shared function signatures unilaterally.** Announce schema changes first.
- Before each checkpoint, each member sends one output figure, one working commit, one current problem, and next steps.
- If blocked for more than two days, use a stub and tell the group; do not hold up integration.

---

## 11. Resources and reading

**Course / planning references**

1. **CS445 Fall 2026 schedule** - confirms Oct 30 proposal, Dec 13 final due, Nov 11 Project 4 and Dec 2 Project 5: <https://yxw.cs.illinois.edu/course/CS445/F26/>
2. **CS445 final-project handout** - proposal format, team contribution rules, paper/ZIP/data deliverables and grading: <https://yxw.cs.illinois.edu/course/CS445/Content/projects/cs445_final_project_description.pdf>
3. **Formatting inspiration only:** uploaded *ECE498JH MP1 - LLM Pretraining* handout (checkpoint/task/deliverable structure; this plan is not its content).

**Technical references**

4. **Depth Anything V2** (Yang et al., 2024) - pretrained relative depth estimator; Small model Apache-2.0, larger variants have different licenses: <https://github.com/DepthAnything/Depth-Anything-V2>
5. **OpenCV documentation** - image filtering, GrabCut, geometric remapping, and `inpaint`: <https://docs.opencv.org/4.x/>
6. **3D Photography using Context-aware Layered Depth Inpainting** (Shih et al., CVPR 2020) - inspiration for handling occluded background; use as a comparison/reference, **not** as copied implementation: <https://arxiv.org/abs/2004.04727>

**Academic and engineering note:** Cite the exact external model, pretrained checkpoint, libraries, images, and any borrowed algorithms. Clearly label which code was implemented by the team. The proposal should be honest about the achievable prototype; advanced video-quality reconstruction is a stretch goal. See the separate `CS445_3D_Photo_Proposal_Draft.md` for the editable proposal.

---