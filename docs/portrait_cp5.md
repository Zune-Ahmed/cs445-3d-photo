# Portrait blur ablation at CP5 (Nikhil)

CP5 compares uniform Gaussian background blur with depth-aware blur on two
portraits. The evaluation uses two blur strengths, examines the subject mask
and boundary crops, and records the observed failures.

## Reproduce the results

Run from the repository root:

```powershell
python -m scripts.eval_cp5_portrait --max-size 1440
python -m pytest tests/test_portrait.py -q
```

The evaluator uses the shared depth cache by default. Add `--recompute-depth`
to run depth estimation instead. It writes the comparison figures and zoom
crops to `docs/figures/cp5_portrait/`, with intermediate images and metadata
under the git-ignored `outputs/cp5_portrait/`.

The crop boxes in `data/portrait_test_points.json` are in original-image
`[x, y, width, height]` coordinates. The evaluator scales them to the working
resolution. Each configured box gets its own three-panel crop: original,
uniform Gaussian at high strength, and depth-aware at high strength. The box
names are used for output filenames, not displayed on the crop panels. If no
boxes are configured for an image, the evaluator makes a crop around its focus
point.

## Experiment setup

The focus point seeds the depth-based subject candidates. GrabCut refines that
mask, and only the foreground component connected to the focus point is kept.
The uniform baseline applies one Gaussian blur across the background. The
depth-aware method varies blur by distance from the focus depth. Both methods
are tested at strengths `0.35` and `1.0`.

| Scene | Input | Working size | Focus point (source pixels) | Zoom crops |
|---|---|---:|---:|---:|
| Outdoor portrait | `segmentation_1.jpg` | 960 x 1440 | (3440, 5000) | 2 |
| City portrait | `segmentation_2.jpg` | 1440 x 951 | (2650, 3200) | 3 |

The source focus points and crop rectangles are configured in
`data/portrait_test_points.json`. All image processing, including the displayed
zoom crops, uses the listed working resolution.

## Results

### Outdoor portrait

![Outdoor portrait comparison](figures/cp5_portrait/segmentation_1_comparison.png)

![Outdoor portrait crop 1](figures/cp5_portrait/segmentation_1_zoom_01_hat.png)

![Outdoor portrait crop 2](figures/cp5_portrait/segmentation_1_zoom_02_boots.png)

The person remains sharp against the desert background, with no prominent
halo. At low strength, depth-aware blur looks similar to the uniform baseline.
At high strength, it softens the distant desert and structures more strongly
while preserving the subject. The crops show mask failures: the shadowed part
of the hat is partly excluded, and the light-colored boot blends into the
ground. The boots similar appearance and depth make these boundaries difficult to
separate from the background.

### City portrait

![City portrait comparison](figures/cp5_portrait/segmentation_2_comparison.png)

![City portrait crop 1](figures/cp5_portrait/segmentation_2_zoom_01_orange.png)

![City portrait crop 2](figures/cp5_portrait/segmentation_2_zoom_02_hair.png)

![City portrait crop 3](figures/cp5_portrait/segmentation_2_zoom_03_bag.png)

The mask keeps the selected person's hair, coat, and face mostly sharp, with
little visible halo along the hair and shoulder. Compared with uniform blur,
the depth-aware result retains more detail in nearby regions while more strongly
softening the street and farther pedestrians. The crops show that fine flyaway
hairs and some high-contrast areas on the subject are still missed by the binary
mask, so detailed boundaries remain a limitation.

### Runtime and tests

| Scene | Working size | Runtime |
|---|---:|---:|
| `segmentation_1.jpg` | 960 x 1440 | 8.114 s |
| `segmentation_2.jpg` | 1440 x 951 | 8.093 s |

Runtime covers depth-cache lookup, segmentation, and four portrait renders; it
does not include image export.
The focused portrait suite passes 24 tests, covering mask behavior, GrabCut
cases, color-leak protection, focus and blur-strength behavior, and CP5 figure
generation.

## Limitations

This is a visual comparison, GrabCut and the depth map can disagree at fine hair or
low-contrast boundaries, leaving mask omissions or small halos. Stronger blur
also removes background detail, so depth-aware blur is not automatically
preferable at every strength.

## Paper-ready portrait paragraph

We create a subject mask from depth candidates around a user-selected focus
point and refine it with GrabCut, retaining the connected foreground component
that contains the focus point. The uniform baseline applies a
strength-dependent Gaussian blur to the background, while our depth-aware
renderer increases blur with distance from the selected focus depth. A dilated
subject region is filled before filtering, and a feathered alpha preserves a
crisp foreground composite. In two portrait scenes, the depth-aware result
retains the selected subject while blurring farther regions more strongly.
However, fine hair and areas whose appearance and depth resemble the background
can still be omitted from the mask, producing boundary failures.
