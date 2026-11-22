# Nikhil - CP3 and CP4 Portrait Work

## CP3 - Focus control and compositing

### Reproduce the portrait comparisons

From the repository root, run:

```bash
python -m src.run_portrait_cp2
```

The runner reads its default configuration from
`data/portrait_test_points.json` and writes results to `outputs/portrait/`.
Both paths can be changed with `--config` and `--output-dir`, respectively. It
resizes each photo so its longest side is at most 960 pixels, scaling configured
coordinates to match. It gets depth with `estimate_depth` and uses the shared
raw model cache in `data/depth` when the source photo matches. The returned
depth is normalized and refined with the shared bilateral defaults (radius =
short side / 80, sigma color 0.1, two passes). Use `--recompute-depth` to skip
the cache and run the model again. The runner saves both a grayscale
visualization and the exact float32 depth map, along with
`<photo>_depth_info.json`.
The generated files are in git-ignored `outputs/portrait/`; rerun the command
after cloning to recreate them.

### Configure focus and GrabCut

Each entry in `data/portrait_test_points.json` needs an image path and a focus
point. The image path is relative to the configuration file. The focus point
`[x, y]` is in pixels of the original photo: `(0, 0)` is the top-left, x increases
to the right, and y increases downward. Pick a point clearly inside the subject
whose depth should guide the mask and focus. An image viewer that reports pixel
coordinates can be used to find it; the runner scales the point if it resizes
the image.

The optional `grabcut_rect` is `[x, y, width, height]`, also in original-photo
pixels. It should surround the subject and include the focus point. For
example, a config can include one image with a rectangle and another without:

```json
{
  "images": [
    {
      "input": "input/segmentation_1.jpg",
      "focus_xy": [3440, 5000]
    },
    {
      "input": "input/segmentation_2.jpg",
      "focus_xy": [2650, 3200],
      "grabcut_rect": [1380, 1700, 1930, 1944]
    }
  ]
}
```

This runner always enables GrabCut. If `grabcut_rect` is supplied, GrabCut is
constrained to that rectangle and treats pixels outside it as background. Without
a rectangle, GrabCut runs over the entire image, guided by the focus-depth
candidates. Afterward, the mask keeps only the foreground region connected to the
selected focus point. Omitting the rectangle is useful when the subject is not
easy to box tightly, but can let GrabCut consider unrelated regions.

The segmentation starts from depth candidates within the default tolerance
(`0.1`) of the focus pixel's depth, keeping the connected region containing
that point. The runner passes this mask to GrabCut and saves the resulting
binary alpha. It then renders a uniform-Gaussian baseline and depth-aware
portraits. For the latter, blur increases with distance from the median depth
near the focus. The renderer fills a subject region before blurring to
reduce color bleed, then feathers a copy of the binary alpha for final
compositing; the saved mask itself remains binary.

The CP3 regression tests verify that moving the focus point changes which depth
layer stays sharp and that changing the subject color does not leak into
background pixels beyond the alpha feather. The existing Gaussian baseline and
depth-aware comparison workflow are retained. Run them with
`python -m pytest tests/test_portrait.py -v`.

## CP4 - Portrait comparison and freeze

The city portrait is the showcase image for the CP4 freeze. The saved
comparison includes the uniform Gaussian baseline and depth-aware results at
low (`0.35`) and high (`1.0`) strengths. The uniform baseline blurs the full
background with one radius. Depth-aware blur preserves more detail in regions
near the selected subject depth while increasing blur on farther regions; the
high setting makes that separation more pronounced than the low setting.

| CP4 evidence | Saved result |
|---|---|
| Final subject mask | ![City portrait subject mask](../data/results/nikhil_cp3_cp4/segmentation_2_alpha.png) |
| Uniform Gaussian baseline | ![City portrait Gaussian baseline](../data/results/nikhil_cp3_cp4/segmentation_2_baseline.png) |
| Depth-aware, low strength | ![City portrait depth-aware low](../data/results/nikhil_cp3_cp4/segmentation_2_depth_aware_low.png) |
| Depth-aware, high strength | ![City portrait depth-aware high](../data/results/nikhil_cp3_cp4/segmentation_2_depth_aware_high.png) |

At the saved output resolution, the selected subject's hair and shoulder
boundaries remain crisp, with no prominent bright or dark color fringe visible
against the blurred scene. Fine flyaway hairs and parts of the bag remain
limited by the binary segmentation mask. No further alpha or halo adjustment
was justified by this comparison, so the existing dilated foreground fill and
feathered-alpha composite are frozen for CP4. The comparison sheet also retains
the original image, depth, and medium-strength result:

![City portrait CP4 comparison sheet](../data/results/nikhil_cp3_cp4/segmentation_2_comparison.png)
