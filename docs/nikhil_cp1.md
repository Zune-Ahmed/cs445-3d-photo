# CP1 - Subject Segmentation and Portrait Baseline

## Implementation

For CP1, I implemented a subject mask with OpenCV GrabCut. Since the depth
estimation module is being developed separately, this version does not need a
depth map. Instead, it uses a manually selected rectangle as the likely
foreground region and a focus point inside that rectangle as a definite
foreground seed.

The segmentation function also supports a depth-threshold mask. When a depth
map is provided, it selects the connected region with depth near the selected
focus point (using the shared convention of near = 1 and far = 0), and GrabCut
can optionally refine that result. I did not use this path for the CP1 photo
outputs so the module could run independently of the depth-estimation work.

I also implemented a portrait baseline that keeps the selected subject sharp
and applies a Gaussian blur to the background. The mask is binary, so the
subject and background meet at a hard edge. Depth-aware blur and softer edge
handling will be added later.

## Testing

I used synthetic images to test the mask and renderer without depending on
another module. The tests check the mask shape and range, the GrabCut path
without a depth map, that the subject stays sharp, and that the background is
blurred. They also check invalid inputs.

I ran the tests with:

```bash
python3 -m pytest -q tests/test_portrait.py
```

All eight tests passed. To generate results for the two real photos, I
ran:

```bash
python3 -m src.run_portrait
```

The focus points and GrabCut rectangles are in
`data/portrait_test_points.json`. Coordinates use the original image size and
the focus point is written as `(x, y)`.

## Results

The runner saves a grayscale mask and portrait baseline for each image under
`data/results/nikhil_cp1/`.

### Ranch photo

| Original | Subject mask | Portrait baseline |
|---|---|---|
| <img src="../data/input/segmentation_1.jpg" alt="Original ranch photo" height="360"> | <img src="../data/results/nikhil_cp1/segmentation_1_alpha.png" alt="Ranch subject mask" height="360"> | <img src="../data/results/nikhil_cp1/segmentation_1_portrait_baseline.png" alt="Ranch portrait baseline" height="360"> |

### City photo

| Original | Subject mask | Portrait baseline |
|---|---|---|
| <img src="../data/input/segmentation_2.jpg" alt="Original city photo" height="360"> | <img src="../data/results/nikhil_cp1/segmentation_2_alpha.png" alt="City subject mask" height="360"> | <img src="../data/results/nikhil_cp1/segmentation_2_portrait_baseline.png" alt="City portrait baseline" height="360"> |

The ranch photo gives a mostly complete mask of the person but misses a bit of the hat, and the background
blur is visible. The city photo is crowded, so the mask includes some nearby
pedestrians as well as the intended subject.

## Limitations

GrabCut depends on a reasonable rectangle and can include nearby people,
shadows, or background regions with similar colors. The binary mask can also
produce hard edges around hair and clothing. The current renderer applies one
blur strength to the full background rather than varying blur with depth.

For CP2, I plan to improve the mask edges and compare the baseline against
depth-aware blur.
