# CP2 - Depth-Aware Portrait Rendering

## Implementation

For CP2, I added a depth-aware portrait renderer that uses the shared depth
convention of near = 1 and far = 0. It samples the median depth around the
selected focus point, keeps a small band around that depth in focus, and
gradually increases blur as depth moves farther from the focus depth.
The per-pixel blur-strength map is lightly smoothed spatially to soften abrupt
transitions at depth boundaries.

The renderer prepares the background by filling the segmented foreground
region before blurring. It then blends that depth-dependent background with
the original sharp image using a softened foreground mask to reduce color
bleeding and hard mask edges. The CP1 uniform Gaussian blur is kept
as a baseline.

The CP2 runner uses both refined depth and a configured rectangle to initialize
the subject mask. Depth selects a connected candidate region around the focus
depth and the rectangle limits the possible foreground to the selected area.
GrabCut then refines those labels using image appearance, and the final mask
keeps only the foreground component connected to the focus point. Refined depth maps are
cached as `.npy` files and accompanied by grayscale depth visualizations, so
subsequent runs reuse the cached maps. Use `--recompute-depth` to run the model
again. Recompute depth if you replace a source image but keep the same filename
and dimensions.

## Testing

Run the unit tests and generate results with:

```bash
python -m pytest tests/test_portrait.py -v
python -m src.run_portrait_cp2
```

The runner reads input photos, focus points, and GrabCut rectangles from
`data/portrait_test_points.json`. It saves results under
`data/results/cp2-depth-aware-portrait-rendering/`. The first run downloads
the pinned Depth Anything V2 Small weights if they are not already cached by
Hugging Face.

Tests use synthetic RGB images and depth maps to check that far depth blurs
more than near-focus depth, higher strengths produce progressively stronger
blur, the focus region remains sharp, output dimensions are preserved, and
cached depth maps are reused.

## Results

For each portrait, the runner saves the depth map, foreground mask, Gaussian
baseline, three depth-aware strengths, and a comparison image:

| Photo | Original, depth, baseline, and depth-aware comparison |
|---|---|
| Ranch | ![Ranch CP2 portrait comparison](../data/results/cp2-depth-aware-portrait-rendering/segmentation_1_comparison.png) |
| City | ![City CP2 portrait comparison](../data/results/cp2-depth-aware-portrait-rendering/segmentation_2_comparison.png) |

The ranch background, especially the sky and distant truck, becomes softer as
blur strength increases while the person stays sharp. The cast shadow remains
visible and some ground close to the person is less blurred because its
predicted depth is nearer. The mask has small edge errors around the right boot.
In the city image, the rectangle-constrained mask
isolates the selected person from nearby pedestrians. A pedestrian outside the
mask can still appear relatively defined when its predicted depth is close to
the focus depth. The mask also has small edge errors around hair and the bag.

## Limitations

Blur and segmentation depend on the quality of the monocular relative-depth
map and the chosen rectangle. Nearby people inside the rectangle with similar
colors and depths can still be included, and hair or similar-colored regions
can have imperfect edges. The renderer uses a small set of Gaussian blur
levels blended per pixel rather than a physically accurate lens model.
