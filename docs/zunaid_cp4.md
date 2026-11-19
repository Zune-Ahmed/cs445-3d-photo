# CP4 - Parallax Comparisons

## Implementation

For CP4, I wanted to compare the original warping from CP1 against the fractional warping I added in CP2. I kept the current `render_parallax_frame()` unchanged and put the old CP1 version inside a separate test script. This way, I can run both on the same image and depth map without changing the pipeline.

I used `person.jpg`, `coffee.jpg`, and `landscape.jpg` with Akshar's saved refined depth maps. I resized each image so the longer side is 320 pixels and tested horizontal shifts of 5.5, 10.5, and 20.5 pixels. I kept alpha at zero for these comparisons so the results mainly show the difference between the two warping methods.

I also used Alexander's Telea inpainting method on the CP2 output to see what happens after the missing pixels are filled.

## Testing

The script records the missing-pixel count and runtime for each method, and saves comparison figures. I also added two tests to check that both methods leave an image unchanged at zero shift and that CP2 handles a half-pixel shift differently from CP1.

All 146 tests passed, with 2 skipped, on the project snapshot used for this comparison.

## Results

The table below shows missing pixels at a horizontal shift of 10.5 pixels. Both methods used the same images and depth maps.

| Image | CP1 holes | CP2 holes |
|---|---:|---:|
| Person | 2,421 | 335 |
| Coffee | 3,111 | 1,698 |
| Landscape | 5,021 | 2,114 |

CP2 left fewer holes for all three images. The difference is especially noticeable around the person and the mug, where CP1 leaves thin gaps after rounding pixel positions. The fractional version covers more nearby pixels, although small gaps still show up around depth boundaries. Filling those holes makes the result look cleaner, but it doesn't recover the real background behind the subject.

![Person comparison](figures/cp4_person.png)

![Coffee comparison](figures/cp4_coffee.png)

![Landscape comparison](figures/cp4_landscape.png)

The full results, including the other shifts and measured runtimes, are in `cp4_results.csv`. The runtime numbers depend on the computer and are just for comparing these two implementations at the same resolution.

## Limitations

These comparisons measure coverage and runtime, not how accurate the new view is. We don't have a ground-truth image taken from the shifted camera position. The depth values are also relative, so the shifts are an approximation rather than actual 3D camera motion.

At larger shifts, both methods still leave more missing pixels. The inpainting can hide some of them, but artifacts can remain around edges and thin objects. For now, I think the main pipeline is working, and the remaining work is mostly evaluation and improving the results rather than adding more features.
