# CP5 - Motion and Parallax Evaluation

## Implementation

For CP5, I wanted to compare how much difference the depth map makes when we move a photo. I kept my CP2 warping code the same and tried three versions. The first one gives every pixel a depth of 1, so the whole image moves together. The second uses Nikhil's subject mask, with depth 1 for the foreground and 0.2 for the background. The last one uses Akshar's refined depth map, so different parts of the image move by different amounts.

All three versions use the same warping function and Z-buffer. I also used Alexander's Telea inpainting to fill the holes in the comparison images. I didn't change any of the existing modules for this test.

## Testing

I used `person.jpg`, `coffee.jpg`, and `landscape.jpg`, resized so the longer side was 320 pixels. I tested a 16-pixel horizontal shift and used the near and far points already marked in `data/labels/near_far_points.json` to compare their movement. The distances are calculated from `shift * depth` at those points. They aren't measured from another real camera view.

I also made a side-by-side video showing all three methods. It has 72 frames at 24 FPS, so it's 3 seconds long. I saved a few frames from different camera positions as well.

I added three tests for the depth maps, point movement, and output shapes. The focused test run passed 111 tests. That run included our existing parallax, portrait, inpainting, pipeline, and video tests, but not the depth-model tests.

## Results

These are the near and far shifts and the missing pixels from each method at a 16-pixel camera shift.

| Image | Method | Near (px) | Far (px) | Missing pixels |
|---|---|---:|---:|---:|
| Person | Flat | 16.00 | 16.00 | 7.51% |
| Person | Two-plane | 16.00 | 3.20 | 6.77% |
| Person | Depth-layered | 4.83 | 0.06 | 1.17% |
| Coffee | Flat | 16.00 | 16.00 | 6.25% |
| Coffee | Two-plane | 16.00 | 3.20 | 3.77% |
| Coffee | Depth-layered | 9.04 | 0.88 | 3.39% |
| Landscape | Flat | 16.00 | 16.00 | 5.00% |
| Landscape | Two-plane | 16.00 | 3.20 | 1.61% |
| Landscape | Depth-layered | 15.56 | 0.00 | 4.47% |

Flat translation moves everything equally, so there isn't any near/far difference. Two-plane motion separates the subject and background, but the edge is more noticeable. The coffee image shows this pretty well. With the refined depth map, the mug point moves about 9 pixels while the wall moves less than 1 pixel. That's roughly a 10x difference, though it's based on the predicted depth rather than actual camera movement.

![Coffee comparison](figures/cp5_coffee_comparison.png)

![Person comparison](figures/cp5_person_comparison.png)

![Landscape comparison](figures/cp5_landscape_comparison.png)

The two-plane version leaves a doubled edge on the mug, while the depth-layered version looks smoother in that area. It still has problems around the rim, handle, and lettering. Filling the holes makes them less obvious, but it doesn't recover the actual background behind the mug.

![Coffee frames](figures/cp5_coffee_frames.png)

[Coffee comparison video (3 seconds, 24 FPS)](figures/cp5_coffee_motion.mp4)

## Full Pipeline Check

I also ran the full pipeline on six photos using the saved model outputs. These runs include the subject mask, depth-aware portrait rendering, parallax, hole filling, and MP4 export. I used a maximum image size of 320 pixels and 73 frames at 24 FPS.

| Image | Scene | Holes before filling | Runtime | Video check |
|---|---|---:|---:|---|
| segmentation_1 | Portrait | 1.35% | 6.37 s | Pass |
| segmentation_2 | Portrait | 1.09% | 5.74 s | Pass |
| coffee | Object | 1.24% | 6.50 s | Pass |
| cup | Object | 1.21% | 6.37 s | Pass |
| landscape | Landscape | 1.77% | 7.62 s | Pass |
| person | Challenging | 0.66% | 5.61 s | Pass |

![Six-scene results](figures/cp5_six_scenes.png)

All six videos passed validation. There was one warning because the first and last frames are the same, which happens with the current looping camera path. The hole percentages are measured before inpainting, and the runtime depends on the machine used for testing.

## Limitations

The two-plane version depends on getting the subject mask right. If the mask misses part of the object, that part moves with the background. The refined depth version avoids some of the sharp edges, but depth errors can still stretch objects or mix colors near their boundaries. I noticed this around the mug, and the landscape doesn't look better everywhere either.

We also don't have ground-truth photos from a shifted camera position, so I can't measure how accurate the new views are. The three methods also move pixels by different amounts. Because of that, I wouldn't say that fewer holes automatically means a better result. The comparison mainly shows how changing the depth map changes the motion and the artifacts.

## Running It Again

From the project folder:

```powershell
.\.venv\Scripts\python.exe -m scripts.eval_cp5_parallax
.\.venv\Scripts\python.exe -m scripts.eval_cp5_pipeline
.\.venv\Scripts\python.exe -m pytest -q
```

The comparison script saves the figures, CSV, and video under `outputs/cp5/`. The pipeline check saves its results under `outputs/cp5_pipeline/`. If it stops halfway through, it can be continued with `--resume`. Both scripts can use the depth files already saved in the repo.

The CSV files included with this write-up are `docs/cp5_motion_results.csv` and `docs/cp5_pipeline_results.csv`.