# Depth ablation: raw (before) vs refined (after)

Made by `python scripts/depth_ablation.py`. Depth is 0-1 with 1 = near. Refinement is `refine_depth` with the frozen CP4 defaults (joint bilateral, radius = short side / 80, 2 passes).

## Scenes

| Scene | Photo | Size | Near/far right, before | After | Edge alignment, before | After | Pixels moved > 0.1 | Refinement time |
|---|---|---|---|---|---|---|---|---|
| portrait (hat and loose hair) | `segmentation_1.jpg` | 640x960 | 5/5 | 5/5 | 0.99 | 0.98 | 0.35% | 3.4 s |
| desk (layered objects) | `coffee.jpg` | 768x960 | 6/6 | 6/6 | 0.90 | 0.94 | 0.10% | 7.2 s |
| landscape (gradual depth) | `landscape.jpg` | 960x720 | 3/3 | 3/3 | 0.90 | 0.96 | 1.90% | 6.1 s |
| person with a bird (thin parts) | `person.jpg` | 640x960 | 4/4 | 4/4 | 0.80 | 0.77 | 0.30% | 4.3 s |

## Near/far pairs

| Scene | Near vs far | Before: near / far (margin) | After: near / far (margin) |
|---|---|---|---|
| segmentation_1.jpg | woman's back vs tanker truck | 0.76 / 0.18 (+0.58) | 0.77 / 0.18 (+0.58) |
| segmentation_1.jpg | her leg vs the road beside it | 0.78 / 0.55 (+0.23) | 0.78 / 0.54 (+0.24) |
| segmentation_1.jpg | road at the bottom edge vs her boots | 0.97 / 0.79 (+0.19) | 0.97 / 0.78 (+0.19) |
| segmentation_1.jpg | tanker truck vs sky | 0.17 / 0.00 (+0.17) | 0.16 / 0.00 (+0.16) |
| segmentation_1.jpg | right hat brim vs sky next to it | 0.57 / 0.00 (+0.57) | 0.56 / 0.00 (+0.56) |
| coffee.jpg | mug vs back wall | 0.56 / 0.06 (+0.51) | 0.56 / 0.06 (+0.51) |
| coffee.jpg | keyboard vs wall on the right | 0.87 / 0.02 (+0.85) | 0.87 / 0.02 (+0.85) |
| coffee.jpg | keyboard vs mug | 0.77 / 0.59 (+0.18) | 0.77 / 0.58 (+0.18) |
| coffee.jpg | mug vs bottle on the left | 0.56 / 0.31 (+0.25) | 0.56 / 0.31 (+0.25) |
| coffee.jpg | bottle vs back wall | 0.31 / 0.07 (+0.23) | 0.31 / 0.07 (+0.23) |
| coffee.jpg | mug handle vs wall seen through the handle | 0.47 / 0.12 (+0.35) | 0.47 / 0.12 (+0.34) |
| landscape.jpg | trees at the bottom vs sky | 0.92 / 0.00 (+0.92) | 0.92 / 0.00 (+0.92) |
| landscape.jpg | trees vs mountain | 1.00 / 0.15 (+0.84) | 1.00 / 0.15 (+0.84) |
| landscape.jpg | mountain vs sky | 0.13 / 0.00 (+0.13) | 0.13 / 0.00 (+0.13) |
| person.jpg | backpack vs trees behind | 0.44 / 0.00 (+0.44) | 0.45 / 0.00 (+0.44) |
| person.jpg | man's head vs trees on the left | 0.30 / 0.00 (+0.29) | 0.30 / 0.00 (+0.29) |
| person.jpg | blurry arm in the front corner vs his backpack | 1.00 / 0.48 (+0.52) | 1.00 / 0.48 (+0.52) |
| person.jpg | bird vs the trees behind it | 0.24 / 0.01 (+0.23) | 0.24 / 0.01 (+0.23) |

## Close-ups

| Scene | Close-up | Edge alignment, before | After | Moved farther > 0.1 | Moved nearer > 0.1 |
|---|---|---|---|---|---|
| segmentation_1.jpg | 1. left shoulder, loose hair and shirt collar | 0.99 | 0.98 | 129 px | 139 px |
| segmentation_1.jpg | 2. hat brim and crown against the pale sky | 1.00 | 1.00 | 223 px | 88 px |
| coffee.jpg | 1. mug handle | 0.99 | 1.00 | 118 px | 81 px |
| landscape.jpg | 1. pine top against the sky | 1.00 | 1.00 | 548 px | 461 px |
| landscape.jpg | 2. dark tree against the shadowed slope | 0.67 | 0.59 | 271 px | 422 px |
| person.jpg | 1. bird on his shoulder | 1.00 | 1.00 | 417 px | 241 px |

## Probe points

| Scene | Point | Refinement | Before | After | Change |
|---|---|---|---|---|---|
| segmentation_1.jpg | a. left shoulder edge | helps | 0.25 | 0.64 | +0.39 |
| segmentation_1.jpg | b. white shirt collar | hurts | 0.71 | 0.39 | -0.32 |
| segmentation_1.jpg | c. right brim edge | hurts | 0.56 | 0.27 | -0.29 |
| segmentation_1.jpg | d. top of the crown | hurts | 0.64 | 0.27 | -0.37 |
| coffee.jpg | a. top of the handle | helps | 0.20 | 0.45 | +0.24 |
| coffee.jpg | b. wall seen through the handle | helps | 0.43 | 0.13 | -0.30 |
| landscape.jpg | a. sky between the branches | helps | 0.65 | 0.11 | -0.54 |
| landscape.jpg | b. edge of the dark tree | hurts | 0.85 | 0.66 | -0.19 |
| person.jpg | a. his shoulder under the bird | helps | 0.04 | 0.27 | +0.23 |
| person.jpg | b. lower tail feather | helps | 0.01 | 0.18 | +0.17 |
| person.jpg | c. upper tail feather | hurts | 0.21 | 0.12 | -0.09 |
