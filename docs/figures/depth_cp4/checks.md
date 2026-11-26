# Raw vs refined depth: near/far checks

Made by `python scripts/depth_compare.py`. Depth is 0-1 with 1 = near; margin = near minus far.

### segmentation_1.jpg

Working size 640x960, depth from cache, refinement bilateral r=8 x2 in 4.5 s. Edge alignment raw 0.99, refined 0.98.

| # | Near vs far | Raw near / far (margin) | Refined near / far (margin) | Order |
|---|---|---|---|---|
| 1 | woman's back vs tanker truck | 0.76 / 0.18 (+0.58) | 0.77 / 0.18 (+0.58) | OK |
| 2 | her leg vs the road beside it | 0.78 / 0.55 (+0.23) | 0.78 / 0.54 (+0.24) | OK |
| 3 | road at the bottom edge vs her boots | 0.97 / 0.79 (+0.19) | 0.97 / 0.78 (+0.19) | OK |
| 4 | tanker truck vs sky | 0.17 / 0.00 (+0.17) | 0.16 / 0.00 (+0.16) | OK |
| 5 | right hat brim vs sky next to it | 0.57 / 0.00 (+0.57) | 0.56 / 0.00 (+0.56) | OK |

| Zoom | Edge alignment raw | Edge alignment refined |
|---|---|---|
| hat brim, loose hair and white shirt vs the pale sky | 1.00 | 0.99 |
| right arm and the gap at her waist | 0.97 | 0.97 |

Hard edge (hat brim, loose hair and white shirt vs the pale sky), quick mask level 0.47. Refinement pushes 381 of the 6821 near pixels in the crop (5.6%) back by more than 0.1 and pulls 280 far pixels forward by more than 0.1. The refined mask keeps 96.1% of the raw one and adds 2.0%.

| Probe | Raw | Refined |
|---|---|---|
| hat crown | 0.68 | 0.68 |
| left brim tip | 0.60 | 0.56 |
| left shoulder edge | 0.25 | 0.64 |
| white shirt collar next to the sky | 0.71 | 0.39 |
| sky next to the hat | 0.00 | 0.00 |

### coffee.jpg

Working size 768x960, depth from cache, refinement bilateral r=10 x2 in 6.9 s. Edge alignment raw 0.90, refined 0.94.

| # | Near vs far | Raw near / far (margin) | Refined near / far (margin) | Order |
|---|---|---|---|---|
| 1 | mug vs back wall | 0.56 / 0.06 (+0.51) | 0.56 / 0.06 (+0.51) | OK |
| 2 | keyboard vs wall on the right | 0.87 / 0.02 (+0.85) | 0.87 / 0.02 (+0.85) | OK |
| 3 | keyboard vs mug | 0.77 / 0.59 (+0.18) | 0.77 / 0.58 (+0.18) | OK |
| 4 | mug vs bottle on the left | 0.56 / 0.31 (+0.25) | 0.56 / 0.31 (+0.25) | OK |
| 5 | bottle vs back wall | 0.31 / 0.07 (+0.23) | 0.31 / 0.07 (+0.23) | OK |
| 6 | mug handle vs wall seen through the handle | 0.47 / 0.12 (+0.35) | 0.47 / 0.12 (+0.34) | OK |

| Zoom | Edge alignment raw | Edge alignment refined |
|---|---|---|
| mug rim and handle vs wall | 0.99 | 1.00 |
| mug left edge vs bottle and wall | 0.99 | 1.00 |
