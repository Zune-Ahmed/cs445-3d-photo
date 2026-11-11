# CP1 depth results (Akshar)

Model: `depth-anything/Depth-Anything-V2-Small-hf`, weights commit `5426e4f0f36572d16453bbda7a8389317b1bef99` (pinned in `src/depth.py`), run on CPU in Google Colab.

| Photo | Working size | Model time | Refine time |
|---|---|---|---|
| person.jpg | 640x960 | 16.6 s | 9.8 s |
| coffee.jpg | 768x960 | 2.5 s | 6.8 s |
| landscape.jpg | 960x720 | 2.3 s | 6.5 s |

## Near/far check

Pairs were hand-picked on the photos (`data/labels/near_far_points.json`, (x, y) in `data/input` pixels) and read from the refined depth maps (1 = near). The near point should have the bigger value.

| Photo | Pair | Near (x, y) | Far (x, y) | Depth near vs far | Result |
|---|---|---|---|---|---|
| person.jpg | backpack vs trees behind | [608, 1088] | [160, 192] | 0.45 vs 0.00 | OK |
| person.jpg | man's head vs trees on the left | [768, 608] | [64, 640] | 0.30 vs 0.00 | OK |
| coffee.jpg | mug vs back wall | [538, 800] | [768, 240] | 0.56 vs 0.05 | OK |
| coffee.jpg | keyboard vs wall on the right | [192, 1376] | [1088, 288] | 0.87 vs 0.02 | OK |
| landscape.jpg | trees at the bottom vs sky | [480, 1128] | [800, 180] | 0.97 vs 0.00 | OK |
| landscape.jpg | trees vs mountain | [992, 1056] | [608, 624] | 1.00 vs 0.16 | OK |

All 6 pairs come out the right way around, so the model output follows our near = 1 convention.

## Notes

- On the landscape, the bilateral refinement smears the bottoms of the trees a little: the dark trees and the dark ground are almost the same color, so the filter has no edge to follow there.
- Made with `python -m src.depth --input <photos>`; the maps are copied here because `outputs/` is gitignored.
