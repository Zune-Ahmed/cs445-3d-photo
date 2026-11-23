# Depth ablation at CP5: raw vs refined (Akshar)

Guide section 8.1 asks to compare raw and refined depth on at least three scenes, with edge details, sample near/far values, examples where refinement helps or hurts, and one figure with labeled before/after maps. Section 8.7 adds the model configuration and a three-scene analysis (reviewer: Nikhil). This covers four scenes.

To make everything again from the repo root (no torch or GPU needed, it reads the team's saved depth in `data/depth`):

```
python scripts/depth_ablation.py
```

It writes `docs/figures/depth_cp5/` in under a minute:

- `depth_ablation.png`: the labeled before/after figure, one row per scene
- `<photo>_raw_vs_refined.png`: a bigger look at each scene, with its near/far points and close-ups
- `ablation.md` / `ablation.json`: every number below
- `settings.json`: the frozen depth settings that made them

The close-ups and probe points are in `data/labels/depth_ablation.json`, and the near/far pairs are in `data/labels/near_far_points.json` (3 new pairs for the landscape and the bird photo).

## Setup

- **Before** = the raw depth: the model output stretched to 0-1 between its 2nd and 98th percentiles, with the backwards and flat checks, and no refinement.
- **After** = the refined depth: `refine_depth` with the frozen CP4 defaults, a joint bilateral filter guided by the photo (radius = short side / 80, sigma_color 0.1, 2 passes).
- **Model configuration:** frozen at CP4 and copied into `settings.json`: Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, weights commit `5426e4f0f36572d16453bbda7a8389317b1bef99`, Apache-2.0), run on the photo and its mirror image and averaged. The full table is in `docs/depth_cp4.md`.
- **Probe points:** the median depth in a 5x5 square (3x3 for thin parts: the top of the crown and the tail feathers). I placed each one by looking at the photo and marked it "helps" if the refined value is closer to what the photo shows, or "hurts" if it is further away.

| Scene | Photo | Why it is in the set |
|---|---|---|
| portrait (hat and loose hair) | `segmentation_1.jpg` | hair, a thin hat brim and a white shirt against a pale sky |
| desk (layered objects) | `coffee.jpg` | several depth layers and a mug handle with the wall showing through it |
| landscape (gradual depth) | `landscape.jpg` | pine branches against the sky and dark trees in front of a dark slope |
| person with a bird (thin parts) | `person.jpg` | thin tail feathers, and a blurry arm right in front of the camera |

## The figure

`docs/figures/depth_cp5/depth_ablation.png` has one row per scene: the photo, before, after, and each close-up as photo / before / after. Green rings mark points where refinement helps, and red rings mark points where it hurts. The depth at each ring is written under the row. One close-up photo is brightened 3x, and its label says so, because the dark trees are almost black otherwise.

Caption for the paper: *Raw (before) and refined (after) depth on four scenes, 1 = near. In the close-ups, green rings mark points where the photo-guided refinement fixes the raw depth and red rings mark points where it makes it worse. It helps where the object and its background differ in color (the mug handle, pine branches against the sky) and hurts where they match (the cream hat brim and white collar against a pale sky, a dark tree against a dark slope).*

## Results

### Whole scenes

| Scene | Near/far right, before | After | Edge alignment, before | After | Pixels moved by more than 0.1 |
|---|---|---|---|---|---|
| portrait | 5/5 | 5/5 | 0.99 | 0.98 | 0.35% |
| desk | 6/6 | 6/6 | 0.90 | 0.94 | 0.10% |
| landscape | 3/3 | 3/3 | 0.90 | 0.96 | 1.90% |
| person with a bird | 4/4 | 4/4 | 0.80 | 0.77 | 0.30% |

Refinement only touches a thin band along the edges: it moves 0.1% to 1.9% of the pixels by more than 0.1, and it never changes the order of whole objects.

### Near/far values

All 18 pairs are in the right order before and after refinement (the team target in guide 8.6 is 8 out of 10), and refinement changes a margin by at most 0.007. The smallest margin is the mountain vs the sky (+0.13), which is still clear. I picked the pairs from the photos alone and only kept pairs with an obvious order.

| Scene | Near vs far | Before (margin) | After (margin) |
|---|---|---|---|
| portrait | her back vs the tanker truck | 0.76 / 0.18 (+0.58) | 0.77 / 0.18 (+0.58) |
| portrait | her leg vs the road beside it | 0.78 / 0.55 (+0.23) | 0.78 / 0.54 (+0.24) |
| portrait | road at the bottom edge vs her boots | 0.97 / 0.79 (+0.19) | 0.97 / 0.78 (+0.19) |
| portrait | tanker truck vs sky | 0.17 / 0.00 (+0.17) | 0.16 / 0.00 (+0.16) |
| portrait | right hat brim vs the sky next to it | 0.57 / 0.00 (+0.57) | 0.56 / 0.00 (+0.56) |
| desk | mug vs back wall | 0.56 / 0.06 (+0.51) | 0.56 / 0.06 (+0.51) |
| desk | keyboard vs wall on the right | 0.87 / 0.02 (+0.85) | 0.87 / 0.02 (+0.85) |
| desk | keyboard vs mug | 0.77 / 0.59 (+0.18) | 0.77 / 0.58 (+0.18) |
| desk | mug vs bottle on the left | 0.56 / 0.31 (+0.25) | 0.56 / 0.31 (+0.25) |
| desk | bottle vs back wall | 0.31 / 0.07 (+0.23) | 0.31 / 0.07 (+0.23) |
| desk | mug handle vs the wall seen through it | 0.47 / 0.12 (+0.35) | 0.47 / 0.12 (+0.34) |
| landscape | trees at the bottom vs sky | 0.92 / 0.00 (+0.92) | 0.92 / 0.00 (+0.92) |
| landscape | trees vs mountain | 1.00 / 0.15 (+0.84) | 1.00 / 0.15 (+0.84) |
| landscape | mountain vs sky | 0.13 / 0.00 (+0.13) | 0.13 / 0.00 (+0.13) |
| person with a bird | backpack vs trees behind | 0.44 / 0.00 (+0.44) | 0.45 / 0.00 (+0.44) |
| person with a bird | his head vs trees on the left | 0.30 / 0.00 (+0.29) | 0.30 / 0.00 (+0.29) |
| person with a bird | blurry arm in the front corner vs his backpack | 1.00 / 0.48 (+0.52) | 1.00 / 0.48 (+0.52) |
| person with a bird | bird vs the trees behind it | 0.24 / 0.01 (+0.23) | 0.24 / 0.01 (+0.23) |

### Where refinement helps

- **Desk, mug handle:** the raw edge of the handle sits a few pixels too low. Refinement moves it onto the real handle: the top of the handle goes from 0.20 to 0.45 (it is part of the mug), and the wall seen through the top of the opening goes from 0.43 to 0.13 (it is far).
- **Landscape, pine top against the sky:** the raw tree is one blobby shape. Refinement carves the branches out of it, so the sky between the branches goes from 0.65 to 0.11.
- **Person with a bird:** the raw map put part of his shoulder under the bird in the background, and refinement brings it back (0.04 to 0.27). It also recovers the lower tail feather (0.01 to 0.18).
- **Portrait:** the edge of her left shoulder, which the raw map cut off, comes back (0.25 to 0.64).

### Where refinement hurts

- **Portrait, hat and collar against the pale, hazy sky:** the cream brim and crown and the white collar are close to the sky's color, so refinement pushes them back toward it. The right brim edge goes from 0.56 to 0.27, the top of the crown from 0.64 to 0.27, and the white shirt collar from 0.71 to 0.39.
- **Landscape, dark tree against the shadowed slope:** here the raw edge was sharp and in the right place. Both sides are nearly the same dark color, so refinement smears the edge into a wide ramp: the edge of the tree goes from 0.85 to 0.66, and this close-up's edge alignment drops from 0.67 to 0.59.
- **Person with a bird:** part of the upper tail feather, gray against the dark green trees, is pushed back (0.21 to 0.12).
- **Desk:** I found no clear case where refinement makes the desk worse. It moves only 0.1% of its pixels by more than 0.1.

### Why: one rule

The joint bilateral filter averages each pixel's depth with the pixels around it (8 to 10 px here) that have a similar color. That is exactly right when a depth edge is also a color edge: the handle against the wall, branches against the blue sky. It is exactly wrong when a depth edge has no color edge: a cream brim against a pale sky, a dark tree against a dark slope. Then the filter mixes the two depths together. Refinement can move an edge to where the photo's color changes, but it cannot invent an edge the photo doesn't show, and it can erase one the model got right.

### Edge details and the edge-alignment number

| Close-up | Edge alignment, before | After | Moved farther by more than 0.1 | Moved nearer by more than 0.1 |
|---|---|---|---|---|
| portrait 1: left shoulder, loose hair and shirt collar | 0.99 | 0.98 | 129 px | 139 px |
| portrait 2: hat brim and crown against the pale sky | 1.00 | 1.00 | 223 px | 88 px |
| desk 1: mug handle | 0.99 | 1.00 | 118 px | 81 px |
| landscape 1: pine top against the sky | 1.00 | 1.00 | 548 px | 461 px |
| landscape 2: dark tree against the shadowed slope | 0.67 | 0.59 | 271 px | 422 px |
| person 1: bird on his shoulder | 1.00 | 1.00 | 417 px | 241 px |

The whole-photo edge alignment goes up on the desk (0.90 to 0.94) and the landscape (0.90 to 0.96). But most close-ups already score 0.99 to 1.00 before refinement, so the number can't see the fixes and the mistakes that are easy to see in the figure. It only agrees with the picture where it moves a lot, as in the dark-tree close-up. The bird photo's lower score (0.80 to 0.77) comes mostly from the blurry, out-of-focus arm in the front corner: a blurry edge has no sharp photo edge for the depth to line up with, in either map. So the close-ups and the probe points are the real evidence here, and the edge-alignment number is only a rough summary.

### Runtime and hardware

| Photo | Working size | Model + mirror (Colab CPU, CP3 run) | Refinement (Colab CPU, CP3 run) | Refinement (this run) |
|---|---|---|---|---|
| `segmentation_1.jpg` | 640x960 | 9.7 s | 21.4 s | 3.4 s |
| `coffee.jpg` | 768x960 | 7.1 s | 35.1 s | 7.2 s |
| `landscape.jpg` | 960x720 | 8.3 s | 25.1 s | 6.1 s |
| `person.jpg` | 640x960 | 9.7 s | 19.1 s | 4.3 s |

- The Colab numbers come from the CP3 run on a Colab CPU runtime (torch 2.14.1+cpu, no GPU).
- "This run" is the ablation script on a 4-core Linux machine with no GPU. The model doesn't run there, because the raw depth comes from `data/depth`.
- With the cache, depth costs only the refinement time.

## What this means for the pipeline

- **Keep refinement on** (it is the frozen default). It fixes misplaced and blobby edges wherever the photo has a clear color edge, and it never changes the near/far order.
- **Expect errors at thin, same-colored boundaries:** hair, the hat brim and the collar in the portrait, and dark-on-dark trees. Nikhil's portrait mask (with GrabCut) and Alexander's hole filling should expect them there, and the parallax will tear the thinnest parts.
- **No code changes after the feature lock.** A real fix would need a hair matte (alpha matting) or a higher-resolution depth model. Both go in the paper's limitations, with the portrait close-ups from this figure.

## Draft for the paper (results, depth)

On four scenes (a portrait, a desk with several layers, a landscape and a person with a bird), both the raw and the refined depth put all 18 hand-picked near/far pairs in the right order, and refinement changes their depth gaps by at most 0.007. Refinement only changes a thin band along the edges (0.1% to 1.9% of the pixels by more than 0.1). It fixes edges that the model placed a few pixels off or drew as blobs, wherever the photo has a clear color edge: the mug handle and the sky between pine branches move to the right depth (0.43 to 0.13 and 0.65 to 0.11). It hurts where the object and its background have almost the same color: the cream hat brim and white collar against a pale sky are pushed back toward the sky (0.56 to 0.27 and 0.71 to 0.39), and a sharp, correct edge between a dark tree and a dark slope is smeared. Edge alignment rises on the desk (0.90 to 0.94) and the landscape (0.90 to 0.96), but it saturates in most close-ups, so we rely on the close-ups and probe points.
