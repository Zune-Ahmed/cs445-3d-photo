
# CS445 Final Project - Shared Interfaces

This document defines the input and output formats for each module. Everyone should follow these interfaces so we can combine our code without having to rewrite individual functions.

## Image Formats

| Variable | Shape | Type | Description |
|---|---|---|---|
| rgb | (H, W, 3) | uint8 | RGB image, values 0-255 |
| depth | (H, W) | float32 | Normalized depth, 1 = near, 0 = far |
| alpha | (H, W) | float32 | Foreground mask, 1 = foreground |
| hole_mask | (H, W) | bool | True for missing pixels |
| focus_xy | (x, y) | tuple | Focus point in image coordinates |
| shift | (dx, dy) | tuple | Camera movement in pixels |
| frames | list | uint8 RGB | Animation frames |

All images should use the same height and width when passed between modules.

OpenCV reads images in BGR format, so images must be converted to RGB before processing.

## 1. Depth Estimation - Akshar

File: `src/depth.py`. Frozen at the CP4 feature lock (Nov 20); details in `docs/depth_cp4.md`.

```python
def predict_depth(rgb, low_pct=2.0, high_pct=98.0, near_xy=None, far_xy=None,
                  headroom=0.1, flip="auto", flat_check=True):
    """
    Estimate depth from a single RGB image.
    Returns a normalized float32 depth map (H, W) in [0, 1], 1 = near.
    """
    pass

def refine_depth(rgb, depth, method="bilateral", radius=None, sigma_color=0.1,
                 iterations=2, eps=1e-3):
    """
    Refine the depth map to improve boundaries (joint bilateral filter
    guided by the photo). Returns the same shape and 0-1 range.
    """
    pass

def estimate_depth(rgb, photo_path=None, cache_dir=None, save_cache=False,
                   method="bilateral", near_xy=None, far_xy=None, flip="auto",
                   flat_check=True, tta=None):
    """
    One call for the pipeline: the team's saved depth from data/depth when it
    has the photo (otherwise the model), then the checks and the refinement.
    Returns (depth, info), where info is a JSON-ready report for metadata.json.
    """
    pass
```

## 2. Segmentation and Portrait Mode - Nikhil

Files: `src/segmentation.py`, `src/portrait.py`

```python
def make_subject_alpha(
    rgb,
    depth,
    focus_xy,
    depth_tolerance=0.1,
    use_grabcut=False,
    grabcut_rect=None,
):
    """
    Generate a binary foreground mask with a focus-depth threshold.
    If depth is None, use_grabcut must be true and grabcut_rect must be
    supplied as (x, y, width, height). The focus point is (x, y).
    GrabCut can also refine a depth-based mask when depth is provided. If a
    rectangle is supplied with depth, it constrains the foreground candidates.
    Returns alpha values between 0 and 1.
    """
    pass

def render_portrait(
    rgb,
    depth,
    focus_xy,
    strength,
    use_grabcut=False,
    grabcut_rect=None,
    alpha=None,
):
    """
    Keep the selected subject sharp and apply Gaussian blur to the background.
    strength is between 0 and 1. For depth-independent use, pass depth=None,
    use_grabcut=True, and a grabcut_rect. A precomputed alpha mask can be
    passed to reuse segmentation.
    Returns the uniform-blur RGB baseline.
    """
    pass

def render_depth_aware_portrait(rgb, depth, focus_xy, strength, alpha,
                                focus_band=0.04):
    """
    Apply depth-dependent Gaussian blur, increasing with distance from the
    median depth around focus_xy. alpha is the foreground mask used for
    crisp-subject compositing. strength is between 0 and 1.
    Returns the final RGB image.
    """
    pass
```

## 3. Parallax Rendering - Zunaid

File: `src/parallax.py`

```python
def render_parallax_frame(rgb, depth, alpha, shift):
    """
    Warp image layers using depth and camera movement.
    Returns the warped RGB image and a hole mask.
    """
    pass
```

## 4. Inpainting and Animation - Alexander

Files: `src/inpaint.py`, `src/video.py`

```python
def fill_holes(warped_rgb, hole_mask, background_rgb):
    """
    Fill missing pixels after parallax warping.
    Returns the reconstructed RGB image.
    """
    pass

def export_animation(frames, output_path, fps):
    """
    Export RGB frames as an animation.
    """
    pass
```

## 5. Full Pipeline - Team Integration

File: `src/pipeline.py`

```python
def run_pipeline(image_path, settings):
    """
    Connect depth estimation, segmentation,
    portrait rendering, parallax, and inpainting.
    """
    pass
```

## Development Rules

- Everyone works on their own branch.
- Do not modify another member's module without discussing it.
- Keep the agreed input and output formats.
- Each member must test their functions before requesting a merge.
- All pull requests targeting main require three approvals.
- New features should be completed before the November 20 feature lock.
- The complete project must be ready by December 5, 2026.
