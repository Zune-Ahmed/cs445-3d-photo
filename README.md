# 3D Photo and Portrait Mode from a Single Image

CS 445: Computational Photography, Fall 2026  
University of Illinois Urbana-Champaign  
Akshar Patel, Zunaid Ahmed, Nikhil Thomas, and Alexander Lauinger

## Overview

Our project takes a single RGB photograph and generates a depth-aware portrait image and a short parallax animation. We use Depth Anything V2 Small to estimate relative depth, then refine the depth map, segment the subject, render depth-dependent blur, and simulate horizontal camera movement. The missing pixels exposed by the warp are filled before the frames are exported as a video.

The depth predictor is pretrained. The depth cleanup, segmentation, portrait rendering, parallax warp, hole filling, video export, and pipeline integration are implemented in our project using Python and standard image-processing libraries.

![Results on six test scenes](docs/figures/cp5_six_scenes.png)

## 1. Setup

Python 3.12 is recommended (the integrated test suite was run with Python 3.12.10 on Windows). The project also supports CPU execution. Run the commands below from the repository root after cloning the repository or extracting the submitted code ZIP.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The rest of the examples use `python`. On Windows, either activate the environment with `.\.venv\Scripts\Activate.ps1` or replace `python` with `.\.venv\Scripts\python.exe` in each command. The `imageio-ffmpeg` package provides the FFmpeg executable used for MP4 export. If MP4 export fails, the exporter attempts to write a GIF instead.

## 2. Running the project

### Run the included example using cached depth (recommended)

This example uses the supplied coffee photo and saved model output, so the pretrained weights do not need to be downloaded. First convert the raw cached depth into a normalized and refined depth map:

```bash
python -m src.depth --input data/input/coffee.jpg --cache-dir data/depth --max-side 320 --out outputs/demo_depth
```

Then run the full portrait and parallax pipeline:

```bash
python -m src.main --input data/input/coffee.jpg --depth-file outputs/demo_depth/coffee/depth.npy --no-refine --focus 590 770 --out outputs/demo --max-size 320 --frames 73 --fps 24 --shift 12 --inpaint telea
```

The first command produces the refined depth, so `--no-refine` avoids refining it a second time. The second command produces a roughly three-second animation at 24 FPS, a portrait image, and the intermediate results. A larger `--max-size` gives a higher-resolution result at the cost of additional processing time and memory.

Check that the results were generated correctly:

```bash
python -m scripts.validate_outputs outputs/demo
```

### Run on a new photograph

```bash
python -m src.main --input path/to/photo.jpg --out outputs/my_photo --max-size 640 --frames 73 --fps 24 --shift 12 --strength 0.65 --inpaint plate
```

Replace `path/to/photo.jpg` with an actual image path. Without `--depth-file`, the program runs the depth model. On the first run, Hugging Face downloads the model weights. Subsequent runs reuse the locally cached weights. A GPU is optional; the depth module selects an available device automatically. To force CPU inference, set `CS445_DEPTH_DEVICE=cpu` in the environment (`$env:CS445_DEPTH_DEVICE = "cpu"` in PowerShell).

The model is `depth-anything/Depth-Anything-V2-Small-hf`, pinned to weights revision `5426e4f0f36572d16453bbda7a8389317b1bef99` in `src/depth.py`. We do not train or fine-tune the model.

### Main command-line options

| Option | Description |
|---|---|
| `--input PATH` | Input photograph (required) |
| `--out PATH` | Output directory; use a new directory for each run |
| `--depth-file PATH` | Optional normalized depth map (`.npy` or integer grayscale PNG), with 0 = far and 1 = near |
| `--focus X Y` | Focus point in original image pixel coordinates; defaults to the image center |
| `--max-size N` | Maximum length of the longer image side (default 640) |
| `--frames N` | Number of generated frames (default 17) |
| `--fps N` | Video frame rate (default 12) |
| `--shift N` | Maximum nominal horizontal shift, in working-image pixels (default 12) |
| `--strength N` | Portrait blur strength (default 0.6) |
| `--inpaint METHOD` | `telea` (default), `ns`, `propagate`, or `plate` (background-first) |
| `--no-refine` | Skip depth refinement, useful when the supplied depth is already refined |

Use `python -m src.main --help` to see the available arguments. The focus point is automatically scaled when the input is resized. If the wrong object is selected, choose a point inside the intended subject rather than relying on the center of the photo. The optional GrabCut refinement and bounding-box controls are available in the standalone portrait evaluation, not the main pipeline CLI.

## 3. Generated results

For the demo above, the files are written under `outputs/demo/`:

```text
outputs/demo/
  original.png       Resized input photo
  depth.png          Relative depth map (white = near)
  alpha.png          Subject mask
  portrait.png       Final depth-aware portrait
  comparison.png     Original, depth, mask, portrait, and parallax comparison
  parallax.mp4       Final animation (GIF fallback if MP4 export fails)
  metadata.json      Input, settings, runtime, frame count, and hole statistics
  frames/            Individual filled animation frames
  holes/             Missing-pixel masks before inpainting
```

The pipeline crops odd image dimensions to even dimensions for video export. Use `portrait.png`, `comparison.png`, and `parallax.mp4` to view the final results. The hole masks and metadata are included for debugging and evaluation.

## 4. Project organization

```text
src/
  depth.py           Model inference, normalization, depth checks, and refinement
  segmentation.py    Focus-connected mask and optional GrabCut refinement
  portrait.py        Uniform baseline and depth-aware portrait rendering
  parallax.py        Depth-based forward warp, Z-buffer, and camera shifts
  inpaint.py         Hole cleanup, background plate, and hole filling
  video.py           MP4/GIF export and video validation
  pipeline.py        Connects the modules and saves the results
  main.py            Main command-line interface
scripts/             Evaluation, comparison figures, and output validation
tests/              Unit and integration tests
data/input/         Test photographs
data/depth/         Saved raw model outputs and associated JSON metadata
data/labels/        Evaluation points and regions
docs/               Checkpoint write-ups, comparison CSVs, and paper figures
outputs/            Generated local results
```

The supplied data is included in the repository under [`data/`](data/). The raw depth caches are not the same as normalized final depth maps; the depth module loads and converts them before use. The model weights and generated output folders do not need to be included in the submission ZIP.

## 5. Method

- **Depth:** Predict relative depth using Depth Anything V2 Small, normalize it to the range 0–1, and refine the boundaries with edge-aware filtering. The depth code includes checks for low-detail images and inverted depth.
- **Portrait:** Create a subject mask from the focus depth and connected components. Fill the subject region before blurring the background, interpolate between Gaussian blur levels based on depth, and composite the sharp subject using the feathered mask.
- **Parallax:** For each pixel, use its depth to calculate a displacement `(dx * depth, dy * depth)`. Forward splatting distributes the color across neighboring pixels, and a Z-buffer gives nearer surfaces priority. The horizontal camera shifts follow a sinusoidal path.
- **Inpainting and export:** Fill the holes left by the warp using the chosen inpainting method. The background-first method builds a background plate and warps it into the new view. Export the filled frames using FFmpeg and validate the resulting animation.

## 6. Tests and evaluation

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

The merged CP6 snapshot passed **198 tests with 2 skipped** on Windows using Python 3.12.10. The skipped tests are optional real-model tests, enabled by setting `RUN_DEPTH_MODEL_TESTS=1`. They require the model weights. The ordinary test suite and cached examples do not require downloading them.

The evaluation commands below reproduce the team's comparisons using the supplied photos and depth caches:

| Command | Results |
|---|---|
| `python -m scripts.depth_ablation` | Raw vs. refined depth, saved under `docs/figures/depth_cp5/` |
| `python -m scripts.depth_paper_figure` | Depth refinement close-ups under `docs/figures/depth_paper/` |
| `python -m scripts.eval_cp5_portrait` | Uniform vs. depth-aware blur and boundary crops |
| `python -m scripts.eval_cp5_parallax` | Flat, two-plane, and depth-layered motion comparisons under `outputs/cp5/` |
| `python -m scripts.parallax_paper_figure` | Final parallax figure under `docs/figures/` |
| `python scripts/eval_cp5_inpaint.py` | Hole-filling comparisons under `outputs/inpaint_cp5/` |
| `python -m scripts.eval_cp5_pipeline` | Full six-scene pipeline and validation under `outputs/cp5_pipeline/` |

The inpainting evaluation is run as a script rather than as a module because it imports other scripts from the same directory. Some figure-generation commands overwrite existing evaluation figures in `docs/`.

### Integrated pipeline results

All six CP5 scenes passed output validation at a maximum side length of 320 pixels, with 73 frames at 24 FPS:

| Scene | Missing pixels before filling | Validation |
|---|---:|---|
| Portrait 1 (`segmentation_1`) | 1.35% | PASS |
| Portrait 2 (`segmentation_2`) | 1.09% | PASS |
| Coffee | 1.24% | PASS |
| Cup | 1.21% | PASS |
| Landscape | 1.77% | PASS |
| Person | 0.66% | PASS |

The full measurements are in [`docs/cp5_pipeline_results.csv`](docs/cp5_pipeline_results.csv). These percentages measure holes before inpainting, not the quality of the reconstructed view. The output validator checks file consistency, frame counts, masks, decoding, and other video properties; it does not measure real-world depth accuracy or visual realism.

Additional results and comparisons:

- [Depth sign-off and evaluation](docs/depth_cp6.md)
- [Portrait comparisons and limitations](docs/portrait_cp5.md)
- [Parallax sign-off and evaluation](docs/zunaid_cp6.md)
- [Hole-filling measurements](docs/alexander_cp5_hole_table.csv) and [method comparisons](docs/alexander_cp5_method_results.csv)
- [Example parallax animation](docs/figures/cp5_coffee_motion.mp4)

## 7. Limitations

This is a 2.5D effect, not a full 3D scene reconstruction. The depth map is relative rather than metric, and a single image does not contain the surfaces hidden behind foreground objects. Thin objects, hair, and low-contrast boundaries can be missed by the depth or subject mask, resulting in blurred or stretched edges. Inpainting can introduce texture artifacts or flickering, particularly with large camera shifts. Smaller shifts generally make these artifacts less noticeable. The first and last frames can match because the camera motion is a loop.

## 8. Contributions and credits

| Member | Contribution |
|---|---|
| Akshar Patel | Depth model integration, normalization, refinement, depth checks, tests, and depth evaluation |
| Nikhil Thomas | Subject segmentation, depth-aware portrait rendering, mask refinement, tests, and portrait evaluation |
| Zunaid Ahmed | Parallax warping, camera motion, occlusion handling, pipeline/CLI integration, tests, and parallax/full-pipeline evaluation |
| Alexander Lauinger | Hole cleanup, background reconstruction, inpainting, animation export, validation, and inpainting evaluation |

We use the pretrained [Depth Anything V2 Small model](https://github.com/DepthAnything/Depth-Anything-V2) (Yang et al., NeurIPS 2024, Apache-2.0) and the libraries listed in `requirements.txt`. Our background reconstruction was inspired by Shih et al., *3D Photography using Context-aware Layered Depth Inpainting* (CVPR 2020). The OpenCV Telea baseline is based on A. Telea, *An Image Inpainting Technique Based on the Fast Marching Method* (2004). See the final report and [`LICENSES_AND_CREDITS.md`](LICENSES_AND_CREDITS.md) for additional sources and image attribution.
