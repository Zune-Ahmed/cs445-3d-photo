from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np


def prepare_frames(frames) -> list[np.ndarray]:
    frames = list(frames)
    if not frames:
        raise ValueError("frames is empty")
    h, w = None, None
    for i, f in enumerate(frames):
        if not isinstance(f, np.ndarray) or f.ndim != 3 or f.shape[2] != 3:
            raise ValueError(f"frame {i} must be an (H, W, 3) array, got {getattr(f, 'shape', None)}")
        if f.dtype != np.uint8:
            raise ValueError(f"frame {i} must be uint8 RGB, got {f.dtype}")
        if h is None:
            h, w = f.shape[:2]
        elif f.shape[:2] != (h, w):
            raise ValueError(f"frame {i} is {f.shape[:2]}, expected {(h, w)} like frame 0")
    if h < 2 or w < 2:
        raise ValueError(f"frames are too small: {(h, w)}")
    h2, w2 = h - h % 2, w - w % 2
    return [np.ascontiguousarray(f[:h2, :w2]) for f in frames]


def export_animation(frames, output_path, fps: float = 24, crf: int = 18) -> Path:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix not in (".mp4", ".gif"):
        raise ValueError(f"output must be .mp4 or .gif, got {path.name}")
    frames = prepare_frames(frames)
    path.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".gif":
        _write_gif(frames, path, fps)
        return path
    try:
        _write_mp4(frames, path, fps, crf)
        return path
    except Exception as err:
        fallback = path.with_suffix(".gif")
        warnings.warn(f"MP4 export failed ({err}); wrote {fallback.name} instead")
        _write_gif(frames, fallback, fps)
        return fallback


def _write_mp4(frames: list[np.ndarray], path: Path, fps: float, crf: int) -> None:
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(
        str(path), (w, h), fps=fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=1, quality=None, output_params=["-preset", "veryfast", "-crf", str(crf)],
        ffmpeg_log_level="error",
    )
    writer.send(None)
    for f in frames:
        writer.send(f)
    writer.close()


def _write_gif(frames: list[np.ndarray], path: Path, fps: float) -> None:
    from PIL import Image

    images = [Image.fromarray(f) for f in frames]
    duration_ms = max(20, int(round(100 / fps)) * 10)
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)


def read_animation(path) -> tuple[list[np.ndarray], float]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        w, h = meta["size"]
        frames = [np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy() for buf in reader]
        return frames, float(meta["fps"])
    if suffix == ".gif":
        from PIL import Image, ImageSequence

        with Image.open(path) as im:
            duration = im.info.get("duration", 0)
            frames = [np.array(fr.convert("RGB")) for fr in ImageSequence.Iterator(im)]
        return frames, (1000.0 / duration if duration else 0.0)
    raise ValueError(f"unsupported file type: {path.name}")


def check_frames(frames, hole_masks=None, hole_value=(0, 0, 0)) -> dict:
    frames = list(frames)
    report = {"frames": len(frames), "shape": None, "problems": [],
              "unfilled_hole_px": [], "duplicate_pairs": []}
    if not frames:
        report["problems"].append("no frames")
        return report
    report["shape"] = tuple(frames[0].shape)
    for i, f in enumerate(frames):
        if f.shape != frames[0].shape:
            report["problems"].append(f"frame {i} shape {f.shape} != {frames[0].shape}")
        if f.dtype != np.uint8:
            report["problems"].append(f"frame {i} dtype {f.dtype}")
    if hole_masks is not None:
        hole_masks = list(hole_masks)
        if len(hole_masks) != len(frames):
            report["problems"].append(f"{len(hole_masks)} hole masks for {len(frames)} frames")
        for i, (f, m) in enumerate(zip(frames, hole_masks)):
            n = int(((f == np.asarray(hole_value, np.uint8)).all(axis=-1) & m).sum()) if f.shape[:2] == m.shape else -1
            report["unfilled_hole_px"].append(n)
            if n:
                report["problems"].append(f"frame {i}: {n} hole pixels still {tuple(hole_value)}")
    for i in range(1, len(frames)):
        if frames[i].shape == frames[i - 1].shape and np.array_equal(frames[i], frames[i - 1]):
            report["duplicate_pairs"].append((i - 1, i))
    report["ok"] = not report["problems"]
    return report
