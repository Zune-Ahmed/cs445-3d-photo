from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.video import check_animation, check_frames

STILLS = ["original.png", "depth.png", "alpha.png", "portrait.png", "comparison.png"]


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "numpy": np.__version__, "opencv": cv2.__version__}
    try:
        import imageio_ffmpeg
        env["imageio_ffmpeg"] = imageio_ffmpeg.__version__
        out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"], capture_output=True, text=True, timeout=20)
        env["ffmpeg"] = out.stdout.splitlines()[0] if out.stdout else "unknown"
    except Exception as err:
        env["ffmpeg"] = f"unavailable ({err})"
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, timeout=20).stdout.strip()
        env["git_commit"] = (commit + (" (uncommitted changes)" if dirty else "")) if commit else "unknown"
    except Exception:
        env["git_commit"] = "unknown"
    return env


def run_tests() -> dict:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
    return {"command": "python -m pytest -q", "exit_code": out.returncode, "summary": lines[-1] if lines else ""}


def validate(folder: Path) -> dict:
    problems, warnings = [], []
    report: dict = {"folder": str(folder), "checked_at": dt.datetime.now().isoformat(timespec="seconds")}

    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not meta:
        problems.append("metadata.json missing or empty")
    report["metadata"] = meta

    for name in STILLS:
        if not (folder / name).exists():
            problems.append(f"{name} missing")

    frame_paths = sorted((folder / "frames").glob("frame_*.png"))
    hole_paths = sorted((folder / "holes").glob("holes_*.png"))
    frames = [read_rgb(p) for p in frame_paths]
    holes = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127 for p in hole_paths]
    report["frame_files"] = len(frames)
    report["hole_files"] = len(holes)
    if not frames:
        problems.append("no frames in frames/")
    if meta.get("frames") is not None and meta["frames"] != len(frames):
        problems.append(f"metadata says {meta['frames']} frames, found {len(frames)} frame files")
    if len(holes) != len(frames):
        problems.append(f"{len(holes)} hole masks for {len(frames)} frames")

    if frames:
        h, w = frames[0].shape[:2]
        report["frame_size_hw"] = [h, w]
        if h % 2 or w % 2:
            warnings.append(f"frame size {h}x{w} is odd; the MP4 will be cropped by one pixel")
        original = folder / "original.png"
        if original.exists() and read_rgb(original).shape[:2] != (h, w):
            problems.append("original.png size differs from the frames")

        fc = check_frames(frames, holes if len(holes) == len(frames) else None, loop=True)
        problems += [p for p in fc["problems"] if "still" not in p]
        warnings += fc["warnings"]
        report["duplicate_pairs"] = fc["duplicate_pairs"]

        if len(holes) == len(frames):
            hole_px = int(sum(int(m.sum()) for m in holes))
            report["hole_px_total"] = hole_px
            report["hole_fraction_mean"] = round(float(np.mean([m.mean() for m in holes])), 5)
            report["hole_fraction_max"] = round(float(max(m.mean() for m in holes)), 5)
            if meta.get("missing_pixels") is not None and meta["missing_pixels"] != hole_px:
                problems.append(f"metadata missing_pixels {meta['missing_pixels']} != {hole_px} in hole masks")
            black_in = sum(int(((f == 0).all(-1) & m).sum()) for f, m in zip(frames, holes))
            black_out = sum(int(((f == 0).all(-1) & ~m).sum()) for f, m in zip(frames, holes))
            out_px = sum(int((~m).sum()) for m in holes)
            rate_in = black_in / hole_px if hole_px else 0.0
            rate_out = black_out / out_px if out_px else 0.0
            report["black_px_in_holes"] = black_in
            report["black_rate_in_holes"] = round(rate_in, 5)
            report["black_rate_elsewhere"] = round(rate_out, 5)
            if hole_px and rate_in > max(0.05, 5 * rate_out):
                problems.append(f"{black_in} pure-black pixels inside holes ({rate_in:.1%}, vs {rate_out:.2%} elsewhere): "
                                "holes may be unfilled")

    video = folder / Path(meta.get("video", "parallax.mp4")).name
    if not video.exists():
        gif = video.with_suffix(".gif")
        video = gif if gif.exists() else video
    va = check_animation(video, frames=frames or None, fps=meta.get("fps"))
    report["video"] = {k: v for k, v in va.items() if k not in ("problems", "warnings")}
    problems += [f"video: {p}" for p in va["problems"]]
    warnings += [f"video: {w}" for w in va["warnings"]]

    report["problems"] = problems
    report["warnings"] = warnings
    report["ok"] = not problems
    return report


def to_markdown(reports: list[dict], env: dict, tests: dict | None) -> str:
    lines = ["# Output validation log", "", f"Checked: {reports[0]['checked_at'] if reports else ''}", "",
             "## Environment", ""]
    lines += [f"- {k}: {v}" for k, v in env.items()]
    if tests:
        lines += ["", "## Tests", "", f"- `{tests['command']}` -> {tests['summary']} (exit {tests['exit_code']})"]
    for r in reports:
        m = r.get("metadata", {})
        v = r.get("video", {})
        lines += ["", f"## {r['folder']}", "",
                  f"- Result: {'PASS' if r['ok'] else 'FAIL'}",
                  f"- Input: {m.get('input', '?')}, fill: {m.get('inpaint', '?')}, depth: {m.get('depth_source', '?')}",
                  f"- Frames: {r.get('frame_files')} files, metadata {m.get('frames')}, video {v.get('frames_in_file')} "
                  f"at {v.get('fps_in_file')} fps, size {v.get('size_hw')}",
                  f"- Holes: mean {r.get('hole_fraction_mean', 0):.2%}, max {r.get('hole_fraction_max', 0):.2%} of each frame",
                  f"- Pure-black pixels in holes: {r.get('black_px_in_holes')} "
                  f"({r.get('black_rate_in_holes', 0):.2%} vs {r.get('black_rate_elsewhere', 0):.2%} elsewhere)",
                  f"- Video vs saved frames: max mean abs difference {v.get('mean_abs_error_max')}",
                  f"- Runtime: {m.get('runtime_s')} s"]
        lines += [f"- Problem: {p}" for p in r["problems"]]
        lines += [f"- Warning: {w}" for w in r["warnings"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="output folders written by python -m src.main")
    ap.add_argument("--log", default="outputs/validation", help="folder for validation.json and validation.md")
    ap.add_argument("--run-tests", action="store_true", help="also run the test suite and record the result")
    args = ap.parse_args(argv)

    reports = [validate(Path(f)) for f in args.folders]
    env = environment()
    tests = run_tests() if args.run_tests else None
    log = Path(args.log)
    log.mkdir(parents=True, exist_ok=True)
    (log / "validation.json").write_text(json.dumps({"environment": env, "tests": tests, "runs": reports},
                                                    indent=2, default=str))
    (log / "validation.md").write_text(to_markdown(reports, env, tests))

    for r in reports:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['folder']}")
        for p in r["problems"]:
            print(f"    problem: {p}")
        for w in r["warnings"]:
            print(f"    warning: {w}")
    if tests:
        print(f"tests: {tests['summary']}")
    print(f"log: {log / 'validation.md'}")
    ok = all(r["ok"] for r in reports) and (tests is None or tests["exit_code"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
