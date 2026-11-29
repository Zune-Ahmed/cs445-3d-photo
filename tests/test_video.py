import numpy as np
import pytest

from src.video import check_animation, check_frames, export_animation, prepare_frames, read_animation


def ramp_frames(n=12, h=48, w=64):
    return [np.full((h, w, 3), 10 + 20 * i, np.uint8) for i in range(n)]


@pytest.mark.parametrize("ext", ["mp4", "gif"])
def test_round_trip_keeps_count_size_and_order(tmp_path, ext):
    frames = ramp_frames()
    path = export_animation(frames, tmp_path / f"clip.{ext}", fps=24)
    assert path.suffix == f".{ext}" and path.exists()
    back, fps = read_animation(path)
    assert len(back) == len(frames)
    assert all(b.shape == frames[0].shape for b in back)
    means = [float(b.mean()) for b in back]
    assert all(abs(m - float(f.mean())) < 4 for m, f in zip(means, frames))
    assert all(b < a for a, b in zip(means[1:], means[:-1]))
    assert fps == pytest.approx(24 if ext == "mp4" else 25, abs=0.01)


def test_odd_size_is_cropped_to_even(tmp_path):
    frames = ramp_frames(4, h=53, w=81)
    assert prepare_frames(frames)[0].shape == (52, 80, 3)
    back, _ = read_animation(export_animation(frames, tmp_path / "odd.mp4"))
    assert back[0].shape == (52, 80, 3)


def test_moving_square_positions_survive_encoding(tmp_path):
    frames = []
    for i in range(10):
        f = np.zeros((64, 96, 3), np.uint8)
        f[20:44, 4 + 6 * i:28 + 6 * i] = 255
        frames.append(f)
    back, _ = read_animation(export_animation(frames, tmp_path / "square.mp4"))
    centres = [float(np.nonzero(b[20:44, :, 0].mean(axis=0) > 128)[0].mean()) for b in back]
    assert np.allclose(np.diff(centres), 6, atol=1)


def test_rejects_bad_input(tmp_path):
    good = ramp_frames(2)
    with pytest.raises(ValueError):
        export_animation([], tmp_path / "x.mp4")
    with pytest.raises(ValueError):
        export_animation([good[0], good[1][:-2]], tmp_path / "x.mp4")
    with pytest.raises(ValueError):
        export_animation([f.astype(np.float32) for f in good], tmp_path / "x.mp4")
    with pytest.raises(ValueError):
        export_animation(good, tmp_path / "x.avi")
    with pytest.raises(ValueError):
        export_animation(good, tmp_path / "x.mp4", fps=0)


def test_falls_back_to_gif_when_mp4_fails(tmp_path, monkeypatch):
    import src.video as video

    def broken(*args, **kwargs):
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr(video, "_write_mp4", broken)
    with pytest.warns(UserWarning):
        path = video.export_animation(ramp_frames(3), tmp_path / "clip.mp4")
    assert path.suffix == ".gif" and path.exists()


def test_check_frames_finds_duplicates_and_black_holes():
    frames = ramp_frames(4)
    assert check_frames(frames)["ok"]
    assert check_frames(frames + [frames[-1].copy()])["duplicate_pairs"] == [(3, 4)]

    masks = [np.zeros(frames[0].shape[:2], bool) for _ in frames]
    masks[2][5:8, 5:8] = True
    frames[2][5:7, 5:8] = 0
    report = check_frames(frames, masks)
    assert not report["ok"]
    assert report["unfilled_hole_px"] == [0, 0, 6, 0]


def test_check_frames_flags_shape_mismatch():
    frames = ramp_frames(3)
    frames[1] = frames[1][:-1]
    assert not check_frames(frames)["ok"]


def test_check_frames_with_sentinel_ignores_real_black():
    frame = np.zeros((10, 12, 3), np.uint8)
    mask = np.zeros((10, 12), bool)
    mask[2:4, 2:4] = True
    assert check_frames([frame], [mask], hole_value=(255, 0, 255))["ok"]
    frame[2, 2] = (255, 0, 255)
    assert check_frames([frame], [mask], hole_value=(255, 0, 255))["unfilled_hole_px"] == [1]



def square_frames(n=10):
    frames = []
    for i in range(n):
        f = np.zeros((64, 96, 3), np.uint8)
        f[20:44, 4 + 6 * i:28 + 6 * i] = 255
        frames.append(f)
    return frames


def test_check_frames_loop_seam_warning():
    frames = ramp_frames(4)
    assert not check_frames(frames, loop=True)["warnings"]
    looped = frames + [frames[0].copy()]
    report = check_frames(looped, loop=True)
    assert report["ok"] and report["warnings"]


def test_check_animation_passes_good_video(tmp_path):
    frames = square_frames()
    path = export_animation(frames, tmp_path / "ok.mp4", fps=12)
    report = check_animation(path, frames=frames, fps=12)
    assert report["ok"], report["problems"]
    assert report["frames_in_file"] == 10 and report["fps_in_file"] == 12


def test_check_animation_catches_wrong_fps_count_and_order(tmp_path):
    frames = square_frames()
    path = export_animation(frames, tmp_path / "a.mp4", fps=24)
    assert not check_animation(path, frames=frames, fps=12)["ok"]
    assert not check_animation(path, frames=frames[:-1], fps=24)["ok"]
    swapped = frames.copy()
    swapped[4], swapped[5] = swapped[5], swapped[4]
    report = check_animation(path, frames=swapped, fps=24)
    assert not report["ok"] and any("order" in p for p in report["problems"])


def test_check_animation_missing_file(tmp_path):
    assert not check_animation(tmp_path / "nope.mp4")["ok"]
