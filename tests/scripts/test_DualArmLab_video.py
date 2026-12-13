# 用途  用合成帧和模拟手动确认验证比赛录像，不打开任何设备。
# 环境  仓库根目录，conda activate dualarmlab
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_video.py
"""Offline video recording and composition checks."""

import csv
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import compose_video as compose, record_video as recorder

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


@pytest.mark.parametrize(("answer", "calls"), [("y", 1), ("Y", 1), ("", 0), ("no", 0)])
def test_manual_start(monkeypatch: pytest.MonkeyPatch, answer: str, calls: int) -> None:
    launch = Mock()
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    recorder.confirm_teleop(lambda: True, launch)
    assert launch.call_count == calls


@pytest.mark.parametrize("status", [[False], [True, False]])
def test_no_launch_on_capture_failure(monkeypatch: pytest.MonkeyPatch, status: list[bool]) -> None:
    launch = Mock()
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(RuntimeError, match="未启动遥操"):
        recorder.confirm_teleop(Mock(side_effect=status), launch)
    launch.assert_not_called()


def test_resolve_configured_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(
        Path, "resolve", lambda path: Path("/dev/video12" if "Sonix" in path.name else "/dev/video4")
    )
    specs = recorder.camera_specs(recorder.CONFIG)
    assert specs["wrist"].index_or_path == 12
    assert specs["top"].index_or_path == 4
    monkeypatch.setattr(Path, "resolve", lambda path: Path("/dev/video4"))
    with pytest.raises(ValueError, match="同一相机"):
        recorder.camera_specs(recorder.CONFIG)
    monkeypatch.setattr(Path, "is_char_device", lambda path: False)
    with pytest.raises(ValueError, match="未找到"):
        recorder.camera_specs(recorder.CONFIG)


def test_record_two_clocks_and_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("H.264 encoder unavailable")
    cams = {}
    for key, color in (("wrist", (250, 0, 0)), ("top", (0, 0, 250))):
        image = np.full((48, 64, 3), color, dtype=np.uint8)
        cams[key] = SimpleNamespace(
            frame_lock=Lock(),
            latest_timestamp=100.0,
            latest_frame=image,
            read_latest=Mock(return_value=image),
            fps=30,
        )
    clock = SimpleNamespace(now=100.0, frame=0)
    heartbeat = SimpleNamespace(value=0.0)

    def advance(timeout: float) -> None:
        clock.frame += 1
        clock.now = 100.0 + clock.frame / 30
        for key, cam in cams.items():
            # 腕摄中途漏掉一帧，末尾仍须与主摄保持同一时间。
            if key != "wrist" or clock.frame != 21:
                cam.latest_timestamp = clock.now
        if clock.frame <= 31:
            assert heartbeat.value == 0.0

    monkeypatch.setattr(recorder, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    stop = SimpleNamespace(is_set=lambda: clock.frame > 65, wait=advance)
    recorder.record(cams, tmp_path, stop, heartbeat, preview=False)
    assert heartbeat.value == pytest.approx(100.0 + 65 / 30)
    with (tmp_path / "时间戳.csv").open(encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream))) == 129
    for key, count, channel in (("top", 65, 2), ("wrist", 64, 0)):
        with av.open(str(tmp_path / f"{key}.mp4")) as source:
            frames = list(source.decode(video=0))
        assert len(frames) == count
        assert frames[0].time == 0
        assert frames[-1].time == pytest.approx(65 / 30, abs=0.001)
        assert frames[0].to_ndarray(format="rgb24")[:, :, channel].mean() > 220


def test_stale_input_aborts_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cam = SimpleNamespace(
        frame_lock=Lock(),
        latest_timestamp=1,
        latest_frame=np.zeros((48, 64, 3), dtype=np.uint8),
        read_latest=Mock(return_value=np.zeros((48, 64, 3), dtype=np.uint8)),
        fps=30,
    )
    monkeypatch.setattr(recorder, "video_writer", Mock(return_value=nullcontext()))
    monkeypatch.setattr(recorder, "time", SimpleNamespace(perf_counter=lambda: 5))
    with pytest.raises(RuntimeError, match="没有新画面"):
        recorder.record(
            {"wrist": cam, "top": cam},
            tmp_path,
            SimpleNamespace(is_set=lambda: False),
            SimpleNamespace(value=0.0),
            preview=False,
        )


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), 1.1])
def test_insufficient_video(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    monkeypatch.setattr(compose, "inspect_video", lambda path: {"duration": 31})
    with pytest.raises(ValueError):
        compose.check_source(Path("phone.mov"), seconds)


def test_preserve_existing_video(tmp_path: Path) -> None:
    output = tmp_path / "DualArmLab_三机位_30秒.mp4"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        compose.compose(tmp_path, Path("phone.mov"), 0, 0)
    assert output.read_bytes() == b"existing"
