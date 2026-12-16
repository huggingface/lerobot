# 用途  用合成帧和模拟手动确认验证双摄录像、时间配对和预览控制。
# 环境  仓库根目录，conda activate dualarmlab
# 入口  用 pytest 运行，不直接启动摄像头。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_video.py
# 说明  不访问相机或串口。测试视频写到 pytest 临时目录。
"""Offline video recording and composition checks."""

import csv
import json
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import compose_video as compose, record_video as recorder, so101, video_stats

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


@pytest.mark.parametrize(("answer", "calls"), [("y", 1), ("Y", 1), ("", 0), ("no", 0)])
def test_manual_start(monkeypatch: pytest.MonkeyPatch, answer: str, calls: int) -> None:
    launch = Mock()
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    recorder.confirm_teleop(lambda: True, launch)
    assert launch.call_count == calls


def test_confirmation_without_preview(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launch = Mock()
    monkeypatch.setattr("builtins.input", lambda _: "no")
    recorder.confirm_teleop(lambda: True, launch, preview=False)
    output = capsys.readouterr().out
    assert "关闭预览" in output and "左侧" not in output and "手机" not in output
    launch.assert_not_called()


@pytest.mark.parametrize("status", [[False], [True, False]])
def test_no_launch_on_capture_failure(monkeypatch: pytest.MonkeyPatch, status: list[bool]) -> None:
    launch = Mock()
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(RuntimeError, match="未启动遥操"):
        recorder.confirm_teleop(Mock(side_effect=status), launch)
    launch.assert_not_called()


def test_resolve_configured_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recorder, "local_camera_paths", lambda: {})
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


def test_measurement_only_does_not_create_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    cameras = {
        name: SimpleNamespace(frame_lock=Lock(), latest_timestamp=100.0, latest_frame=image, fps=30)
        for name in ("top", "wrist")
    }
    clock = SimpleNamespace(now=100.0, index=0)
    heartbeat = SimpleNamespace(value=0.0)

    def advance(timeout: float) -> None:
        clock.index += 1
        clock.now = 100 + clock.index / 30
        for cam in cameras.values():
            cam.latest_timestamp = clock.now
        assert clock.index <= 91

    monkeypatch.setattr(recorder, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(recorder, "video_writer", Mock(side_effect=AssertionError("unexpected encoder")))
    stop = SimpleNamespace(is_set=lambda: False, wait=advance)
    recorder.record(cameras, tmp_path, stop, heartbeat, preview=False, measure_only=True, seconds=3)
    assert heartbeat.value > 102 and not list(tmp_path.glob("*.mp4"))
    with (tmp_path / "时间戳.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 89 * 2
    assert int(rows[0]["主机可用时间_ns"]) == 100_033_333_333
    assert all(not row["原片时间_秒"] for row in rows)


def test_camera_failure_closes_both(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = Mock(), Mock()
    second.async_read.side_effect = TimeoutError
    monkeypatch.setattr(recorder, "OpenCVCamera", Mock(side_effect=[first, second]))
    with pytest.raises(TimeoutError, match="腕摄"), recorder.open_cameras({"top": Mock(), "wrist": Mock()}):
        pytest.fail("both cameras must have fresh frames")
    for camera in (first, second):
        camera.async_read.assert_called_once_with(timeout_ms=6000)
        camera.disconnect.assert_called_once()


def test_video_cli_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    video = Mock()
    monkeypatch.setattr(recorder, "run", video)
    so101.main(["video", "--measure-only", "--no-preview", "--seconds", "60"])
    args = video.call_args.args[0]
    assert args.no_preview and args.measure_only and args.seconds == 60 and not args.teleop
    so101.main(["video", "--teleop"])
    assert video.call_args.args[0].teleop


def test_video_pairing_uses_prior_frame_and_first_cycle(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # 第一窗 10 ms 的腕摄还未到，第二窗 43.333333 ms 应复用主摄。第三窗首周期写入失败。
    path = tmp_path / "时间戳.csv"
    path.write_text(
        "机位,帧序号,收到画面_相对秒,原片时间_秒,主机可用时间_ns\n"
        "主摄,0,0.009,,9000000\n腕摄,0,0.011,,11000000\n腕摄,1,0.040,,40000000\n"
        "主摄,1,0.044,,44000000\n主摄,2,0.078,,78000000\n腕摄,2,0.080,,80000000\n"
        "主摄,3,0.140,,140000000\n腕摄,3,0.141,,141000000\n"
    )
    log = tmp_path / "motions.jsonl"
    rows = [
        {"event": "frame", "write_ok": i != 2, "t_obs_ns": t}
        for i, t in enumerate([10_000_000, 43_333_333, 77_000_000, 93_000_000, 145_000_000])
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    so101.main(["video", "--report", str(tmp_path), "--motion-log", str(log)])
    out = capsys.readouterr().out
    assert "主摄  配对 3/3  重复 1  超过一帧周期 1" in out
    assert "腕摄  配对 2/3  重复 0" in out
    assert "30 Hz 空窗 1  首周期未成功 1 窗" in out
    assert "同一观测时刻双摄时差" in out and "最大 31.0 ms" in out
    assert "间隔 >50 ms 共 1 次" in out


def test_legacy_video_timing_and_invalid_rows(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    timing = tmp_path / "时间戳.csv"
    original = (
        "机位,帧序号,收到画面_相对秒,原片时间_秒\n主摄,0,0,0\n腕摄,0,0,0\n"
        "主摄,1,0.033333,0.033333\n腕摄,1,0.066667,0.066667\n"
    )
    timing.write_text(original)
    with pytest.raises(ValueError, match="旧录像"):
        video_stats.report(tmp_path, tmp_path / "missing.jsonl")
    results = capsys.readouterr().out
    assert "30.00 FPS" in results and "15.00 FPS" in results
    timing.write_text(original + "腕摄,2,0.01,\n")
    with pytest.raises(ValueError, match="倒序"):
        video_stats.report(tmp_path)


def test_video_local_camera_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    top = "/dev/v4l/by-path/test-top-video-index0"
    wrist = "/dev/v4l/by-path/test-wrist-video-index0"
    monkeypatch.setattr(recorder, "local_camera_paths", lambda: {"wrist": wrist})
    with pytest.raises(ValueError, match="单摄"):
        recorder.camera_specs(recorder.CONFIG)
    monkeypatch.setattr(recorder, "local_camera_paths", lambda: {"wrist": wrist, "top": top})
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(
        Path, "resolve", lambda path: Path({wrist: "/dev/video0", top: "/dev/video2"}[str(path)])
    )
    specs = recorder.camera_specs(recorder.CONFIG)
    assert specs["wrist"].index_or_path == 0 and specs["top"].index_or_path == 2
