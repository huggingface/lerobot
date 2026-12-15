# 用途  离线验证 SO-101 入口、LeRobot 数据回读、ACT 训练参数和策略超时处理。
# 环境  在仓库根目录激活含 dataset 和测试依赖的 dualarmlab 环境。
# 入口  用 pytest 运行，测试只在临时目录生成合成样本，不连接设备。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_pipeline.py
# 说明  测试中的训练进程和策略输出使用模拟对象，无需权重和 GPU。
"""Checks for the project CLI and dataset/policy boundary."""

import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import interface, rollout, so101, training

pytestmark = pytest.mark.dataset


@pytest.fixture
def demo(tmp_path: Path) -> Path:
    pytest.importorskip("datasets")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "demo"
    vector = {"shape": (6,), "dtype": "float32", "names": list(interface.AXES)}
    image = {"shape": interface.IMAGE_SHAPE, "dtype": "image", "names": ["height", "width", "channels"]}
    features = {"action": vector, "observation.state": vector, **dict.fromkeys(interface.IMAGE_KEYS, image)}
    dataset = LeRobotDataset.create(
        "local/demo",
        fps=30,
        features=features,
        root=root,
        robot_type="so_follower",
        use_videos=False,
        video_backend="pyav",
    )
    task = interface.configured_task()
    for ep in (0, 1):
        for i in range(3):
            pos = np.asarray([ep, 2, 3, 4, 5, 50 + i], dtype=np.float32)
            img = np.full(interface.IMAGE_SHAPE, ep * 10 + i, dtype=np.uint8)
            dataset.add_frame(
                {
                    "action": pos,
                    "observation.state": pos - 1,
                    "task": task,
                    "observation.images.top": img,
                    "observation.images.wrist": 255 - img,
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return root


def test_local_second_episode_uses_intent_and_order(demo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests = rollout.load_episode(demo, 1)
    assert len(requests) == 3
    assert list(requests[0]) == list(interface.JOINTS)
    assert list(requests[-1].values()) == [1, 2, 3, 4, 5, 52]
    execute = Mock(side_effect=AssertionError("unexpected hardware request"))
    monkeypatch.setattr(rollout, "_execute", execute)
    so101.main(["replay", "--root", str(demo), "--episode", "1"])
    execute.assert_not_called()
    for episode in (-1, 2):
        with pytest.raises(ValueError, match="编号"):
            rollout.load_episode(demo, episode)


def test_interface_rejects_wrong_shape_fps_order_and_missing_view(demo: Path) -> None:
    path = demo / "meta/info.json"
    original = path.read_text()
    for mutation in ("fps", "state", "action", "wrist", "extra", "shape"):
        info = json.loads(original)
        features = info["features"]
        if mutation == "fps":
            info["fps"] = 15
        elif mutation == "state":
            features["observation.state"]["names"].reverse()
        elif mutation == "action":
            features["action"]["names"][0] = "wrong"
        elif mutation == "wrist":
            del features["observation.images.wrist"]
        elif mutation == "extra":
            features["observation.images.third"] = features["observation.images.top"]
        else:
            features["observation.images.top"]["shape"] = [640, 480, 3]
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError):
            interface.dataset_info(demo)


def test_local_training_plan_and_exit_code(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launch = Mock(return_value=SimpleNamespace(returncode=8))
    monkeypatch.setattr(training.subprocess, "run", launch)
    out = tmp_path / "out with spaces"
    args = [
        "train",
        "--root",
        str(demo),
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--steps",
        "1",
        "--batch-size",
        "1",
        "--output-dir",
        str(out),
    ]
    so101.main([*args, "--dry-run"])
    output = capsys.readouterr().out
    assert interface.configured_task() in output and "与当前试录配置不同" not in output
    launch.assert_not_called()
    assert not out.exists()
    with pytest.raises(SystemExit) as error:
        so101.main(args)
    assert error.value.code == 8
    command = launch.call_args.args[0]
    assert command[:3] == [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    assert {
        "--policy.type=act",
        "--steps=1",
        "--batch_size=1",
        "--num_workers=0",
        "--save_freq=1",
        "--policy.push_to_hub=false",
        "--save_checkpoint_to_hub=false",
        "--trackio.enable=false",
        "--policy.device=cpu",
        f"--output_dir={out}",
        f"--dataset.root={demo}",
    } <= set(command)
    assert launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    for extra in (["--steps", "0"], ["--batch-size", "10"], ["--output-dir", str(demo / "bad")]):
        with pytest.raises(SystemExit):
            so101.main([*args, *extra])
    out.mkdir()
    with pytest.raises(SystemExit):
        so101.main(args)
    launch.assert_called_once()


def test_historical_task_is_reported_without_relabelling(
    demo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    expected = interface.configured_task()
    meta = demo / "meta/tasks.parquet"
    original = meta.read_bytes()
    monkeypatch.setattr(interface, "configured_task", lambda: "Another task")
    so101.main(["train", "--root", str(demo), "--dry-run"])
    so101.main(["replay", "--root", str(demo), "--episode", "0"])
    output = capsys.readouterr().out
    assert output.count("与当前试录配置不同") == 2
    assert output.count(expected) == 2
    assert meta.read_bytes() == original


def test_checkpoints_keep_the_same_contract_and_reject_wrong_order(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    tasks = [interface.configured_task()]
    with pytest.raises(RuntimeError, match="没有找到模型"):
        training.export_interface(tmp_path, tasks)
    for number in ("000001", "000002"):
        model = root / number / "pretrained_model"
        model.mkdir(parents=True)
        (model / "config.json").write_text('{"type":"act"}')
        (model / "model.safetensors").touch()
        (model / "policy_preprocessor.json").write_text('{"steps":[]}')
        (model / "policy_postprocessor.json").write_text('{"steps":[{"state_file":"missing.safetensors"}]}')
    (root / "last").symlink_to("000002", target_is_directory=True)
    training.export_interface(tmp_path, tasks)
    for number in ("000001", "000002", "last"):
        model = root / number / "pretrained_model"
        payload = interface.read_json(model / interface.MODEL_INTERFACE)
        assert payload == {**interface.model_interface(), "training_tasks": tasks}
        assert payload["units"] == ["degree"] * 5 + ["percent_open"]
        assert payload["fps"] == 30
        assert payload["state_and_action_names"] == list(interface.AXES)
    with pytest.raises(ValueError, match="处理器状态"):
        rollout.load_policy(model, "cpu")
    for key, mismatch in (
        ("fps", 15),
        ("state_and_action_names", list(reversed(interface.AXES))),
        ("units", ["radian"] * 6),
        ("action", "delta"),
    ):
        (model / interface.MODEL_INTERFACE).write_text(json.dumps({**payload, key: mismatch}))
        with pytest.raises(ValueError, match="模型接口"):
            rollout.load_policy(model, "cpu")


@pytest.mark.parametrize(
    "args",
    [
        "video --teleop --seconds 60",
        "video --teleop --measure-only",
        "video --report foo --teleop",
        "video --seconds 0",
        "video --motion-log foo",
        "rollout --policy foo --execute",
        "rollout --policy foo --seconds 1",
        "rollout --policy foo --execute --seconds -1",
        "rollout --policy foo --ex --seconds 1",
        "rollout --policy foo --samples 0",
        "replay --root foo --episode 1 --ex",
        "replay --root missing",
        "record",
        "sim check",
        "dataset-check",
        "evaluate",
    ],
)
def test_incomplete_or_reserved_commands_do_not_run(args: str) -> None:
    with pytest.raises(SystemExit) as error:
        so101.main(args.split())
    assert error.value.code == 2


@pytest.mark.parametrize("answer", [None, "no", "yes", "y"])
def test_no_implicit_hardware_confirmation(
    answer: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(rollout, "load_episode", lambda *_: [dict.fromkeys(interface.JOINTS, 0.0)])
    monkeypatch.setattr("sys.stdin.isatty", lambda: answer is not None)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    args = ["replay", "--root", str(tmp_path), "--episode", "0", "--execute"]
    if answer is None:
        with pytest.raises(SystemExit) as error:
            so101.main(args)
        assert error.value.code == 1
    else:
        so101.main(args)


def test_offline_policy_does_not_open_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Mock()
    engine.get_action.return_value = np.arange(6, dtype=np.float32)
    execute = Mock(side_effect=AssertionError("unexpected hardware request"))
    monkeypatch.setattr(rollout, "_execute", execute)
    monkeypatch.setattr(rollout, "load_policy", lambda *_: engine)
    so101.main(["rollout", "--policy", "model", "--samples", "3"])
    execute.assert_not_called()
    assert engine.get_action.call_count == 4
    assert engine.reset.call_count == 2
    engine.stop.assert_called_once()
    frame = engine.get_action.call_args.args[0]
    assert frame["observation.state"].shape == (6,)
    for key in interface.IMAGE_KEYS:
        assert frame[key].dtype == np.uint8 and frame[key].shape == (480, 640, 3)


@pytest.mark.parametrize("values", [[1, 2], [0, 0, 0, 0, 0, 101], [float("nan")] * 6, [1e9] * 6])
def test_reject_bad_requests(values: list[float]) -> None:
    with pytest.raises(ValueError):
        interface.action_request(values)


def test_failed_inference_and_unbounded_queue_are_not_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock(return_value=1_050_000_000)
    monkeypatch.setattr(rollout, "time", SimpleNamespace(perf_counter_ns=clock))
    cameras = {
        key: SimpleNamespace(
            frame_lock=Lock(),
            latest_timestamp=1.0,
            latest_frame=np.zeros(interface.IMAGE_SHAPE, dtype=np.uint8),
        )
        for key in interface.VIEWS
    }
    engine = Mock()
    engine.get_action.return_value = np.array([1, 2, 3, 4, 5, 50])
    with ThreadPoolExecutor(max_workers=1) as worker:
        source = rollout.PolicyRequests(engine, cameras, worker, 0.2)
        first = source.first_request([0.0] * 6)
        assert first["gripper"] == 50
        blocked = Future()
        source.pending = blocked
        trace = {"t_state_ns": clock()}
        for _ in range(5):
            assert source.current([0.0] * 6, trace, update=True) == first
        assert trace["top_ns"] == 1_000_000_000
        engine.get_action.assert_called_once()
        clock.return_value = 1_200_000_001
        with pytest.raises(RuntimeError, match="过期"):
            source.current([0.0] * 6, trace, update=False)
        blocked.set_exception(ValueError("策略输出无效"))
        with pytest.raises(ValueError, match="策略输出无效"):
            source.current([0.0] * 6, trace, update=True)
        with pytest.raises(RuntimeError, match="过期"):
            source.first_request([0.0] * 6)
        cameras["wrist"].latest_frame = None
        with pytest.raises(RuntimeError, match="wrist"):
            source.first_request([0.0] * 6)
