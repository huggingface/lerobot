# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Recording entry points resolve the writable root before resuming."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset
from lerobot.rollout import context
from lerobot.scripts import lerobot_record
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.feature_utils import hw_to_dataset_features
from tests.mocks.mock_robot import MockRobot, MockRobotConfig
from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("entry_point", [pytest.param("record", marks=pytest.mark.hardware), "rollout"])
@pytest.mark.parametrize("root_kind", ["default", "path", "string", "empty_string"])
def test_recording_resumes_local_dataset(tmp_path, monkeypatch, entry_point, root_kind):
    if entry_point == "record":
        pytest.importorskip("deepdiff", reason="recording compatibility checks require lerobot[hardware]")
    cache_home = tmp_path / "cache"
    repo_id = "user/rollout_resume_20261203_120000"
    root = cache_home / repo_id if root_kind in {"default", "empty_string"} else tmp_path / "custom"
    configured_root = {
        "default": None,
        "path": root,
        "string": str(root),
        "empty_string": "",
    }[root_kind]
    values = [1.0, 2.0, 3.0]
    robot_config = MockRobotConfig(
        calibration_dir=tmp_path / "robot_calibration", random_values=False, static_values=values
    )
    teleop_config = MockTeleopConfig(
        calibration_dir=tmp_path / "teleop_calibration", random_values=False, static_values=values
    )
    robot = MockRobot(robot_config)
    teleop = MockTeleop(teleop_config)
    features = {
        **hw_to_dataset_features(robot.action_features, ACTION),
        **hw_to_dataset_features(robot.observation_features, "observation"),
    }
    source = LeRobotDataset.create(
        repo_id, fps=30, root=root, features=features, robot_type=robot.robot_type, use_videos=False
    )
    for _ in range(2):
        for _ in range(2):
            source.add_frame(
                {
                    ACTION: np.array(values, dtype=np.float32),
                    OBS_STATE: np.array(values, dtype=np.float32),
                    "task": "test",
                }
            )
        source.save_episode()
    source.finalize()

    # These modules resolve the CLI's writable default, not the Hub snapshot cache.
    # raising=False also lets the test expose the failure before the import is added.
    monkeypatch.setattr(lerobot_record, "HF_LEROBOT_HOME", cache_home, raising=False)
    monkeypatch.setattr(context, "HF_LEROBOT_HOME", cache_home, raising=False)
    snapshot_marker = cache_home / "hub" / "snapshot-marker"
    snapshot_marker.parent.mkdir(parents=True)
    snapshot_marker.write_bytes(b"shared cache must not change")
    dataset_config = DatasetRecordConfig(
        repo_id=repo_id,
        root=configured_root,
        single_task="test",
        video=False,
        push_to_hub=False,
        num_episodes=1,
        episode_time_s=0.001,
        reset_time_s=0,
    )
    if entry_point == "record":
        monkeypatch.setattr(lerobot_record, "make_robot_from_config", lambda _: robot)
        monkeypatch.setattr(lerobot_record, "make_teleoperator_from_config", lambda *args, **kwargs: teleop)
        monkeypatch.setattr(
            lerobot_record,
            "init_keyboard_listener",
            lambda *args, **kwargs: (
                None,
                {"stop_recording": False, "rerecord_episode": False, "exit_early": False},
            ),
        )
        cfg = lerobot_record.RecordConfig(
            robot=robot_config, teleop=teleop_config, dataset=dataset_config, resume=True, play_sounds=False
        )
    else:
        cfg = SimpleNamespace(
            dataset=dataset_config, resume=True, fps=30, strategy=SimpleNamespace(extra_dataset_features=dict)
        )

    if root_kind == "empty_string":
        # Even a valid default dataset must not bypass the explicit-root guard.
        with pytest.raises(ValueError, match="requires an explicit 'root'"):
            if entry_point == "record":
                lerobot_record.record(cfg)
            else:
                context._build_rollout_dataset(cfg, robot, dict(features))
        loaded = LeRobotDataset(repo_id, root=root)
        assert loaded.meta.total_episodes == 2 and loaded.meta.total_frames == 4
        assert dataset_config.root == ""
        assert snapshot_marker.read_bytes() == b"shared cache must not change"
        return

    if entry_point == "record":
        resumed = lerobot_record.record(cfg)
        assert not robot.is_connected and not teleop.is_connected
    else:
        resumed = context._build_rollout_dataset(cfg, robot, dict(features))
        assert resumed is not None
        resumed.add_frame(
            {
                ACTION: np.array(values, dtype=np.float32),
                OBS_STATE: np.array(values, dtype=np.float32),
                "task": "test",
            }
        )
        resumed.save_episode()
        resumed.finalize()

    assert resumed.root == root
    assert dataset_config.repo_id == repo_id
    assert dataset_config.root == configured_root
    loaded = LeRobotDataset(repo_id, root=root)
    assert loaded.meta.total_episodes == 3
    assert loaded.meta.total_frames == 5
    assert len(loaded) == 5
    for frame in loaded:
        torch.testing.assert_close(frame[ACTION], torch.tensor(values), rtol=0, atol=0)
        torch.testing.assert_close(frame[OBS_STATE], torch.tensor(values), rtol=0, atol=0)
    assert snapshot_marker.read_bytes() == b"shared cache must not change"


def test_dataset_resume_still_requires_explicit_root():
    with pytest.raises(ValueError, match="requires an explicit 'root'"):
        LeRobotDataset.resume("user/missing")
