# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs import DatasetConfig, RewardModelConfig
from lerobot.datasets import resolve_delta_timestamps
from lerobot.datasets.feature_utils import (
    check_delta_timestamps,
    get_delta_indices,
)
from lerobot.policies import Cosmos3EdgeConfig, Cosmos3NanoConfig, DiffusionConfig, PI05Config
from tests.fixtures.constants import DUMMY_MOTOR_FEATURES

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def valid_delta_timestamps_factory():
    def _create_valid_delta_timestamps(
        fps: int = 30, keys: list = DUMMY_MOTOR_FEATURES, min_max_range: tuple[int, int] = (-10, 10)
    ) -> dict:
        delta_timestamps = {key: [i * (1 / fps) for i in range(*min_max_range)] for key in keys}
        return delta_timestamps

    return _create_valid_delta_timestamps


@pytest.fixture(scope="module")
def invalid_delta_timestamps_factory(valid_delta_timestamps_factory):
    def _create_invalid_delta_timestamps(
        fps: int = 30, tolerance_s: float = 1e-4, keys: list = DUMMY_MOTOR_FEATURES
    ) -> dict:
        delta_timestamps = valid_delta_timestamps_factory(fps, keys)
        # Modify a single timestamp just outside tolerance
        for key in keys:
            delta_timestamps[key][3] += tolerance_s * 1.1
        return delta_timestamps

    return _create_invalid_delta_timestamps


@pytest.fixture(scope="module")
def slightly_off_delta_timestamps_factory(valid_delta_timestamps_factory):
    def _create_slightly_off_delta_timestamps(
        fps: int = 30, tolerance_s: float = 1e-4, keys: list = DUMMY_MOTOR_FEATURES
    ) -> dict:
        delta_timestamps = valid_delta_timestamps_factory(fps, keys)
        # Modify a single timestamp just inside tolerance
        for key in delta_timestamps:
            delta_timestamps[key][3] += tolerance_s * 0.9
            delta_timestamps[key][-3] += tolerance_s * 0.9
        return delta_timestamps

    return _create_slightly_off_delta_timestamps


@pytest.fixture(scope="module")
def delta_indices_factory():
    def _delta_indices(keys: list = DUMMY_MOTOR_FEATURES, min_max_range: tuple[int, int] = (-10, 10)) -> dict:
        return {key: list(range(*min_max_range)) for key in keys}

    return _delta_indices


def test_check_delta_timestamps_valid(valid_delta_timestamps_factory):
    fps = 30
    tolerance_s = 1e-4
    valid_delta_timestamps = valid_delta_timestamps_factory(fps)
    result = check_delta_timestamps(
        delta_timestamps=valid_delta_timestamps,
        fps=fps,
        tolerance_s=tolerance_s,
    )
    assert result is True


def test_check_delta_timestamps_slightly_off(slightly_off_delta_timestamps_factory):
    fps = 30
    tolerance_s = 1e-4
    slightly_off_delta_timestamps = slightly_off_delta_timestamps_factory(fps, tolerance_s)
    result = check_delta_timestamps(
        delta_timestamps=slightly_off_delta_timestamps,
        fps=fps,
        tolerance_s=tolerance_s,
    )
    assert result is True


def test_check_delta_timestamps_invalid(invalid_delta_timestamps_factory):
    fps = 30
    tolerance_s = 1e-4
    invalid_delta_timestamps = invalid_delta_timestamps_factory(fps, tolerance_s)
    with pytest.raises(ValueError):
        check_delta_timestamps(
            delta_timestamps=invalid_delta_timestamps,
            fps=fps,
            tolerance_s=tolerance_s,
        )


def test_check_delta_timestamps_invalid_no_exception(invalid_delta_timestamps_factory):
    fps = 30
    tolerance_s = 1e-4
    invalid_delta_timestamps = invalid_delta_timestamps_factory(fps, tolerance_s)
    result = check_delta_timestamps(
        delta_timestamps=invalid_delta_timestamps,
        fps=fps,
        tolerance_s=tolerance_s,
        raise_value_error=False,
    )
    assert result is False


def test_check_delta_timestamps_empty():
    delta_timestamps = {}
    fps = 30
    tolerance_s = 1e-4
    result = check_delta_timestamps(
        delta_timestamps=delta_timestamps,
        fps=fps,
        tolerance_s=tolerance_s,
    )
    assert result is True


def test_delta_indices(valid_delta_timestamps_factory, delta_indices_factory):
    fps = 50
    min_max_range = (-100, 100)
    delta_timestamps = valid_delta_timestamps_factory(fps, min_max_range=min_max_range)
    expected_delta_indices = delta_indices_factory(min_max_range=min_max_range)
    actual_delta_indices = get_delta_indices(delta_timestamps, fps)
    assert expected_delta_indices == actual_delta_indices


@pytest.mark.parametrize("fps", [10, 30])
def test_native_delta_indices_override_model_defaults(fps):
    class CustomConfig(RewardModelConfig):
        def get_delta_indices(self, features):
            assert set(features) == {"state", "action", "next.reward", "aux"}
            return {"state": [-1, 0], "action": [0, 1], "next.reward": [1, 0]}

    meta = SimpleNamespace(fps=fps, features={"state": {}, "action": {}, "next.reward": {}, "aux": {}})
    dataset_cfg = DatasetConfig(
        repo_id="test/native", delta_indices={"state": [1, -2, 1], "action": None, "aux": [0]}
    )
    result = resolve_delta_timestamps(CustomConfig(device="cpu"), dataset_cfg, meta)
    assert result == {"state": [1 / fps, -2 / fps, 1 / fps], "next.reward": [1 / fps, 0], "aux": [0]}


@pytest.mark.parametrize(
    "overrides",
    [
        {"missing": None},
        {"observation.state": None},
        {"state": []},
        {"state": [0.5]},
        {"state": [True]},
        {"state": [None]},
        {"state": {0, 1}},
        {"caption": [0]},
        {"events": [0]},
        {"task_index": [0, 1]},
        {"timestamp": [-1, 0]},
    ],
)
def test_invalid_native_delta_indices(overrides):
    meta = SimpleNamespace(
        fps=10,
        features={
            "state": {},
            "caption": {"dtype": "string"},
            "events": {"dtype": "language"},
            "task_index": {},
            "timestamp": {},
        },
    )
    dataset_cfg = DatasetConfig(repo_id="test/native", delta_indices=overrides)
    with pytest.raises(ValueError, match="delta_indices"):
        resolve_delta_timestamps(RewardModelConfig(device="cpu"), dataset_cfg, meta)


@pytest.mark.parametrize(("key", "indices"), [("state", []), ("task_index", [0]), ("caption", [0])])
def test_invalid_model_window_can_be_cancelled(key, indices):
    class CustomConfig(RewardModelConfig):
        def get_delta_indices(self, features):
            return {key: indices}

    model_cfg = CustomConfig(device="cpu")
    meta = SimpleNamespace(fps=10, features={"state": {}, "task_index": {}, "caption": {"dtype": "string"}})
    dataset_cfg = DatasetConfig(repo_id="test/native")
    with pytest.raises(ValueError, match=key):
        resolve_delta_timestamps(model_cfg, dataset_cfg, meta)

    dataset_cfg.delta_indices[key] = None
    assert resolve_delta_timestamps(model_cfg, dataset_cfg, meta) is None


@pytest.mark.parametrize("indices", [None, [0], [-1, 0]])
def test_explicit_native_camera_history(indices):
    model_cfg = PI05Config(device="cpu", use_visual_memory=True, memory_frames=2, memory_stride=1)
    dataset_cfg = DatasetConfig(repo_id="test/native", delta_indices={"cam": indices})
    meta = SimpleNamespace(fps=10, features={"cam": {"dtype": "video"}})
    expected = None if indices is None else {"cam": [i / 10 for i in indices]}
    assert resolve_delta_timestamps(model_cfg, dataset_cfg, meta) == expected


def test_shared_observation_history_without_a_camera():
    model_cfg = DiffusionConfig(device="cpu", n_obs_steps=2)
    dataset_cfg = DatasetConfig(repo_id="test/native")
    features = {
        "observation.state": {},
        "observation.environment_state": {},
        "observation.caption": {"dtype": "string"},
        "observation.events": {"dtype": "language"},
    }
    meta = SimpleNamespace(fps=10, features=features)
    assert resolve_delta_timestamps(model_cfg=model_cfg, dataset_cfg=dataset_cfg, ds_meta=meta) == {
        "observation.state": [-0.1, 0.0],
        "observation.environment_state": [-0.1, 0.0],
    }


def test_custom_windows_can_extend_and_cancel_inherited_defaults():
    class ForceConfig(RewardModelConfig):
        observation_delta_indices = [-1, 0]

        def get_delta_indices(self, features):
            delta_indices = super().get_delta_indices(features)
            delta_indices["observation.force"] = [-2, -1, 0]
            delta_indices["observation.aux"] = None
            return delta_indices

    meta = SimpleNamespace(
        fps=10, features={"observation.force": {}, "observation.aux": {}, "observation.state": {}}
    )
    model_cfg = ForceConfig(device="cpu")
    dataset_cfg = DatasetConfig(repo_id="test/force")
    assert resolve_delta_timestamps(model_cfg, dataset_cfg, meta) == {
        "observation.force": [-0.2, -0.1, 0.0],
        "observation.state": [-0.1, 0.0],
    }
    dataset_cfg.delta_indices = {"observation.force": None}
    assert resolve_delta_timestamps(model_cfg, dataset_cfg, meta) == {"observation.state": [-0.1, 0.0]}


@pytest.mark.parametrize("config_cls", [Cosmos3NanoConfig, Cosmos3EdgeConfig])
@pytest.mark.parametrize("camera_key", ["observation.image", "observation.images.front"])
def test_cosmos3_video_targets_are_camera_only(config_cls, camera_key):
    cfg = config_cls(device="cpu")
    features = {camera_key: {"dtype": "video"}, "observation.state": {}, "action": {}}
    delta_indices = cfg.get_delta_indices(features)
    assert delta_indices[camera_key] == list(range(cfg.chunk_size + 1))
    assert delta_indices["observation.state"] is None
    assert delta_indices["action"] == list(range(cfg.chunk_size))


def test_observation_delta_indices_are_independent_lists():
    class SharedConfig(RewardModelConfig):
        observation_delta_indices = [-1, 0]

    cfg = SharedConfig(device="cpu")
    features = {"observation.state": {}, "observation.environment_state": {}}
    delta_indices = cfg.get_delta_indices(features)
    delta_indices["observation.state"].append(1)
    assert delta_indices["observation.environment_state"] == [-1, 0]
    assert cfg.get_delta_indices(features)["observation.state"] == [-1, 0]


def test_only_canonical_image_names_receive_visual_memory():
    cfg = PI05Config(device="cpu", use_visual_memory=True, memory_frames=2, memory_stride=1)
    features = {
        key: {}
        for key in (
            "observation.image",
            "observation.images.front",
            "observation.images.wrist",
            "observation.image_quality",
            "observation.images",
            "observation.images_aux",
        )
    }
    delta_indices = cfg.get_delta_indices(features)
    assert {key for key, offsets in delta_indices.items() if offsets} == {
        "observation.image",
        "observation.images.front",
        "observation.images.wrist",
    }
    delta_indices["observation.images.front"].append(1)
    assert delta_indices["observation.images.wrist"] == [-1, 0]
