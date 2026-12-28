#!/usr/bin/env python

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

"""Tests for what the controllers share: checkpoint loading and deferred history. No network."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from lerobot.controllers import LowLevelState, StatefulController  # noqa: E402
from lerobot.controllers.unitree_g1 import (  # noqa: E402
    gr00t_locomotion,
    holosoma_locomotion,
    sonic_whole_body,
)


@pytest.fixture
def onnx_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """A one-layer ONNX policy with JSON constants in its metadata, served in place of the Hub."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["obs"], ["action"])],
        "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    helper.set_model_props(model, {"kp": json.dumps([1.0, 2.0]), "kd": json.dumps([0.5])})
    path = tmp_path / "policy.onnx"
    onnx.save(model, path)

    import lerobot.controllers.hub as hub

    downloads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        hub, "hf_hub_download", lambda repo_id, filename: downloads.append((repo_id, filename)) or str(path)
    )
    return downloads


class TestLoadOnnxPolicy:
    def test_opens_the_session_on_one_thread(self, onnx_file: list[tuple[str, str]]) -> None:
        from lerobot.controllers.hub import load_onnx_policy

        session, constants = load_onnx_policy("org/policy", "policy.onnx")

        assert onnx_file == [("org/policy", "policy.onnx")]
        assert constants == {}
        options = session.get_session_options()
        assert (options.intra_op_num_threads, options.inter_op_num_threads) == (1, 1)
        obs = np.arange(3, dtype=np.float32).reshape(1, 3)
        np.testing.assert_array_equal(session.run(None, {"obs": obs})[0], obs)

    def test_reads_metadata_constants_as_float32(self, onnx_file: list[tuple[str, str]]) -> None:
        from lerobot.controllers.hub import load_onnx_policy

        _, constants = load_onnx_policy("org/policy", "policy.onnx", metadata_keys=("kp", "kd"))

        np.testing.assert_array_equal(constants["kp"], [1.0, 2.0])
        assert constants["kp"].dtype == np.float32
        np.testing.assert_array_equal(constants["kd"], [0.5])

    def test_missing_metadata_names_the_keys(self, onnx_file: list[tuple[str, str]]) -> None:
        from lerobot.controllers.hub import load_onnx_policy

        with pytest.raises(ValueError, match=r"missing \['default_angles'\]"):
            load_onnx_policy("org/policy", "policy.onnx", metadata_keys=("kp", "default_angles"))


class StubNetwork:
    """A fixed random projection: its output changes with every entry of its input."""

    def __init__(self, outputs: int) -> None:
        self.outputs = outputs

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="obs")]

    def run(self, _names: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        obs = feed["obs"][0]
        weights = np.random.default_rng(0).standard_normal((self.outputs, obs.size))
        return [np.sin(weights @ obs).astype(np.float32)[None]]


def low_level_state(value: float) -> LowLevelState:
    return LowLevelState(
        q=np.full(29, value, np.float32),
        dq=np.full(29, -value, np.float32),
        quat=np.array([1, 0, 0, 0], np.float32),
        ang_vel=np.full(3, value, np.float32),
        gravity=np.array([0, 0, -1], np.float32),
        received_at=0.0,
    )


class TestDeferredHistory:
    @pytest.fixture(autouse=True)
    def stub_networks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ones = np.ones(29, np.float32)
        legs, body = StubNetwork(15), StubNetwork(29)
        sonic = (body, ones, ones, ones, ones, np.zeros(sonic_whole_body.TOKEN_DIM, np.float32))
        monkeypatch.setattr(gr00t_locomotion, "load_groot_policies", lambda *_: (legs, legs))
        monkeypatch.setattr(holosoma_locomotion, "load_policy", lambda *_: (body, ones, ones))
        monkeypatch.setattr(sonic_whole_body, "load_policy", lambda **_: sonic)

    @pytest.mark.parametrize(
        "controller_class",
        [
            gr00t_locomotion.GrootLocomotionController,
            holosoma_locomotion.HolosomaLocomotionController,
            sonic_whole_body.SonicWholeBodyController,
        ],
    )
    def test_discarded_step_leaves_no_trace(self, controller_class: type[StatefulController]) -> None:
        """Later steps match those of a controller that never made the discarded prediction."""
        controller, reference = controller_class(), controller_class()
        # Walks and raises the waist, or sends a whole token.
        command = dict.fromkeys(controller.action_features, 0.2) | {"remote.button.0": 1.0}
        discarded = {key: 2 * value for key, value in command.items()}
        for each in (controller, reference):
            each.run_step(command, low_level_state(0.1))

        controller.prepare_step(discarded, low_level_state(0.9))

        assert controller.observation_state() == reference.observation_state()
        for action in (command, {}, command):
            step = controller.prepare_step(action, low_level_state(0.2))
            step.accept()
            assert step.targets == reference.run_step(action, low_level_state(0.2))
            assert controller.observation_state() == reference.observation_state()
