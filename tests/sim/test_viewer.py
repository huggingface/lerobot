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

"""The browser viewer of a local vector env's first env, served by viser."""

import logging
import math
import socket
import urllib.request

import numpy as np
import pytest

pytest.importorskip("viser", reason="viser is required (install lerobot[viz])")

import trimesh

from lerobot.envs.factory import make_env
from lerobot.sim import SimSettings, SimViewer, local_vector_env
from lerobot.sim.local_vector_env import LocalVectorEnv, _ViewedEnv
from tests.fixtures import toy_env
from tests.fixtures.toy_env import ToyEnvConfig

pytestmark = pytest.mark.viz


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("", 0))
        return probe.getsockname()[1]


@pytest.fixture
def show_every_step(monkeypatch):
    monkeypatch.setattr(local_vector_env, "_VIEWER_FPS", math.inf)


def _serves(port: int) -> bool:
    """Whether the viewer page is served on `port`."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


@pytest.mark.parametrize("use_async_envs", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("sim_type", ["toy", "toy_vector"], ids=["envs", "vector_env"])
def test_a_viewed_env_takes_the_same_steps_and_is_served(sim_type, use_async_envs):
    settings = SimSettings(**{**ToyEnvConfig().sim_settings(), "type": sim_type})
    actions = [[[2, 0], [0.3, 0], [0.5, 0]], [[0, 0], [0.3, 0], [0.5, 0]]]
    runs = []
    for viewer_port in (None, _free_port()):
        env = LocalVectorEnv(settings, num_envs=3, use_async_envs=use_async_envs, viewer_port=viewer_port)
        try:
            env.reset(seed=[4, 5, 6])
            steps = [env.latest]
            for batch in actions:
                env.step(np.array(batch, np.float32))
                steps.append(env.latest)
            # The viewer runs in the process that runs env 0, a worker process with use_async_envs.
            assert viewer_port is None or _serves(viewer_port)
            runs.append((env.descriptor, env.call("_max_episode_steps"), steps))
        finally:
            env.close()
        assert viewer_port is None or not _serves(viewer_port)
    (descriptor, limits, expected_steps), (viewed_descriptor, viewed_limits, viewed_steps) = runs
    assert not descriptor.schema_difference(viewed_descriptor) and viewed_limits == limits == (5, 5, 5)
    for expected, step in zip(expected_steps, viewed_steps, strict=True):
        for key in expected.obs:
            np.testing.assert_array_equal(step.obs[key], expected.obs[key])
        for field in ("reward", "terminated", "truncated", "is_success", "elapsed_steps"):
            np.testing.assert_array_equal(getattr(step, field), getattr(expected, field))
        assert step.task == expected.task == ("Move to the target",) * 3


def test_only_env_0_is_viewed_on_the_configured_address_and_it_shows_its_camera_images(show_every_step):
    env = make_env(ToyEnvConfig(viewer_port=_free_port(), viewer_host="localhost"), n_envs=3)["reach"][0]
    try:
        env.reset(seed=[4, 5, 6])
        assert [isinstance(built, _ViewedEnv) for built in env._envs] == [True, False, False]
        assert env._envs[0].viewer.server.get_host() == "localhost"
        env.step(np.array([[0.5, 0], [0, 0], [0, 0]], np.float32))
        images = env._envs[0].viewer._images
        assert list(images) == ["observation.image"]
        np.testing.assert_array_equal(
            images["observation.image"].image, env.latest.obs["observation.image"][0]
        )
    finally:
        env.close()


def test_a_taken_port_is_replaced_by_the_next_free_one_and_logged(caplog):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with caplog.at_level(logging.INFO, logger="lerobot.sim.viewer"):
            viewer = SimViewer(port)
        try:
            served = viewer.server.get_port()
            assert served != port
            assert f"http://localhost:{served}" in caplog.text
        finally:
            viewer.close()


def test_a_closed_viewer_frees_its_port_for_the_next_one():
    # Each task of an evaluation builds its env, and its viewer, after the previous task's env is closed.
    port = _free_port()
    SimViewer(port).close()
    viewer = SimViewer(port)
    try:
        assert viewer.server.get_port() == port
    finally:
        viewer.close()


def _box(size: float) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=(size, size, size))


def test_a_scene_sends_only_changed_meshes_and_moves_its_moving_bodies(monkeypatch, show_every_step):
    # The toy integration gains a scene: its point, which moves, and a table, which doesn't.
    meshes = {"point": _box(0.1), "table": _box(1.0)}
    monkeypatch.setattr(toy_env, "scene_meshes", lambda env: dict(meshes), raising=False)
    monkeypatch.setattr(
        toy_env,
        "scene_poses",
        lambda env: {"point": np.array([*env.state, 0, 1, 0, 0, 0], np.float32)},
        raising=False,
    )
    env = make_env(ToyEnvConfig(viewer_port=_free_port()), n_envs=1)["reach"][0]
    try:
        env.reset(seed=4)
        bodies = env._envs[0].viewer._bodies
        point, table = bodies["point"], bodies["table"]
        env.step(np.array([[0.5, 0.25]], np.float32))
        np.testing.assert_allclose(point.position, [*env.latest.obs["observation.state"][0], 0])
        env.reset(seed=5)
        assert bodies["point"] is point and bodies["table"] is table
        meshes["table"] = _box(2.0)
        env.reset(seed=6)
        assert bodies["point"] is point and bodies["table"] is not table
        del meshes["table"]
        env.reset(seed=7)
        assert list(bodies) == ["point"]
    finally:
        env.close()


def test_steps_are_shown_at_most_viewer_fps_and_resets_always(monkeypatch):
    monkeypatch.setattr(local_vector_env, "_VIEWER_FPS", 1e-9)
    env = make_env(ToyEnvConfig(viewer_port=_free_port()), n_envs=1)["reach"][0]
    try:
        env.reset(seed=4)
        image = env._envs[0].viewer._images["observation.image"]
        shown = image.image
        env.step(np.array([[0.5, 0]], np.float32))
        np.testing.assert_array_equal(image.image, shown)
        env.reset(seed=5)
        np.testing.assert_array_equal(image.image, env.latest.obs["observation.image"][0])
    finally:
        env.close()


def test_an_envhub_scene_is_the_repository_envs_own_or_empty():
    import gymnasium as gym

    from lerobot.sim.integrations import envhub

    class SceneEnv(gym.Env):
        action_space = gym.spaces.Box(-1, 1, (1,))
        observation_space = gym.spaces.Box(-1, 1, (1,))

        def scene_meshes(self):
            return {"box": trimesh.creation.box()}

        def scene_poses(self):
            return {"box": np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])}

    wrapped = gym.wrappers.OrderEnforcing(SceneEnv())
    assert set(envhub.scene_meshes(wrapped)) == {"box"}
    assert envhub.scene_poses(wrapped)["box"][2] == 0.1
    assert envhub.scene_meshes(gym.Env()) == {}
    assert envhub.scene_poses(gym.Env()) == {}
