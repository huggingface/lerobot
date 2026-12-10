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

"""MuJoCo scene meshes and poses for the sim viewer, placed as MuJoCo places its geoms."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="mujoco is required (installed with MuJoCo simulators)")
pytest.importorskip("trimesh", reason="trimesh is required (install lerobot[viz])")

from lerobot.sim.integrations.scene_utils import mujoco_meshes, mujoco_poses  # noqa: E402

pytestmark = pytest.mark.viz

# An off-center, asymmetric tetrahedron: MuJoCo moves a mesh to its own frame when it compiles it.
_VERTICES = np.array([[0.1, 0.0, 0.0], [0.3, 0.0, 0.0], [0.1, 0.2, 0.0], [0.1, 0.0, 0.4]])
_XML = f"""
<mujoco>
  <asset>
    <mesh name="tetra" vertex="{" ".join(map(str, _VERTICES.ravel()))}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="table" pos="0 0.5 0.2" quat="0.9238795 0 0 0.3826834">
      <geom name="top" type="box" size="0.4 0.3 0.02" pos="0 0 0.1" rgba="0 0 1 1"/>
    </body>
    <body name="link" pos="0.3 -0.2 0.5" quat="0.9238795 0.3826834 0 0">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom name="box" type="box" size="0.05 0.1 0.15" pos="0.1 0 0" quat="0.7071068 0 0.7071068 0" rgba="1 0 0 1"/>
      <geom name="mesh" type="mesh" mesh="tetra" pos="0 0.2 0" quat="0.7071068 0 0 0.7071068" rgba="0 1 0 1"/>
      <geom name="collision" type="sphere" size="0.3" group="3"/>
    </body>
  </worldbody>
</mujoco>
"""


def _rotation(quat) -> np.ndarray:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=np.float64))
    return matrix.reshape(3, 3)


def _box_corners(model, data, name: str) -> np.ndarray:
    """A box geom's corners where MuJoCo puts them in the world."""
    geom = model.geom(name).id
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * model.geom_size[geom]
    return np.unique(corners @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom], axis=0)


def _vertices_with_color(mesh, rgb: list[int]) -> np.ndarray:
    return mesh.vertices[(mesh.visual.vertex_colors[:, :3] == rgb).all(axis=1)]


def test_meshes_and_poses_place_every_geom_where_mujoco_does():
    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    data.qpos[0] = 0.7
    mujoco.mj_forward(model, data)

    meshes, poses = mujoco_meshes(model, data), mujoco_poses(model, data)

    # No mesh for the plane or for the collision geom, whose group is hidden; no pose for the table, which never moves.
    assert list(meshes) == ["table", "link"] and list(poses) == ["link"]
    # The table is placed in the world.
    top = _vertices_with_color(meshes["table"], [0, 0, 255])
    np.testing.assert_allclose(np.unique(top, axis=0), _box_corners(model, data, "top"), atol=1e-6)
    # The link is in its frame, and its pose places it.
    link = meshes["link"].copy()
    link.vertices = link.vertices @ _rotation(poses["link"][3:]).T + poses["link"][:3]
    box = _vertices_with_color(link, [255, 0, 0])
    np.testing.assert_allclose(np.unique(box, axis=0), _box_corners(model, data, "box"), atol=1e-6)
    # Mesh vertices are where the XML puts them: geom pose in the body, joint angle, then body pose.
    body_rotation = _rotation(model.body("link").quat) @ _rotation([np.cos(0.35), 0, 0, np.sin(0.35)])
    in_body = _VERTICES @ _rotation([0.7071068, 0, 0, 0.7071068]).T + [0, 0.2, 0]
    expected = in_body @ body_rotation.T + [0.3, -0.2, 0.5]
    np.testing.assert_allclose(_vertices_with_color(link, [0, 255, 0]), expected, atol=1e-5)


def test_metaworld_scene_poses_only_its_moving_bodies():
    pytest.importorskip("metaworld", reason="metaworld is required (install lerobot[metaworld])")
    from lerobot.sim.integrations import metaworld

    env = metaworld.MetaworldEnv(task="reach-v3")
    try:
        env.reset(seed=0)
        meshes, poses = metaworld.scene_meshes(env), metaworld.scene_poses(env)
        assert "tablelink" in meshes and "tablelink" not in poses
        assert poses and poses.keys() <= meshes.keys()
        hand = poses["hand"]
        env.step(np.array([1.0, 0.0, 0.0, 0.0], np.float32))
        assert not np.allclose(metaworld.scene_poses(env)["hand"], hand)
    finally:
        env.close()
