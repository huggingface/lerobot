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

"""Scene meshes and poses for the sim viewer, one pair of helpers per physics engine.

Imported only when a viewer runs, from an integration's `scene_meshes` and `scene_poses`.
"""

from collections.abc import Sequence

import mujoco
import numpy as np
import trimesh

# MuJoCo's default geom color; a geom with this color takes its material's.
_DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)


def _visible_geoms(model: mujoco.MjModel, groups: Sequence[int]) -> np.ndarray:
    shown = (
        np.isin(model.geom_group, groups)
        & (model.geom_rgba[:, 3] > 0)
        & ~np.isin(model.geom_type, (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD))
    )
    return np.flatnonzero(shown)


def _moving_bodies(model: mujoco.MjModel) -> np.ndarray:
    """Whether each body can move: it is not welded to the world, or it hangs from a mocap body."""
    return (model.body_weldid != 0) | (model.body_mocapid[model.body_rootid] >= 0)


def _body_name(model: mujoco.MjModel, body: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f"body_{body}"


def _transform(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    transform = np.eye(4)
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = position
    return transform


def mujoco_meshes(
    model: mujoco.MjModel, data: mujoco.MjData, groups: Sequence[int] = (0, 1, 2)
) -> dict[str, trimesh.Trimesh]:
    """Return each body's visible geoms as one mesh, keyed by body name.

    A moving body's mesh is in the body's frame; a body that never moves is placed in the world frame. Colors come
    from geoms and materials; textures are dropped.

    Args:
        model (`mujoco.MjModel`):
            The compiled model.
        data (`mujoco.MjData`):
            The state after a forward pass, which places the bodies that never move.
        groups (`Sequence[int]`, *optional*, defaults to `(0, 1, 2)`):
            Geom groups to show, MuJoCo's viewer default. Pass only the visual groups of a simulator that puts
            collision geoms in one of them.
    """
    moving = _moving_bodies(model)
    parts: dict[int, list[trimesh.Trimesh]] = {}
    for geom in _visible_geoms(model, groups):
        geom_type, size = model.geom_type[geom], model.geom_size[geom]
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom]
            vertices = slice(
                model.mesh_vertadr[mesh_id], model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]
            )
            faces = slice(
                model.mesh_faceadr[mesh_id], model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]
            )
            # Compiled vertices are in the geom's frame; face indices count from the mesh's first vertex.
            mesh = trimesh.Trimesh(model.mesh_vert[vertices], model.mesh_face[faces], process=False)
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            mesh = trimesh.creation.box(extents=2 * size)
        elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            mesh = trimesh.creation.icosphere(subdivisions=2)
            mesh.apply_scale(size)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            mesh = trimesh.creation.capsule(height=2 * size[1], radius=size[0])
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
        else:
            continue
        body = int(model.geom_bodyid[geom])
        mesh.apply_transform(_transform(model.geom_pos[geom], model.geom_quat[geom]))
        if not moving[body]:
            mesh.apply_transform(_transform(data.xpos[body], data.xquat[body]))
        rgba = model.geom_rgba[geom]
        if model.geom_matid[geom] >= 0 and np.allclose(rgba, _DEFAULT_RGBA):
            rgba = model.mat_rgba[model.geom_matid[geom]]
        mesh.visual.vertex_colors = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
        parts.setdefault(body, []).append(mesh)
    return {_body_name(model, body): trimesh.util.concatenate(meshes) for body, meshes in parts.items()}


def mujoco_poses(
    model: mujoco.MjModel, data: mujoco.MjData, groups: Sequence[int] = (0, 1, 2)
) -> dict[str, np.ndarray]:
    """Return the world pose `(x, y, z, qw, qx, qy, qz)` of each moving body that `mujoco_meshes` shows.

    Args:
        model (`mujoco.MjModel`):
            The compiled model.
        data (`mujoco.MjData`):
            The state after a forward pass.
        groups (`Sequence[int]`, *optional*, defaults to `(0, 1, 2)`):
            Geom groups to show, as given to `mujoco_meshes`.
    """
    bodies = np.unique(model.geom_bodyid[_visible_geoms(model, groups)])
    bodies = bodies[_moving_bodies(model)[bodies]]
    poses = np.concatenate([data.xpos[bodies], data.xquat[bodies]], axis=1)
    return {_body_name(model, body): pose for body, pose in zip(bodies.tolist(), poses, strict=True)}
