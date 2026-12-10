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

"""Browser viewer for simulators, built on viser. It shows engine-neutral data and knows no simulator."""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.import_utils import require_package

if TYPE_CHECKING:
    import trimesh

logger = logging.getLogger(__name__)


class SimViewer:
    """Show a simulator's scene and camera images in a browser."""

    def __init__(self, port: int = 8080, host: str = "127.0.0.1") -> None:
        """Start the viser server in a background thread.

        Args:
            port (`int`, *optional*, defaults to `8080`):
                Port to serve on, or the next free one if it is taken.
            host (`str`, *optional*, defaults to `"127.0.0.1"`):
                Interface to listen on: `127.0.0.1` for local only, `0.0.0.0` for all interfaces.
        """
        require_package("viser", extra="viz")
        import viser

        self.server = viser.ViserServer(host=host, port=port, verbose=False)
        self._meshes: dict[str, trimesh.Trimesh] = {}
        self._bodies: dict[str, Any] = {}
        self._images: dict[str, Any] = {}
        logger.info("Sim viewer at http://localhost:%d", self.server.get_port())

    def set_meshes(self, meshes: dict[str, "trimesh.Trimesh"]) -> None:
        """Show these bodies, sending only the meshes that changed.

        Args:
            meshes (`dict[str, trimesh.Trimesh]`):
                Each body's mesh, keyed by body name: in the body's frame, or in the world frame for a body that
                never moves.
        """
        with self.server.atomic():
            for name in self._bodies.keys() - meshes.keys():
                self._bodies.pop(name).remove()
                del self._meshes[name]
            for name, mesh in meshes.items():
                old = self._meshes.get(name)
                if (
                    old is not None
                    and np.array_equal(old.vertices, mesh.vertices)
                    and np.array_equal(old.faces, mesh.faces)
                    and np.array_equal(old.visual.vertex_colors, mesh.visual.vertex_colors)
                ):
                    continue
                if old is not None:
                    self._bodies[name].remove()
                # viser nests a node under the one its name's "/" points to.
                node = f"/scene/{name.replace('/', ':')}"
                self._bodies[name] = self.server.scene.add_mesh_trimesh(node, mesh)
                self._meshes[name] = mesh

    def set_poses(self, poses: dict[str, np.ndarray]) -> None:
        """Move bodies, all in the same frame.

        Args:
            poses (`dict[str, np.ndarray]`):
                World pose `(x, y, z, qw, qx, qy, qz)` of each body that moves, keyed as in `set_meshes`.
        """
        with self.server.atomic():
            for name, pose in poses.items():
                body = self._bodies[name]
                body.position, body.wxyz = pose[:3], pose[3:]

    def set_images(self, observation: dict[str, np.ndarray]) -> None:
        """Show the observation's RGB images (HWC `uint8`) in the side panel.

        Args:
            observation (`dict[str, np.ndarray]`):
                One env's observation, as `canonical_observation` returns it.
        """
        for name, value in observation.items():
            if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
                continue
            if name in self._images:
                self._images[name].image = value
            else:
                self._images[name] = self.server.gui.add_image(value, label=name, format="jpeg")

    def close(self) -> None:
        """Stop the server."""
        self.server.stop()
