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

"""A toy simulator served by an env server, for served-execution tests."""

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest


def free_port() -> int:
    """Return a localhost TCP port that nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def sim_server():
    from tests.fixtures.toy_env import ToyEnvConfig

    with serve_toy(ToyEnvConfig()) as served:
        yield served


@contextmanager
def serve_toy(config: Any) -> Iterator[tuple[Any, str]]:
    """Serve the toy simulator `config` describes; yield the env server and its endpoint."""
    # Live-server tests need the `remote` extra; the base-dependency tier skips them.
    pytest.importorskip("zenoh")
    pytest.importorskip("msgpack")
    from lerobot.env_server import EnvServer, EnvServerConfig
    from lerobot.sim import SimSettings
    from lerobot.transport.zenoh import ZenohConfig

    endpoint = f"tcp/127.0.0.1:{free_port()}"
    server = EnvServer(
        EnvServerConfig(
            sim=SimSettings(**config.sim_settings()),
            # Served env configs address the deployment named after their --env.type.
            deployment="toy",
            zenoh=ZenohConfig(listen_endpoints=[endpoint]),
            initial_presence_timeout_s=0.5,
        )
    )
    thread = threading.Thread(target=server.serve)
    thread.start()
    assert server.ready.wait(5)
    try:
        yield server, endpoint
    finally:
        server.stop()
        thread.join(5)
    assert not thread.is_alive()
