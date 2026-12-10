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

"""Standalone, standard-library-only mutual-TLS bridge to MicroDuck's robotd.

Copy this file to the duck; installing LeRobot or PyTorch there is unnecessary.
Only telemetry and locomotion calls are exposed. The bridge never enables motors.
"""

import argparse
import asyncio
import json
import logging
import ssl
from contextlib import suppress
from typing import Any

MAX_MESSAGE_BYTES = 1_048_576
ALLOWED_METHODS = frozenset({"hello", "robot.model", "robot.subscribe", "robot.move"})
ZERO = b'{"jsonrpc":"2.0","method":"robot.move","params":{"vx":0,"vy":0,"vyaw":0}}\n'
logger = logging.getLogger(__name__)


def server_context(ca_file: str, cert_file: str, key_file: str) -> ssl.SSLContext:
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=ca_file)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(cert_file, key_file)
    return context


class RobotdBridge:
    """Allow one authenticated network controller at a time."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        self._active = False

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._active:
            writer.close()
            await writer.wait_closed()
            return
        self._active = True
        robot_writer: asyncio.StreamWriter | None = None
        tasks: list[asyncio.Task[Any]] = []
        command_sent = False
        try:
            robot_reader, robot_writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.socket_path, limit=MAX_MESSAGE_BYTES), timeout=5
            )

            async def commands() -> None:
                nonlocal command_sent
                assert robot_writer is not None
                while line := await reader.readline():
                    if len(line) > MAX_MESSAGE_BYTES or not line.endswith(b"\n"):
                        raise ValueError("Invalid request framing or size")
                    message = json.loads(line)
                    if (
                        not isinstance(message, dict)
                        or message.get("jsonrpc") != "2.0"
                        or not isinstance(message.get("method"), str)
                        or message.get("method") not in ALLOWED_METHODS
                        or not isinstance(message.get("params"), dict)
                    ):
                        raise ValueError("Unsupported robotd request")
                    if message["method"] == "robot.move":
                        command_sent = True
                    robot_writer.write(line)
                    await asyncio.wait_for(robot_writer.drain(), timeout=1)

            async def telemetry() -> None:
                while data := await robot_reader.read(65536):
                    writer.write(data)
                    await asyncio.wait_for(writer.drain(), timeout=1)

            tasks = [asyncio.create_task(commands()), asyncio.create_task(telemetry())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (OSError, ValueError, TimeoutError) as exc:
            logger.warning("MicroDuck network connection ended: %s", exc)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if robot_writer is not None:
                if command_sent:
                    with suppress(OSError, TimeoutError):
                        robot_writer.write(ZERO)
                        await asyncio.wait_for(robot_writer.drain(), timeout=1)
                robot_writer.close()
                with suppress(OSError, TimeoutError):
                    await asyncio.wait_for(robot_writer.wait_closed(), timeout=1)
            writer.close()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            self._active = False


async def serve(args: argparse.Namespace) -> None:
    bridge = RobotdBridge(args.socket_path)
    server = await asyncio.start_server(
        bridge.handle,
        args.host,
        args.port,
        ssl=server_context(args.ca_file, args.cert_file, args.key_file),
        ssl_handshake_timeout=5,
        limit=MAX_MESSAGE_BYTES,
    )
    async with server:
        logger.info("MicroDuck TLS bridge listening on %s:%s", args.host, args.port)
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")  # nosec B104: authenticated LAN service
    parser.add_argument("--port", type=int, default=8855)
    parser.add_argument("--socket-path", default="/run/robotd.sock")
    parser.add_argument("--ca-file", required=True)
    parser.add_argument("--cert-file", required=True)
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with suppress(KeyboardInterrupt):
        asyncio.run(serve(args))


if __name__ == "__main__":
    main()
