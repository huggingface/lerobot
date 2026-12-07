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

"""Live navigation goals using the same stdin commands as interactive rollout."""

from collections.abc import Callable
from queue import Empty, SimpleQueue
from typing import IO

from lerobot.utils.stdin_input import StdinCommandListener, parse_command, strip_command_quotes

from ..composite import CompositeTeleoperator
from ..teleoperator import Teleoperator
from .teleop_lightnav import LightNavTeleop


class LightNavInteractiveSession:
    """Queue terminal input and apply it on the robot control thread.

    Only navigation is paused; an optional leader arm remains responsive. The caller must
    send one final processed action after ``stopping`` becomes true, then close the session.
    """

    def __init__(
        self,
        teleop: Teleoperator,
        *,
        stream: IO[str] | IO[bytes] | None = None,
        output: Callable[[str], None] | None = None,
    ) -> None:
        devices = teleop.devices if isinstance(teleop, CompositeTeleoperator) else [(teleop, "")]
        navigation = [
            device for device, prefix in devices if isinstance(device, LightNavTeleop) and not prefix
        ]
        if len(navigation) != 1:
            raise ValueError("--interactive=true requires one LightNav base teleoperator.")
        if any(device.name.startswith("keyboard") for device, _ in devices):
            raise ValueError(
                "Interactive navigation cannot share keyboard input with a keyboard teleoperator."
            )
        self.navigation = navigation[0]
        self.stopping = False
        self._commands: SimpleQueue[str | None] = SimpleQueue()
        self._print = output or (lambda text: print(text, flush=True))
        self._listener = StdinCommandListener(self._commands.put, lambda: self._commands.put(None), stream)

    def start(self) -> None:
        self.navigation.pause()
        self._print(f"Navigation paused. Goal: {self.navigation.instruction!r}")
        self._help()
        self._listener.start()

    def close(self) -> None:
        self.navigation.pause()
        self._listener.stop()

    def process_commands(self) -> None:
        """Apply queued commands before the next observation/action tick."""
        while not self.stopping:
            try:
                line = self._commands.get_nowait()
            except Empty:
                return
            if line is None:
                self._stop("Input stream closed; stopping.")
                return
            self._handle_line(line)

    def _help(self) -> None:
        self._print(
            "/subtask <text>  change the goal (clears history; preserves paused/running state)\n"
            "/start           start navigation toward the current goal\n"
            "/reset           stop the base and clear history; keep the robot connected\n"
            "/stop            stop the base and exit\n"
            "/help            show commands\n"
            "An attached leader arm remains active while navigation is paused."
        )

    def _stop(self, message: str) -> None:
        self.navigation.pause()
        self.stopping = True
        self._print(message)

    def _handle_line(self, line: str) -> None:
        command = parse_command(line)
        if command is None:
            self._print("Use /subtask <text> to set a goal, or /help for commands.")
            return
        if command.args and command.name != "subtask":
            self._print(f"/{command.name} takes no arguments.")
            return
        if command.name == "stop":
            self._stop("Stopping navigation and exiting.")
        elif command.name == "help":
            self._help()
        elif command.name == "subtask":
            task = strip_command_quotes(command.args).strip()
            if not task:
                self._print(f"Current goal: {self.navigation.instruction!r}")
                return
            paused = self.navigation.paused
            self.navigation.reset_episode(task, paused=paused)
            self._print(f"Goal: {task!r}. " + ("Use /start to navigate." if paused else "Replanning now."))
        elif command.name == "reset":
            self.navigation.reset_episode(paused=True)
            self._print("Navigation paused; history cleared. Use /subtask <text> and /start.")
        elif command.name == "start":
            if not self.navigation.is_connected:
                self._print("LightNav is disconnected; restart the CLI to reconnect.")
            elif not self.navigation.paused and not self.navigation.arrived:
                self._print("Already navigating. Use /subtask <text> to change the goal.")
            else:
                self.navigation.reset_episode()
                self._print(f"Navigating: {self.navigation.instruction!r}")
        else:
            self._print(f"Unknown command '/{command.name}'. Use /help.")
