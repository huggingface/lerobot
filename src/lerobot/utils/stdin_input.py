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

"""Non-blocking, line-oriented stdin reading.

Unlike :mod:`lerobot.utils.keyboard_input`, which reads single raw bytes in cbreak
mode for hotkeys, :class:`StdinCommandListener` assembles whole typed lines and leaves
the terminal in canonical mode — so the two cannot share stdin.  The listener must be
the stream's *sole* consumer: it reads the file descriptor directly with ``os.read``,
so bytes already buffered by e.g. an earlier ``input()`` call are invisible to it.

Reading works over SSH, headless (no display server, unlike the ``pynput`` keyboard
backend) and from piped stdin.
"""

from __future__ import annotations

import logging
import os
import select
import sys
from collections.abc import Callable
from dataclasses import dataclass
from threading import Thread
from typing import IO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InteractiveCommand:
    """A parsed ``/name args`` line from the interactive prompt."""

    name: str
    args: str = ""


def strip_command_quotes(text: str) -> str:
    """Drop one layer of matching surrounding quotes from a command argument."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    return text


def parse_command(line: str) -> InteractiveCommand | None:
    """Parse an input line into an :class:`InteractiveCommand`.

    Commands are ``/name`` optionally followed by free-text arguments.  Returns ``None`` for lines
    that are not commands (no leading ``/`` or a bare ``/``).
    """
    line = line.strip()
    if not line.startswith("/"):
        return None
    head, *rest = line.split(maxsplit=1)
    name = head[1:].lower()
    if not name:
        return None
    return InteractiveCommand(name=name, args=rest[0].strip() if rest else "")


class StdinCommandListener:
    """Daemon thread that reads input lines and forwards them to a callback.

    On POSIX the reader polls the stream with ``select`` so ``stop()`` can end the
    thread promptly; elsewhere (or for file-like objects without a file descriptor) it
    falls back to a blocking ``readline`` daemon thread that dies with the process.
    Blank lines are skipped; end-of-file and unexpected read errors trigger ``on_eof``,
    so a dead command channel never leaves the consumer waiting.
    """

    def __init__(
        self,
        on_line: Callable[[str], None],
        on_eof: Callable[[], None] | None = None,
        stream: IO[str] | IO[bytes] | None = None,
        poll_interval_s: float = 0.2,
    ) -> None:
        self._on_line = on_line
        self._on_eof = on_eof
        # sys.stdin can itself be None (pythonw, daemonized processes).
        self._stream = stream if stream is not None else sys.stdin
        self._poll_interval_s = poll_interval_s
        self._running = False
        self._thread: Thread | None = None
        self._use_select = False
        if os.name == "posix":
            try:
                self._stream.fileno()
                self._use_select = True
            except (OSError, ValueError, AttributeError):
                pass

    def start(self) -> None:
        """Start the reader thread (idempotent).

        Callbacks fire on the reader thread — except with a missing stream
        (``sys.stdin`` is ``None``), where ``on_eof`` fires synchronously here.
        """
        if self._thread is not None:
            return
        if self._stream is None:
            logger.warning("No stdin available for command input — treating as EOF")
            self._emit_eof()
            return
        self._running = True
        self._thread = Thread(target=self._run, daemon=True, name="StdinCommandListener")
        self._thread.start()
        if not self._use_select:
            logger.info("stdin listener running in blocking mode (select unavailable for this stream)")

    def stop(self) -> None:
        """Stop the reader thread.

        Blocking-mode threads may be stuck inside ``readline`` and cannot be joined;
        they are daemons and die with the process.  Late lines are ignored either way.
        """
        self._running = False
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive() and self._use_select:
            thread.join(timeout=1.0)

    def _run(self) -> None:
        if self._use_select:
            self._run_select()
        else:
            self._run_blocking()

    def _run_select(self) -> None:
        """Poll the file descriptor and split lines from raw bytes.

        Raw bytes rather than ``stream.readline()``: a buffered file object can slurp
        several lines at once, after which ``select`` reports the drained fd as
        not-ready and those lines would never be delivered.
        """
        try:
            fd = self._stream.fileno()
        except (OSError, ValueError):  # closed between construction and thread start
            self._emit_read_error()
            return
        buffer = b""
        while self._running:
            try:
                ready, _, _ = select.select([fd], [], [], self._poll_interval_s)
            except (OSError, ValueError):  # stream closed underneath us
                self._emit_read_error()
                return
            if not ready:
                continue
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                self._emit_read_error()
                return
            if not self._running:
                return
            if chunk == b"":  # EOF: Ctrl-D or the piped input ended
                # A final command without trailing newline still counts.
                self._emit_line(buffer.decode(errors="replace"))
                self._emit_eof()
                return
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                self._emit_line(raw.decode(errors="replace"))

    def _run_blocking(self) -> None:
        while self._running:
            try:
                line = self._stream.readline()
            except (OSError, ValueError, AttributeError):
                self._emit_read_error()
                return
            if not self._running:
                return
            if not line:  # EOF: "" on text streams, b"" on bytes streams
                self._emit_eof()
                return
            self._emit_line(line if isinstance(line, str) else line.decode(errors="replace"))

    def _emit_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            self._on_line(line)
        except Exception:  # never let a handler error kill the reader thread
            logger.exception("Error while handling input line %r", line)

    def _emit_eof(self) -> None:
        logger.info("Input stream closed (EOF)")
        if self._on_eof is not None:
            try:
                self._on_eof()
            except Exception:
                logger.exception("Error while handling input EOF")

    def _emit_read_error(self) -> None:
        """Treat an unexpected read failure like EOF so consumers shut down.

        A deliberate ``stop()`` clears ``_running`` first and does not reach this.
        """
        if self._running:
            logger.warning("Input stream failed — treating as EOF")
            self._emit_eof()
