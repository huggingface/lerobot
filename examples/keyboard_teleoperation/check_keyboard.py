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

"""Check real keyboard press/release delivery without connecting to any robot."""

import argparse
import importlib
import os
import platform
import sys
import time
from pathlib import Path
from queue import Empty, Queue

from lerobot.teleoperators.keyboard import teleop_keyboard
from lerobot.utils.keyboard_input import pynput_listener_is_trusted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()
    if not 0 <= args.duration <= 60:
        parser.error("duration must be between 0 and 60 seconds")
    print(f"Python: {Path(sys.executable).resolve()}", flush=True)
    print(f"Terminal: {os.environ.get('TERM_PROGRAM', 'unknown')}", flush=True)
    print(f"LeRobot keyboard module: {teleop_keyboard.__file__}", flush=True)
    if not teleop_keyboard.PYNPUT_AVAILABLE:
        print("FAIL: pynput could not load. No robot was connected.", flush=True)
        return 1
    if platform.system() == "Darwin":
        quartz = importlib.import_module("Quartz")
        preflight = getattr(quartz, "CGPreflightListenEventAccess", None)
        print(f"Input Monitoring: {preflight() if preflight else 'API unavailable'}", flush=True)

    events: Queue[tuple[str, str]] = Queue()

    def record(kind: str, key: object) -> None:
        # Report only teleoperation keys, never arbitrary typed text.
        char = getattr(key, "char", None)
        if char and char.lower() in "wasdzx+-":
            events.put((kind, char))

    listener = teleop_keyboard.keyboard.Listener(
        on_press=lambda key: record("PRESS", key),
        on_release=lambda key: record("RELEASE", key),
    )
    pressed, released = False, False
    try:
        listener.start()
        started = pynput_listener_is_trusted(listener)
        print(f"Accessibility trust: {getattr(listener, 'IS_TRUSTED', 'not applicable')}", flush=True)
        print(f"Keyboard listener started: {started}", flush=True)
        if not started:
            print("FAIL: keyboard listener could not start. No robot was connected.", flush=True)
            return 1
        print(
            f"Press and release W now. Listening for {args.duration:g} seconds; no robot connected.",
            flush=True,
        )
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            if not listener.is_alive():
                print("FAIL: keyboard listener exited.", flush=True)
                return 1
            try:
                kind, char = events.get(timeout=min(0.1, max(0.001, deadline - time.monotonic())))
            except Empty:
                continue
            print(f"{kind} {char!r}", flush=True)
            pressed |= kind == "PRESS"
            released |= kind == "RELEASE"
        if pressed and released:
            print("PASS: keyboard press and release events arrived.", flush=True)
            return 0
        print(
            "FAIL: missing press/release events. Check Secure Keyboard Entry and input permissions.",
            flush=True,
        )
        return 1
    finally:
        listener.stop()
        listener.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
