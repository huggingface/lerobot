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

"""Helpers implementing the connect/disconnect contract shared by robots, teleoperators and their parts.

Every device exposes `is_connected`, `connect()` and `disconnect()`. The contract behind them is:

- `connect()` on a connected device is a no-op. On failure it tries to release every acquired resource.
- `disconnect()` is idempotent and best-effort: it can be called on a device that was never connected or
  is only partially connected, and it releases every resource it can before reporting failures.

Writing that by hand means the same bookkeeping in every device. `idempotent_connect` and `Cleanup`
provide it once, so a device only lists the resources it owns.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any

from .errors import DeviceNotConnectedError

logger = logging.getLogger(__name__)


class ConfiguredDevice:
    """Track setup separately from open ports for devices that need both.

    Include `self._configured` in `is_connected`. The connect decorator sets it only
    after setup returns. Entering `Cleanup(self)` revokes it before the first release.
    If any release fails, the next connect first retries the entire disconnect.
    """

    _configured: bool = False
    _cleanup_pending: bool = False


def idempotent_connect(connect: Callable[..., None]) -> Callable[..., None]:
    """Skip repeated connections and roll back failed setup, including on interruption.

    The decorated method returns immediately when `self.is_connected` is already `True`. Otherwise the body
    runs, and if it raises, `self.disconnect()` is called to release the acquired resources, then the
    original error propagates with a note naming the device. Should that cleanup fail too, both errors are
    raised together in a `BaseExceptionGroup` (`ExceptionGroup` for ordinary errors).

    The body only has to open what the device owns. Skipping resources that are already connected lets a
    retry resume after an earlier partial failure instead of tripping on an already-open port. It relies on
    `disconnect()` being safe to call in any state, which `Cleanup` provides.

    Args:
        connect (`Callable[..., None]`):
            The `connect` method to wrap. Its owner must expose `is_connected` and `disconnect()`.

    Returns:
        `Callable[..., None]`: The wrapped method.

    Example:
        ```python
        class MyRobot(Robot):
            @idempotent_connect
            def connect(self, calibrate: bool = True) -> None:
                if not self.bus.is_connected:
                    self.bus.connect()
                for cam in self.cameras.values():
                    if not cam.is_connected:
                        cam.connect()
                self.configure()
        ```
    """

    @wraps(connect)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> None:
        if self.is_connected:
            return
        if isinstance(self, ConfiguredDevice):
            if self._cleanup_pending:
                self.disconnect()
            self._configured = False
        try:
            connect(self, *args, **kwargs)
            if isinstance(self, ConfiguredDevice):
                self._configured = True
        except BaseException as connect_error:
            connect_error.add_note(f"while connecting {self}")
            try:
                self.disconnect()
            except BaseException as disconnect_error:
                disconnect_error.add_note(f"while rolling back the connection of {self}")
                raise BaseExceptionGroup(
                    f"Failed to connect {self} and to fully roll back",
                    [connect_error, disconnect_error],
                ) from None
            raise
        logger.info(f"{self} connected.")

    return wrapper


class Cleanup:
    """Run every release step even when some fail, then report what failed.

    Use it to write an idempotent, best-effort `disconnect()`. Each `step` block either runs to completion
    or records its exception, so one failing resource never prevents the others from being released. A
    `DeviceNotConnectedError` inside a step means the resource was already released and counts as success.

    Leaving the outer `with` block raises a single recorded failure as is, or a `BaseExceptionGroup` when
    several steps failed. Interrupts propagate after the remaining steps run. An error from the
    surrounding block is reported first if cleanup also fails.

    Args:
        owner (`object`):
            The device being released; its string form names it in error notes and logs.
        ignore (`tuple[type[Exception], ...]`, *optional*, defaults to `(DeviceNotConnectedError,)`):
            Exception types that mean "already released" and are silently accepted inside a step.

    Example:
        ```python
        def disconnect(self) -> None:
            with Cleanup(self) as cleanup:
                with cleanup.step("the motor bus"):
                    self.bus.disconnect()
                for name, cam in self.cameras.items():
                    with cleanup.step(f"camera '{name}'"):
                        cam.disconnect()
        ```
    """

    def __init__(
        self, owner: object, *, ignore: tuple[type[Exception], ...] = (DeviceNotConnectedError,)
    ) -> None:
        self._owner = owner
        self._ignore = ignore
        self._errors: list[BaseException] = []
        self._released = 0

    @contextmanager
    def step(self, what: str) -> Iterator[None]:
        """Run one release step, recording its failure instead of raising it.

        Args:
            what (`str`):
                What the step releases, e.g. `"the motor bus"`. Used in the note attached to a failure.

        Yields:
            `None`: Control returns to the block, whose statements run only up to the first failure.
        """
        try:
            yield
        except self._ignore:
            return
        except BaseException as exc:
            exc.add_note(f"while releasing {what} of {self._owner}")
            self._errors.append(exc)
            return
        self._released += 1

    def __enter__(self) -> "Cleanup":
        if isinstance(self._owner, ConfiguredDevice):
            self._owner._configured = False
            self._owner._cleanup_pending = True
        return self

    def __exit__(self, exc_type: Any, exc_value: BaseException | None, traceback: Any) -> bool:
        if exc_value is not None:
            if not self._errors:
                return False
            # Keep the original operation error first when a finally block also failed.
            self._errors.insert(0, exc_value)
        if len(self._errors) == 1:
            raise self._errors[0]
        if self._errors:
            raise BaseExceptionGroup(f"Failed to disconnect {self._owner}", self._errors) from None
        if isinstance(self._owner, ConfiguredDevice):
            self._owner._cleanup_pending = False
        if self._released:
            logger.info(f"{self._owner} disconnected.")
        return False
