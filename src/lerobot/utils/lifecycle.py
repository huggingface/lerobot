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
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from threading import Thread
from types import TracebackType
from typing import Any, Protocol, Self

from .errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

logger = logging.getLogger(__name__)


def join_thread(thread: Thread, *, timeout: float) -> None:
    """Wait for a started worker. A worker that never started needs no join."""
    if thread.is_alive():
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise TimeoutError(f"{thread.name} did not stop within {timeout} seconds")


class _Resource[**P](Protocol):
    """Existing buses and cameras can have different disconnect arguments."""

    @property
    def is_connected(self) -> bool: ...

    def disconnect(self, *args: P.args, **kwargs: P.kwargs) -> None: ...


class DeviceContext(ABC):
    """Own a connection for the duration of a single Python context."""

    _in_context = False

    @property
    @abstractmethod
    def is_connected(self) -> bool: ...

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @property
    def _has_open_connection(self) -> bool:
        return (
            self._in_context or (isinstance(self, ConfiguredDevice) and self._configured) or self.is_connected
        )

    def __enter__(self) -> Self:
        # Losing a camera changes readiness, but the outer context still owns the bus.
        if self._has_open_connection:
            raise DeviceAlreadyConnectedError(f"{self} already has an open connection.")
        self.connect()
        self._in_context = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.disconnect()
        except BaseException as error:
            error.add_note(f"while exiting the context for {self}")
            if exc_value is None:
                raise
            raise BaseExceptionGroup(
                f"An error occurred while using {self}, followed by a cleanup failure",
                [exc_value, error],
            ) from None
        finally:
            self._in_context = False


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
    def wrapper(self: DeviceContext, *args: Any, **kwargs: Any) -> None:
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
    or records its exception. Only tolerate a missing connection when closing an already released resource.
    A command such as a stop still needs to report a lost connection.

    Leaving the outer `with` block raises a single recorded failure as is, or a `BaseExceptionGroup` when
    several steps failed. Interrupts propagate after the remaining steps run. An error from the
    surrounding block is reported first if cleanup also fails.

    Args:
        owner (`object`):
            The device being released; its string form names it in error notes and logs.
        ignore (`tuple[type[Exception], ...]`, *optional*, defaults to `()`):
            Exception types that mean "already released" and are silently accepted inside a step.

    Example:
        ```python
        def disconnect(self) -> None:
            with Cleanup(self) as cleanup:
                cleanup.disconnect("the motor bus", self.bus)
                for name, cam in self.cameras.items():
                    cleanup.disconnect(f"camera '{name}'", cam)
        ```
    """

    def __init__(self, owner: object, *, ignore: tuple[type[Exception], ...] = ()) -> None:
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
        except BaseException as exc:
            self._record_error(what, exc)
        else:
            self._released += 1

    def _record_error(self, what: str, exc: BaseException) -> None:
        if not isinstance(exc, self._ignore):
            exc.add_note(f"while releasing {what} of {self._owner}")
            self._errors.append(exc)

    def disconnect[**P](self, what: str, resource: _Resource[P], *args: P.args, **kwargs: P.kwargs) -> None:
        """Always try to close the resource. Only tolerate a previously closed handle."""
        already_closed = False
        try:
            already_closed = not resource.is_connected
        except BaseException as exc:
            self._record_error(what, exc)

        try:
            resource.disconnect(*args, **kwargs)
        except BaseException as exc:
            if not (already_closed and isinstance(exc, DeviceNotConnectedError)):
                self._record_error(what, exc)
        else:
            self._released += 1

    def __enter__(self) -> "Cleanup":
        if isinstance(self._owner, ConfiguredDevice):
            self._owner._configured = False
            self._owner._cleanup_pending = True
        return self

    def __exit__(
        self, exc_type: Any, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        # A parent class may have finished its own cleanup before the subclass failed.
        if isinstance(self._owner, ConfiguredDevice):
            self._owner._cleanup_pending = exc_value is not None or bool(self._errors)
        if exc_value is not None:
            if not self._errors:
                return
            # Keep the original operation error first when a finally block also failed.
            self._errors.insert(0, exc_value)
        if len(self._errors) == 1:
            raise self._errors[0]
        if self._errors:
            raise BaseExceptionGroup(f"Failed to disconnect {self._owner}", self._errors) from None
        if self._released:
            logger.info(f"{self._owner} disconnected.")
