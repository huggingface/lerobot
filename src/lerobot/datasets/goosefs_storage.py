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
"""GooseFS storage adapters, bounded shard uploader, and fsspec integration for LeRobotDataset."""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import logging
import os
import posixpath
import shutil
import socket
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import fsspec
from fsspec.spec import AbstractBufferedFile, AbstractFileSystem

from lerobot.streaming import StorageLocation, parse_goosefs_uri
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.import_utils import _goosefs_available, _opendal_available, require_package

if TYPE_CHECKING:
    import goosefs
    import opendal
else:
    if _goosefs_available:
        import goosefs  # noqa: F401
    if _opendal_available:
        import opendal  # noqa: F401

logger = logging.getLogger(__name__)

VALID_WRITE_TYPES = frozenset({"MUST_CACHE", "TRY_CACHE", "CACHE_THROUGH", "THROUGH", "ASYNC_THROUGH"})
VALID_AUTH_TYPES = frozenset({"simple", "nosasl"})
VALID_BACKENDS = frozenset({"sdk", "opendal"})

DEFAULT_WRITE_TYPE = "CACHE_THROUGH"
DEFAULT_BLOCK_SIZE_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_CHUNK_SIZE_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_AUTH_TYPE = "simple"
DEFAULT_BACKEND: Literal["sdk", "opendal"] = "sdk"
DEFAULT_UPLOAD_WORKERS = 4
DEFAULT_UPLOAD_CHUNK_SIZE_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_META_SYNC_INTERVAL = 0

WRITING_MARKER_REL_PATH = ".lerobot_writing"
INFO_REL_PATH = "meta/info.json"
INFO_BAK_REL_PATH = "meta/info.json.bak"
STATS_REL_PATH = "meta/stats.json"
TASKS_REL_PATH = "meta/tasks.parquet"
COMMITS_REL_DIR = "meta/commits"
GENERATIONS_REL_DIR = "meta/generations"
COMMIT_PROTOCOL_VERSION = 1
DEFAULT_RETAINED_GENERATIONS = 3
TMP_PREFIX = ".lerobot.tmp."

_KNOWN_STORAGE_OPTION_KEYS = frozenset(
    {
        "goosefs_master_addr",
        "goosefs_root",
        "goosefs_write_type",
        "goosefs_block_size",
        "goosefs_chunk_size",
        "goosefs_auth_type",
        "goosefs_auth_username",
        "goosefs_config_file",
        "goosefs_backend",
        "goosefs_upload_workers",
        "goosefs_upload_max_pending",
        "goosefs_upload_chunk_size",
        "goosefs_meta_sync_interval",
        "goosefs_staging_dir",
        "goosefs_keep_staging",
        "goosefs_strict_lock",
    }
)

_SIZE_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}

_tracing_initialized = False
_tracing_lock = threading.Lock()
_tmp_seq = itertools.count(1)
_fsspec_registered = False
_fsspec_register_lock = threading.Lock()


def parse_space_size(value: str | int) -> int:
    """Parse a byte size with binary suffixes (``1KB = 1024``, matching Lance/GooseFS)."""
    if isinstance(value, bool):
        raise ValueError(f"Expected byte size integer or string, got bool: {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"Byte size must be positive, got {value}")
        return value
    raw = str(value).strip()
    if not raw:
        raise ValueError("Byte size string must not be empty")
    idx = 0
    while idx < len(raw) and raw[idx].isdigit():
        idx += 1
    num_part = raw[:idx]
    unit_part = raw[idx:].strip().upper()
    if not num_part or unit_part not in _SIZE_MULTIPLIERS:
        raise ValueError(
            f"Invalid byte size {value!r}; expected positive integer with optional B/KB/MB/GB/TB suffix"
        )
    size = int(num_part) * _SIZE_MULTIPLIERS[unit_part]
    if size <= 0:
        raise ValueError(f"Byte size must be positive, got {value!r}")
    return size


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def _status_flag(status: Any, attr: str, method: str, default: bool = False) -> bool:
    """Read a GooseFS URIStatus flag from either a bool field or a bound method.

    The real SDK exposes ``folder`` / ``completed`` as bools and ``is_folder()`` /
    ``is_completed()`` as methods. Unit-test mocks often set ``is_folder`` as a bool.
    ``getattr(status, "is_folder", False)`` is truthy for the unbound/bound method.
    """
    value = getattr(status, attr, None)
    if isinstance(value, bool):
        return value
    method_value = getattr(status, method, None)
    if callable(method_value):
        return bool(method_value())
    if isinstance(method_value, bool):
        return method_value
    return default


def normalize_rel_path(rel_path: str) -> str:
    """Validate and normalize a dataset-relative POSIX path (disallowing traversal or URIs)."""
    raw = str(rel_path).replace("\\", "/").strip()
    if "://" in raw:
        raise ValueError(f"Relative path must not be a full URI: {rel_path!r}")
    if raw.startswith("/"):
        raise ValueError(f"Relative path must not start with '/': {rel_path!r}")
    if not raw:
        return ""
    parts = [part for part in raw.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise ValueError(f"Relative path must not contain '.' or '..': {rel_path!r}")
    return "/".join(parts)


def _read_properties_file(path: Path) -> dict[str, str]:
    """Read key=value entries from a Java ``goosefs-site.properties`` file."""
    props: dict[str, str] = {}
    if not path.is_file():
        return props
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
            elif ":" in line:
                key, value = line.split(":", 1)
            else:
                continue
            props[key.strip()] = value.strip()
    return props


def _discover_properties_file(explicit: str | None) -> Path | None:
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"GooseFS properties file not found: {candidate}")
        return candidate
    env_file = os.environ.get("GOOSEFS_CONFIG_FILE")
    if env_file:
        candidate = Path(env_file).expanduser()
        if candidate.is_file():
            return candidate
    goosefs_home = os.environ.get("GOOSEFS_HOME")
    if goosefs_home:
        candidate = Path(goosefs_home).expanduser() / "conf" / "goosefs-site.properties"
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True)
class ExternalVideoReference:
    """Reference to a contiguous time interval ``[from_timestamp, to_timestamp)`` in an existing RGB MP4."""

    source_path: str
    from_timestamp: float
    to_timestamp: float

    def __post_init__(self) -> None:
        normalized = normalize_rel_path(self.source_path)
        if not normalized:
            raise ValueError("ExternalVideoReference.source_path must not be empty")
        object.__setattr__(self, "source_path", normalized)
        if self.from_timestamp < 0.0:
            raise ValueError(
                f"ExternalVideoReference.from_timestamp must be non-negative, got {self.from_timestamp}"
            )
        if self.to_timestamp <= self.from_timestamp:
            raise ValueError(
                "ExternalVideoReference.to_timestamp must be strictly greater than from_timestamp "
                f"(got from={self.from_timestamp}, to={self.to_timestamp})"
            )


@dataclass(frozen=True)
class GoosefsStorageConfig:
    """Resolved connection and write configuration for a GooseFS dataset URI.

    Key naming follows Lance's ``GooseFsStoreProvider`` (lowercase ``goosefs_*`` keys).
    Precedence rules match the underlying ``goosefs-sdk`` / OpenDAL behavior:

    - Connection & global transport parameters (``master_addr``, ``auth_type``,
      ``auth_username``, ``chunk_size``):
      ``GOOSEFS_*`` env > ``goosefs-site.properties`` > ``storage_options`` > URI authority > default.
    - Per-write policy parameters (``write_type``, ``block_size``):
      ``storage_options`` > ``GOOSEFS_*`` env > ``goosefs-site.properties`` > default
      (explicitly forwarded on every ``create_file`` call in ``GoosefsSdkAdapter``).
    - LeRobot extension parameters (``backend``, ``upload_workers``, ``upload_max_pending``,
      ``upload_chunk_size``, ``meta_sync_interval``, ``staging_dir``, ``keep_staging``,
      ``strict_lock``):
      ``storage_options`` > ``GOOSEFS_*`` env > default.
    """

    root_uri: str
    scheme: Literal["gfs", "goosefs"]
    master_addr: str
    uri_path: str
    goosefs_root: str = "/"
    write_type: str = DEFAULT_WRITE_TYPE
    block_size: int = DEFAULT_BLOCK_SIZE_BYTES
    chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES
    auth_type: str = DEFAULT_AUTH_TYPE
    auth_username: str | None = None
    config_file: str | None = None
    backend: Literal["sdk", "opendal"] = DEFAULT_BACKEND
    upload_workers: int = DEFAULT_UPLOAD_WORKERS
    upload_max_pending: int = DEFAULT_UPLOAD_WORKERS * 2
    upload_chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE_BYTES
    meta_sync_interval: int = DEFAULT_META_SYNC_INTERVAL
    staging_dir: str | None = None
    keep_staging: bool = False
    strict_lock: bool = False

    @property
    def base_path(self) -> str:
        """Absolute GooseFS namespace path combining ``goosefs_root`` and ``uri_path`` once.

        If ``uri_path`` already starts with ``goosefs_root``, the root is not prepended again.
        """
        root_clean = self.goosefs_root.strip("/")
        uri_clean = self.uri_path.strip("/")
        if root_clean and (uri_clean == root_clean or uri_clean.startswith(root_clean + "/")):
            combined = uri_clean
        else:
            combined = "/".join(part for part in (root_clean, uri_clean) if part)
        return "/" + combined if combined else "/"

    def default_staging_root(self) -> Path:
        """Deterministic per-process staging directory when no explicit ``staging_dir`` is set."""
        if self.staging_dir is not None:
            return Path(self.staging_dir).expanduser()
        digest = hashlib.sha256(f"{self.master_addr}:{self.base_path}".encode()).hexdigest()[:16]
        return HF_LEROBOT_HOME / "staging" / f"gfs-{digest}-{os.getpid()}"

    @classmethod
    def from_uri(
        cls,
        uri: str | Path,
        storage_options: Mapping[str, str] | None = None,
        *,
        staging_dir: str | Path | None = None,
    ) -> GoosefsStorageConfig:
        """Build a validated :class:`GoosefsStorageConfig` from a GooseFS URI, options, and env."""
        raw_uri = str(uri)
        scheme_str, authority, uri_path = parse_goosefs_uri(raw_uri)
        if scheme_str not in ("gfs", "goosefs"):
            raise ValueError(f"Unsupported GooseFS scheme: {scheme_str!r}")
        scheme: Literal["gfs", "goosefs"] = "gfs" if scheme_str == "gfs" else "goosefs"

        opts: dict[str, str] = {}
        if storage_options:
            for key, value in storage_options.items():
                if key != key.lower():
                    raise ValueError(
                        f"GooseFS storage_options key {key!r} must be lowercase "
                        f"(use {key.lower()!r} to match Lance/OpenDAL conventions)."
                    )
                if key not in _KNOWN_STORAGE_OPTION_KEYS:
                    raise ValueError(
                        f"Unknown GooseFS storage_options key {key!r}. "
                        f"Supported keys: {sorted(_KNOWN_STORAGE_OPTION_KEYS)}"
                    )
                opts[key] = str(value)

        props_path = _discover_properties_file(opts.get("goosefs_config_file"))
        props = _read_properties_file(props_path) if props_path is not None else {}

        # 1. Connection & global transport parameters: env > properties > storage_options > URI authority
        master_addr = (
            os.environ.get("GOOSEFS_MASTER_ADDR")
            or props.get("goosefs.master.rpc.addresses")
            or opts.get("goosefs_master_addr")
            or authority
        )
        if not master_addr or not master_addr.strip():
            raise ValueError(
                f"GooseFS master address could not be resolved for URI {raw_uri!r}. "
                "Provide it in the URI authority (e.g. gfs://host:9200/path), "
                "storage_options['goosefs_master_addr'], GOOSEFS_MASTER_ADDR, or goosefs-site.properties."
            )
        master_addr = master_addr.strip()

        goosefs_root = (
            opts.get("goosefs_root") or os.environ.get("GOOSEFS_ROOT") or props.get("goosefs.root") or "/"
        )
        if not goosefs_root.startswith("/"):
            goosefs_root = "/" + goosefs_root

        auth_type = (
            (
                os.environ.get("GOOSEFS_AUTH_TYPE")
                or props.get("goosefs.security.authentication.type")
                or opts.get("goosefs_auth_type")
                or DEFAULT_AUTH_TYPE
            )
            .strip()
            .lower()
        )
        if auth_type not in VALID_AUTH_TYPES:
            raise ValueError(
                f"Unsupported goosefs_auth_type {auth_type!r}; expected one of {sorted(VALID_AUTH_TYPES)}"
            )

        auth_username = (
            os.environ.get("GOOSEFS_AUTH_USERNAME")
            or props.get("goosefs.security.login.username")
            or opts.get("goosefs_auth_username")
            or None
        )

        raw_chunk_size: str | int = (
            os.environ.get("GOOSEFS_CHUNK_SIZE")
            or props.get("goosefs.user.network.data.transfer.chunk.size")
            or opts.get("goosefs_chunk_size")
            or DEFAULT_CHUNK_SIZE_BYTES
        )
        chunk_size = parse_space_size(raw_chunk_size)

        # 2. Per-write policy parameters: storage_options > env > properties > default
        write_type = (
            (
                opts.get("goosefs_write_type")
                or os.environ.get("GOOSEFS_WRITE_TYPE")
                or props.get("goosefs.user.file.writetype.default")
                or DEFAULT_WRITE_TYPE
            )
            .strip()
            .upper()
        )
        if write_type not in VALID_WRITE_TYPES:
            raise ValueError(
                f"Unsupported goosefs_write_type {write_type!r}; expected one of {sorted(VALID_WRITE_TYPES)}"
            )

        raw_block_size: str | int = (
            opts.get("goosefs_block_size")
            or os.environ.get("GOOSEFS_BLOCK_SIZE")
            or props.get("goosefs.user.block.size.bytes.default")
            or DEFAULT_BLOCK_SIZE_BYTES
        )
        block_size = parse_space_size(raw_block_size)

        # 3. LeRobot extension parameters: storage_options > env > default
        backend_raw = (
            (opts.get("goosefs_backend") or os.environ.get("GOOSEFS_LEROBOT_BACKEND") or DEFAULT_BACKEND)
            .strip()
            .lower()
        )
        if backend_raw not in VALID_BACKENDS:
            raise ValueError(
                f"Unsupported goosefs_backend {backend_raw!r}; expected one of {sorted(VALID_BACKENDS)}"
            )
        backend: Literal["sdk", "opendal"] = "sdk" if backend_raw == "sdk" else "opendal"

        upload_workers = int(
            opts.get("goosefs_upload_workers")
            or os.environ.get("GOOSEFS_UPLOAD_WORKERS")
            or DEFAULT_UPLOAD_WORKERS
        )
        if upload_workers <= 0:
            raise ValueError(f"goosefs_upload_workers must be positive, got {upload_workers}")

        raw_max_pending = opts.get("goosefs_upload_max_pending") or os.environ.get(
            "GOOSEFS_UPLOAD_MAX_PENDING"
        )
        upload_max_pending = int(raw_max_pending) if raw_max_pending is not None else upload_workers * 2
        if upload_max_pending <= 0:
            raise ValueError(f"goosefs_upload_max_pending must be positive, got {upload_max_pending}")

        raw_upload_chunk: str | int = (
            opts.get("goosefs_upload_chunk_size")
            or os.environ.get("GOOSEFS_UPLOAD_CHUNK_SIZE")
            or DEFAULT_UPLOAD_CHUNK_SIZE_BYTES
        )
        upload_chunk_size = parse_space_size(raw_upload_chunk)

        meta_sync_interval = int(
            opts.get("goosefs_meta_sync_interval")
            or os.environ.get("GOOSEFS_META_SYNC_INTERVAL")
            or DEFAULT_META_SYNC_INTERVAL
        )
        if meta_sync_interval < 0:
            raise ValueError(f"goosefs_meta_sync_interval must be non-negative, got {meta_sync_interval}")

        resolved_staging = (
            str(staging_dir)
            if staging_dir is not None
            else (opts.get("goosefs_staging_dir") or os.environ.get("GOOSEFS_STAGING_DIR") or None)
        )

        raw_keep = opts.get("goosefs_keep_staging") or os.environ.get("GOOSEFS_KEEP_STAGING")
        keep_staging = _parse_bool(raw_keep) if raw_keep is not None else False

        raw_strict_lock = opts.get("goosefs_strict_lock") or os.environ.get("GOOSEFS_STRICT_LOCK")
        strict_lock = _parse_bool(raw_strict_lock) if raw_strict_lock is not None else False

        normalized_root_uri = StorageLocation.parse(raw_uri).uri

        return cls(
            root_uri=normalized_root_uri,
            scheme=scheme,
            master_addr=master_addr,
            uri_path=uri_path,
            goosefs_root=goosefs_root,
            write_type=write_type,
            block_size=block_size,
            chunk_size=chunk_size,
            auth_type=auth_type,
            auth_username=auth_username,
            config_file=str(props_path) if props_path is not None else None,
            backend=backend,
            upload_workers=upload_workers,
            upload_max_pending=upload_max_pending,
            upload_chunk_size=upload_chunk_size,
            meta_sync_interval=meta_sync_interval,
            staging_dir=resolved_staging,
            keep_staging=keep_staging,
            strict_lock=strict_lock,
        )

    def to_sdk_properties(self) -> dict[str, str]:
        """Map config fields to ``goosefs-site.properties`` keys accepted by ``goosefs.Config``."""
        props: dict[str, str] = {
            "goosefs.user.file.writetype.default": self.write_type,
            "goosefs.user.block.size.bytes.default": str(self.block_size),
            "goosefs.user.network.data.transfer.chunk.size": str(self.chunk_size),
            "goosefs.security.authentication.type": self.auth_type,
            # Keep Config.root empty so GoosefsSdkAdapter owns full path resolution cleanly
            # and never double-prepends base_path.
            "goosefs.root": "",
        }
        if self.auth_username:
            props["goosefs.security.login.username"] = self.auth_username
        return props

    def to_sdk_config(self) -> Any:
        """Build a ``goosefs.Config`` instance with ``Config.root`` guaranteed empty."""
        require_package("goosefs", extra="goosefs")
        import goosefs as _goosefs

        props = self.to_sdk_properties()
        if self.config_file is not None:
            file_props = _read_properties_file(Path(self.config_file))
            merged = {**file_props, **props}
        else:
            merged = props
        return _goosefs.Config(self.master_addr, properties=merged)

    def to_opendal_options(self) -> dict[str, str]:
        """Build keyword arguments for ``opendal.Operator('goosefs', **opts)``."""
        opts: dict[str, str] = {
            "root": self.base_path,
            "master_addr": self.master_addr,
            "write_type": self.write_type,
            # OpenDAL expects plain integer byte strings (no "MB" suffixes).
            "block_size": str(self.block_size),
            "chunk_size": str(self.chunk_size),
            "auth_type": self.auth_type,
        }
        if self.auth_username:
            opts["auth_username"] = self.auth_username
        return opts


@runtime_checkable
class RemoteDatasetStore(Protocol):
    """Minimal storage protocol abstracting GooseFS SDK and OpenDAL backends."""

    @property
    def root_uri(self) -> str: ...

    @property
    def config(self) -> GoosefsStorageConfig: ...

    def exists(self, rel_path: str) -> bool: ...

    def stat_size(self, rel_path: str) -> int: ...

    def list_files(self, rel_prefix: str = "", *, recursive: bool = True) -> list[str]: ...

    def mkdir(self, rel_path: str = "", *, recursive: bool = True) -> None: ...

    def put_file(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        atomic: bool = False,
    ) -> int:
        """Stream-upload ``local_path`` to remote ``rel_path`` and return bytes written."""
        ...

    def put_bytes(
        self,
        data: bytes,
        rel_path: str,
        *,
        overwrite: bool = True,
        atomic: bool = True,
    ) -> int: ...

    def put_bytes_if_not_exists(self, data: bytes, rel_path: str) -> int:
        """Atomically publish ``data`` at ``rel_path`` only if absent, else raise ``FileExistsError``."""
        ...

    def get_file(self, rel_path: str, local_path: Path) -> Path: ...

    def read_bytes(self, rel_path: str) -> bytes: ...

    def read_range(self, rel_path: str, offset: int, length: int) -> bytes: ...

    def delete(self, rel_path: str, *, recursive: bool = False) -> None: ...

    def batch_delete(self, rel_paths: list[str]) -> None: ...

    def pull_directory(self, rel_prefix: str, local_dir: Path) -> list[Path]: ...

    def close(self) -> None: ...


def _maybe_enable_sdk_tracing() -> None:
    global _tracing_initialized
    level = os.environ.get("LEROBOT_GOOSEFS_TRACING_LEVEL")
    if not level or _tracing_initialized:
        return
    with _tracing_lock:
        if _tracing_initialized:
            return
        if _goosefs_available:
            import goosefs as _goosefs

            with contextlib.suppress(Exception):
                _goosefs.enable_tracing(level=level)
        _tracing_initialized = True


def _is_already_exists_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a GooseFS / OpenDAL create-if-absent conflict."""
    if isinstance(exc, FileExistsError):
        return True
    if _goosefs_available:
        import goosefs as _goosefs

        exc_mod = getattr(_goosefs, "exceptions", _goosefs)
        already_exists_cls = getattr(exc_mod, "AlreadyExists", None)
        if (
            isinstance(already_exists_cls, type)
            and issubclass(already_exists_cls, BaseException)
            and isinstance(exc, already_exists_cls)
        ):
            return True
    name = type(exc).__name__
    msg = str(exc)
    return (
        "AlreadyExists" in name
        or "ConditionNotMatch" in name
        or "AlreadyExists" in msg
        or "ConditionNotMatch" in msg
    )


class GoosefsSdkAdapter:
    """Default GooseFS backend powered directly by ``goosefs`` PyO3 (``goosefs-sdk``).

    - Immutable shards (Parquet/MP4) stream straight to their final path via ``create_file``
      (zero UFS copy+delete rename overhead under ``CACHE_THROUGH``).
    - ``FileWriter.__exit__`` automatically invokes ``cancel()`` on exception.
    - Authoritative metadata commits and writer locks use ``put_bytes_if_not_exists``
      (write sibling temp -> ``complete_file`` -> Master atomic no-replace ``rename``).
    - Standard v3 projection updates (``overwrite=True, atomic=True``) keep a sibling ``.bak``
      for best-effort exception recovery; readers and ``resume()`` rely on ``meta/commits/``
      so a hard crash during v3 view projection never loses committed state.
    - Fork-safe & pickleable: lazily initializes one ``Goosefs`` client per PID.
    """

    def __init__(
        self,
        config: GoosefsStorageConfig,
        *,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        verify_size: bool = True,
    ) -> None:
        self._config = config
        self._base_path = config.base_path
        self._max_retries = max_retries
        self._retry_base_delay_s = retry_base_delay_s
        self._verify_size = verify_size
        self._lock = threading.Lock()
        self._client: Any | None = None
        self._client_pid: int | None = None
        self._ensured_dirs: set[str] = set()
        _maybe_enable_sdk_tracing()

    @property
    def root_uri(self) -> str:
        return self._config.root_uri

    @property
    def config(self) -> GoosefsStorageConfig:
        return self._config

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_config": self._config,
            "_base_path": self._base_path,
            "_max_retries": self._max_retries,
            "_retry_base_delay_s": self._retry_base_delay_s,
            "_verify_size": self._verify_size,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._config = state["_config"]
        self._base_path = state["_base_path"]
        self._max_retries = state["_max_retries"]
        self._retry_base_delay_s = state["_retry_base_delay_s"]
        self._verify_size = state["_verify_size"]
        self._lock = threading.Lock()
        self._client = None
        self._client_pid = None
        self._ensured_dirs = set()

    def _get_client(self) -> Any:
        require_package("goosefs", extra="goosefs")
        import goosefs as _goosefs

        pid = os.getpid()
        if self._client is not None and self._client_pid == pid:
            return self._client
        with self._lock:
            if self._client is None or self._client_pid != pid:
                self._client = _goosefs.Goosefs(self._config.to_sdk_config())
                self._client_pid = pid
                self._ensured_dirs.clear()
            return self._client

    def _retryable_exceptions(self) -> tuple[type[BaseException], ...]:
        import goosefs.exceptions as gfs_exc

        return (
            gfs_exc.RpcError,
            gfs_exc.IoError,
            gfs_exc.MasterUnavailable,
            gfs_exc.NoWorkerAvailable,
        )

    def _full_path(self, rel_path: str) -> str:
        clean = normalize_rel_path(rel_path)
        if not clean:
            return self._base_path
        return posixpath.join(self._base_path, clean)

    def _to_rel_path(self, full_path: str) -> str:
        base = self._base_path.rstrip("/")
        if full_path == base or full_path == base + "/":
            return ""
        prefix = base + "/" if base else "/"
        if full_path.startswith(prefix):
            return full_path[len(prefix) :].lstrip("/")
        return full_path.lstrip("/")

    def _ensure_parent_dir(self, fs: Any, full_path: str) -> None:
        parent = posixpath.dirname(full_path)
        if not parent or parent == "/" or parent in self._ensured_dirs:
            return
        with self._lock:
            if parent in self._ensured_dirs:
                return
            fs.mkdir(parent, recursive=True)
            self._ensured_dirs.add(parent)

    def exists(self, rel_path: str) -> bool:
        fs = self._get_client()
        return bool(fs.exists(self._full_path(rel_path)))

    def stat_size(self, rel_path: str) -> int:
        fs = self._get_client()
        status = fs.get_status(self._full_path(rel_path))
        return int(status.length)

    def stat_info(self, rel_path: str) -> dict[str, Any]:
        """Return size, type, and stable cache fingerprint fields for fsspec/sidecar."""
        fs = self._get_client()
        full = self._full_path(rel_path)
        status = fs.get_status(full)
        is_dir = _status_flag(status, "folder", "is_folder")
        mtime_ms = int(getattr(status, "last_modification_time_ms", 0))
        file_id = int(getattr(status, "file_id", 0))
        return {
            "name": full,
            "size": 0 if is_dir else int(status.length),
            "type": "directory" if is_dir else "file",
            "mtime": mtime_ms / 1000.0,
            "etag": f"{file_id}:{mtime_ms}",
            "is_completed": _status_flag(status, "completed", "is_completed", default=True),
        }

    def list_files(self, rel_prefix: str = "", *, recursive: bool = True) -> list[str]:
        fs = self._get_client()
        target = self._full_path(rel_prefix)
        if not fs.exists(target):
            return []
        files: list[str] = []
        if recursive and hasattr(fs, "list_status_grouped"):
            grouped = fs.list_status_grouped(target, recursive=True)
            for statuses in grouped.values():
                for st in statuses:
                    if not _status_flag(st, "folder", "is_folder") and _status_flag(
                        st, "completed", "is_completed", default=True
                    ):
                        files.append(self._to_rel_path(st.path))
        else:
            for st in fs.list_status(target):
                if _status_flag(st, "folder", "is_folder"):
                    if recursive:
                        files.extend(self.list_files(self._to_rel_path(st.path), recursive=True))
                elif _status_flag(st, "completed", "is_completed", default=True):
                    files.append(self._to_rel_path(st.path))
        return sorted(files)

    def mkdir(self, rel_path: str = "", *, recursive: bool = True) -> None:
        fs = self._get_client()
        full = self._full_path(rel_path)
        fs.mkdir(full, recursive=recursive)
        with self._lock:
            self._ensured_dirs.add(full)

    def _stream_copy_with_retry(self, fs: Any, local_path: Path, dst: str) -> int:
        local_size = local_path.stat().st_size
        retryable = self._retryable_exceptions()
        chunk_size = self._config.upload_chunk_size
        last_exc: BaseException | None = None

        for attempt in range(self._max_retries + 1):
            try:
                written = 0
                with (
                    local_path.open("rb") as src_fh,
                    fs.create_file(
                        dst,
                        write_type=self._config.write_type,
                        block_size_bytes=self._config.block_size,
                        recursive=True,
                    ) as writer,
                ):
                    while True:
                        buf = src_fh.read(chunk_size)
                        if not buf:
                            break
                        writer.write(buf)
                        written += len(buf)
                if self._verify_size:
                    remote_size = int(fs.get_status(dst).length)
                    if remote_size != local_size:
                        raise OSError(
                            f"Uploaded size mismatch for {dst}: local={local_size} bytes, remote={remote_size} bytes"
                        )
                return written
            except retryable as exc:
                last_exc = exc
                with contextlib.suppress(Exception):
                    if fs.exists(dst):
                        fs.delete(dst, unchecked=True)
                if attempt == self._max_retries:
                    raise
                delay = self._retry_base_delay_s * (2**attempt)
                logger.warning(
                    "Transient GooseFS error uploading %s (attempt %d/%d): %s; retrying in %.2fs",
                    dst,
                    attempt + 1,
                    self._max_retries + 1,
                    exc,
                    delay,
                )
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _write_bytes_direct(self, fs: Any, data: bytes, dst: str) -> int:
        retryable = self._retryable_exceptions()
        for attempt in range(self._max_retries + 1):
            try:
                with fs.create_file(
                    dst,
                    write_type=self._config.write_type,
                    block_size_bytes=self._config.block_size,
                    recursive=True,
                ) as writer:
                    if data:
                        writer.write(data)
                return len(data)
            except retryable:
                with contextlib.suppress(Exception):
                    if fs.exists(dst):
                        fs.delete(dst, unchecked=True)
                if attempt == self._max_retries:
                    raise
                time.sleep(self._retry_base_delay_s * (2**attempt))
        raise RuntimeError("unreachable")

    def _temp_sibling_path(self, dst: str) -> str:
        parent = posixpath.dirname(dst)
        basename = posixpath.basename(dst)
        tmp_name = f"{TMP_PREFIX}{os.getpid()}.{next(_tmp_seq)}.{time.time_ns()}.{basename}"
        return posixpath.join(parent, tmp_name)

    def _swap_temp_into_dst(self, fs: Any, tmp: str, dst: str, *, overwrite: bool, backup_info: bool) -> None:
        """Replace ``dst`` with ``tmp``, restoring a sibling backup if rename does not land.

        ``backup_info`` keeps the historical ``meta/info.json.bak`` name. Every other metadata
        file uses ``dst + ".bak"``. Recovery runs only when ``dst`` is absent, so a rename that
        committed before its RPC error is left in place. This is not an atomic overwrite.
        """
        bak_path = self._full_path(INFO_BAK_REL_PATH) if backup_info else dst + ".bak"
        created_bak = False
        try:
            if overwrite and fs.exists(dst):
                old_bytes = self._read_all_full(fs, dst)
                if fs.exists(bak_path):
                    fs.delete(bak_path, unchecked=True)
                self._write_bytes_direct(fs, old_bytes, bak_path)
                created_bak = True
                fs.delete(dst, unchecked=True)
            fs.rename(tmp, dst)
        except Exception:
            # Do not overwrite a destination committed despite an RPC error.
            # Retain the backup if recovery also fails.
            if created_bak:
                with contextlib.suppress(Exception):
                    if not fs.exists(dst):
                        fs.rename(bak_path, dst)
            with contextlib.suppress(Exception):
                if fs.exists(tmp):
                    fs.delete(tmp, unchecked=True)
            raise
        else:
            if created_bak:
                with contextlib.suppress(Exception):
                    fs.delete(bak_path, unchecked=True)

    def put_file(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        atomic: bool = False,
    ) -> int:
        fs = self._get_client()
        clean_rel = normalize_rel_path(rel_path)
        dst = self._full_path(clean_rel)
        self._ensure_parent_dir(fs, dst)

        if atomic:
            tmp = self._temp_sibling_path(dst)
            written = self._stream_copy_with_retry(fs, local_path, tmp)
            self._swap_temp_into_dst(
                fs, tmp, dst, overwrite=overwrite, backup_info=(clean_rel == INFO_REL_PATH)
            )
            return written

        if overwrite and fs.exists(dst):
            fs.delete(dst, unchecked=True)
        return self._stream_copy_with_retry(fs, local_path, dst)

    def put_bytes(
        self,
        data: bytes,
        rel_path: str,
        *,
        overwrite: bool = True,
        atomic: bool = True,
    ) -> int:
        fs = self._get_client()
        clean_rel = normalize_rel_path(rel_path)
        dst = self._full_path(clean_rel)
        self._ensure_parent_dir(fs, dst)

        if atomic:
            tmp = self._temp_sibling_path(dst)
            written = self._write_bytes_direct(fs, data, tmp)
            self._swap_temp_into_dst(
                fs, tmp, dst, overwrite=overwrite, backup_info=(clean_rel == INFO_REL_PATH)
            )
            return written

        if overwrite and fs.exists(dst):
            fs.delete(dst, unchecked=True)
        return self._write_bytes_direct(fs, data, dst)

    def put_bytes_if_not_exists(self, data: bytes, rel_path: str) -> int:
        """Atomically publish ``data`` at ``rel_path`` only if absent.

        Writes to a sibling temp file, completes it, then executes GooseFS Master's atomic
        no-replace ``rename(tmp, dst)``. Exactly one concurrent caller can win the destination,
        and readers never observe an incomplete file.
        """
        fs = self._get_client()
        clean_rel = normalize_rel_path(rel_path)
        dst = self._full_path(clean_rel)
        self._ensure_parent_dir(fs, dst)

        tmp = self._temp_sibling_path(dst)
        written = self._write_bytes_direct(fs, data, tmp)
        try:
            fs.rename(tmp, dst)
        except Exception as exc:
            with contextlib.suppress(Exception):
                if fs.exists(tmp):
                    fs.delete(tmp, unchecked=True)
            if _is_already_exists_error(exc):
                raise FileExistsError(f"Remote GooseFS file already exists: {clean_rel}") from exc
            raise
        return written

    def _read_all_full(self, fs: Any, full_path: str) -> bytes:
        with fs.open_file(full_path) as reader:
            return bytes(reader.read())

    def read_bytes(self, rel_path: str) -> bytes:
        fs = self._get_client()
        return self._read_all_full(fs, self._full_path(rel_path))

    def read_range(self, rel_path: str, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise ValueError(f"offset and length must be non-negative, got offset={offset}, length={length}")
        if length == 0:
            return b""
        fs = self._get_client()
        full = self._full_path(rel_path)
        if hasattr(fs, "read_range"):
            return bytes(fs.read_range(full, offset, length))
        with fs.open_file(full) as reader:
            if hasattr(reader, "read_at"):
                return bytes(reader.read_at(offset, length))
            reader.seek(offset)
            return bytes(reader.read(length))

    def get_file(self, rel_path: str, local_path: Path) -> Path:
        fs = self._get_client()
        full = self._full_path(rel_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_size = self._config.upload_chunk_size
        with fs.open_file(full) as reader, local_path.open("wb") as out_fh:
            while True:
                buf = reader.read(chunk_size)
                if not buf:
                    break
                out_fh.write(buf)
        return local_path

    def delete(self, rel_path: str, *, recursive: bool = False) -> None:
        fs = self._get_client()
        full = self._full_path(rel_path)
        if fs.exists(full):
            fs.delete(full, recursive=recursive, unchecked=True)

    def batch_delete(self, rel_paths: list[str]) -> None:
        if not rel_paths:
            return
        fs = self._get_client()
        full_paths = [self._full_path(p) for p in rel_paths]
        if hasattr(fs, "batch_delete"):
            fs.batch_delete(full_paths)
        else:
            for path in full_paths:
                if fs.exists(path):
                    fs.delete(path, unchecked=True)

    def pull_directory(self, rel_prefix: str, local_dir: Path) -> list[Path]:
        """Download all committed files under ``rel_prefix`` into ``local_dir``, skipping temp/bak files."""
        prefix_clean = normalize_rel_path(rel_prefix)
        rel_files = self.list_files(prefix_clean, recursive=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        strip_prefix = f"{prefix_clean}/" if prefix_clean else ""
        for rel in rel_files:
            basename = posixpath.basename(rel)
            if basename.startswith(TMP_PREFIX) or basename.endswith(".bak"):
                continue
            sub_rel = rel[len(strip_prefix) :] if strip_prefix and rel.startswith(strip_prefix) else rel
            if prefix_clean == "meta" and (
                sub_rel.startswith("commits/") or sub_rel.startswith("generations/")
            ):
                continue
            dest = local_dir / sub_rel
            downloaded.append(self.get_file(rel, dest))
        return downloaded

    def close(self) -> None:
        with self._lock:
            self._client = None
            self._client_pid = None
            self._ensured_dirs.clear()


class GoosefsOpenDalAdapter:
    """Optional GooseFS backend backed by Python ``opendal.Operator('goosefs', ...)``.

    Requires an ``opendal`` wheel compiled with the ``services-goosefs`` feature.
    Note: OpenDAL's GooseFS writer uses temp + rename unconditionally, which triggers
    COS copy+delete overhead under ``CACHE_THROUGH``.
    """

    def __init__(self, config: GoosefsStorageConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._op: Any | None = None
        self._op_pid: int | None = None
        if config.write_type == "CACHE_THROUGH":
            logger.info(
                "GoosefsOpenDalAdapter uses OpenDAL's temp+rename publish protocol; under "
                "CACHE_THROUGH on COS UFS this adds per-file rename latency. Consider "
                "goosefs_backend='sdk' for zero-rename immutable shard writes."
            )

    @property
    def root_uri(self) -> str:
        return self._config.root_uri

    @property
    def config(self) -> GoosefsStorageConfig:
        return self._config

    def _get_op(self) -> Any:
        require_package("opendal", extra="goosefs-opendal")
        import opendal as _opendal

        pid = os.getpid()
        if self._op is not None and self._op_pid == pid:
            return self._op
        with self._lock:
            if self._op is None or self._op_pid != pid:
                self._op = _opendal.Operator("goosefs", **self._config.to_opendal_options())
                self._op_pid = pid
            return self._op

    def exists(self, rel_path: str) -> bool:
        return bool(self._get_op().exists(normalize_rel_path(rel_path)))

    def stat_size(self, rel_path: str) -> int:
        meta = self._get_op().stat(normalize_rel_path(rel_path))
        return int(meta.content_length)

    def list_files(self, rel_prefix: str = "", *, recursive: bool = True) -> list[str]:
        op = self._get_op()
        prefix = normalize_rel_path(rel_prefix)
        dir_prefix = f"{prefix}/" if prefix else ""
        if dir_prefix and not op.exists(dir_prefix):
            return []
        files: list[str] = []
        for entry in op.list(dir_prefix, recursive=recursive):
            if not entry.path.endswith("/"):
                files.append(entry.path.lstrip("/"))
        return sorted(files)

    def mkdir(self, rel_path: str = "", *, recursive: bool = True) -> None:
        del recursive
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        op.create_dir(f"{clean}/" if clean else "/")

    def put_file(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        atomic: bool = False,
    ) -> int:
        del atomic
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        if not overwrite and op.exists(clean):
            raise FileExistsError(f"Remote GooseFS file already exists: {clean}")
        written = 0
        chunk_size = self._config.upload_chunk_size
        with local_path.open("rb") as src_fh, op.open(clean, "wb") as dst_fh:
            while True:
                buf = src_fh.read(chunk_size)
                if not buf:
                    break
                dst_fh.write(buf)
                written += len(buf)
        return written

    def put_bytes(
        self,
        data: bytes,
        rel_path: str,
        *,
        overwrite: bool = True,
        atomic: bool = True,
    ) -> int:
        del atomic
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        if not overwrite and op.exists(clean):
            raise FileExistsError(f"Remote GooseFS file already exists: {clean}")
        op.write(clean, data)
        return len(data)

    def put_bytes_if_not_exists(self, data: bytes, rel_path: str) -> int:
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        cap = op.capability() if hasattr(op, "capability") else None
        if cap is not None and not getattr(cap, "write_with_if_not_exists", False):
            raise NotImplementedError(
                "GoosefsOpenDalAdapter requires an opendal build with write_with_if_not_exists "
                "support for atomic create-if-absent commits; use goosefs_backend='sdk'."
            )
        try:
            op.write(clean, data, if_not_exists=True)
        except TypeError as exc:
            raise NotImplementedError(
                "Installed opendal Python binding does not support write(..., if_not_exists=True); "
                "use goosefs_backend='sdk' for atomic commits."
            ) from exc
        except Exception as exc:
            if _is_already_exists_error(exc):
                raise FileExistsError(f"Remote GooseFS file already exists: {clean}") from exc
            raise
        return len(data)

    def get_file(self, rel_path: str, local_path: Path) -> Path:
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_size = self._config.upload_chunk_size
        with op.open(clean, "rb") as src_fh, local_path.open("wb") as out_fh:
            while True:
                buf = src_fh.read(chunk_size)
                if not buf:
                    break
                out_fh.write(buf)
        return local_path

    def read_bytes(self, rel_path: str) -> bytes:
        return bytes(self._get_op().read(normalize_rel_path(rel_path)))

    def read_range(self, rel_path: str, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise ValueError(f"offset and length must be non-negative, got offset={offset}, length={length}")
        if length == 0:
            return b""
        return bytes(self._get_op().read(normalize_rel_path(rel_path), offset=offset, size=length))

    def delete(self, rel_path: str, *, recursive: bool = False) -> None:
        op = self._get_op()
        clean = normalize_rel_path(rel_path)
        if recursive:
            op.remove_all(f"{clean}/" if clean else "/")
        else:
            op.delete(clean)

    def batch_delete(self, rel_paths: list[str]) -> None:
        if not rel_paths:
            return
        op = self._get_op()
        cleaned = [normalize_rel_path(p) for p in rel_paths]
        if hasattr(op, "delete_many"):
            op.delete_many(cleaned)
        else:
            for p in cleaned:
                op.delete(p)

    def pull_directory(self, rel_prefix: str, local_dir: Path) -> list[Path]:
        prefix_clean = normalize_rel_path(rel_prefix)
        rel_files = self.list_files(prefix_clean, recursive=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        strip_prefix = f"{prefix_clean}/" if prefix_clean else ""
        for rel in rel_files:
            basename = posixpath.basename(rel)
            if basename.startswith(TMP_PREFIX) or basename.endswith(".bak"):
                continue
            sub_rel = rel[len(strip_prefix) :] if strip_prefix and rel.startswith(strip_prefix) else rel
            if prefix_clean == "meta" and (
                sub_rel.startswith("commits/") or sub_rel.startswith("generations/")
            ):
                continue
            dest = local_dir / sub_rel
            downloaded.append(self.get_file(rel, dest))
        return downloaded

    def close(self) -> None:
        with self._lock:
            self._op = None
            self._op_pid = None


class GoosefsCommitConflictError(FileExistsError):
    """Raised when a GooseFS metadata commit loses an atomic version-number or lock race."""


@dataclass(frozen=True)
class GoosefsCommitManifest:
    """Immutable commit record published atomically under ``meta/commits/{version:012d}.json``.

    Every entry in ``files`` maps a canonical LeRobot v3 relative path (e.g. ``meta/info.json``,
    ``meta/episodes/chunk-000/file-000.parquet``) to an immutable remote path that was completed
    before this manifest was renamed into place.
    """

    version: int
    parent_version: int
    session_id: str
    committed_at: float
    total_episodes: int
    total_frames: int
    files: dict[str, str]
    protocol_version: int = COMMIT_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "version": self.version,
            "parent_version": self.parent_version,
            "session_id": self.session_id,
            "committed_at": self.committed_at,
            "total_episodes": self.total_episodes,
            "total_frames": self.total_frames,
            "files": dict(sorted(self.files.items())),
        }

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> GoosefsCommitManifest:
        raw = json.loads(data.decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Invalid GooseFS commit manifest: expected JSON object")
        proto = int(raw.get("protocol_version", 0))
        if proto != COMMIT_PROTOCOL_VERSION:
            raise ValueError(
                f"Unsupported GooseFS commit protocol_version={proto}; expected {COMMIT_PROTOCOL_VERSION}"
            )
        files_raw = raw.get("files")
        if not isinstance(files_raw, dict) or INFO_REL_PATH not in files_raw:
            raise ValueError(f"Invalid GooseFS commit manifest: missing {INFO_REL_PATH!r} in files")
        return cls(
            version=int(raw["version"]),
            parent_version=int(raw.get("parent_version", 0)),
            session_id=str(raw.get("session_id", "")),
            committed_at=float(raw.get("committed_at", 0.0)),
            total_episodes=int(raw.get("total_episodes", 0)),
            total_frames=int(raw.get("total_frames", 0)),
            files={normalize_rel_path(str(k)): normalize_rel_path(str(v)) for k, v in files_raw.items()},
            protocol_version=proto,
        )


def commit_rel_path(version: int) -> str:
    """Return the canonical remote relative path for commit ``version``."""
    if version <= 0:
        raise ValueError(f"Commit version must be positive, got {version}")
    return f"{COMMITS_REL_DIR}/{version:012d}.json"


def generation_rel_dir(version: int, session_id: str) -> str:
    """Return the session-scoped immutable generation directory for ``(version, session_id)``."""
    if version <= 0:
        raise ValueError(f"Generation version must be positive, got {version}")
    clean_sid = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))[:16] or "session"
    return f"{GENERATIONS_REL_DIR}/{version:012d}-{clean_sid}"


def parse_commit_version(rel_path: str) -> int | None:
    """Extract the integer commit version from a path under ``meta/commits/``, else ``None``."""
    clean = normalize_rel_path(rel_path)
    prefix = f"{COMMITS_REL_DIR}/"
    if not clean.startswith(prefix):
        return None
    name = clean[len(prefix) :]
    if "/" in name or not name.endswith(".json"):
        return None
    stem = name[: -len(".json")]
    if not stem.isdigit():
        return None
    version = int(stem)
    return version if version > 0 else None


def find_latest_commit(store: RemoteDatasetStore) -> GoosefsCommitManifest | None:
    """Return the highest committed :class:`GoosefsCommitManifest`, or ``None`` for legacy datasets."""
    commit_entries: list[tuple[int, str]] = []
    for rel in store.list_files(COMMITS_REL_DIR, recursive=False):
        ver = parse_commit_version(rel)
        if ver is not None:
            commit_entries.append((ver, rel))
    if not commit_entries:
        return None
    commit_entries.sort(key=lambda item: item[0], reverse=True)
    _, latest_rel = commit_entries[0]
    return GoosefsCommitManifest.from_bytes(store.read_bytes(latest_rel))


def materialize_committed_metadata(
    store: RemoteDatasetStore,
    local_root: Path,
    *,
    latest_commit: GoosefsCommitManifest | None = None,
) -> GoosefsCommitManifest | None:
    """Download authoritative committed metadata into ``local_root / 'meta'``.

    Prefers the highest commit manifest under ``meta/commits/``. Falls back to standard legacy
    ``meta/info.json`` + ``pull_directory('meta', ...)`` when no commit log exists yet.
    """
    manifest = latest_commit if latest_commit is not None else find_latest_commit(store)
    meta_local = local_root / "meta"
    if manifest is not None:
        if meta_local.exists():
            shutil.rmtree(meta_local)
        meta_local.mkdir(parents=True, exist_ok=True)
        for canonical_rel, remote_rel in sorted(manifest.files.items()):
            store.get_file(remote_rel, local_root / canonical_rel)
        return manifest

    if not store.exists(INFO_REL_PATH):
        if store.exists(INFO_BAK_REL_PATH):
            raise FileNotFoundError(
                f"GooseFS dataset at {store.root_uri} is missing {INFO_REL_PATH}, but "
                f"{INFO_BAK_REL_PATH} exists (previous finalize likely crashed mid-swap). "
                f"Inspect and restore {INFO_BAK_REL_PATH} to {INFO_REL_PATH} before resuming."
            )
        raise FileNotFoundError(f"GooseFS dataset metadata not found at {store.root_uri}/{INFO_REL_PATH}")

    if meta_local.exists():
        shutil.rmtree(meta_local)
    store.pull_directory("meta", meta_local)
    return None


def read_writer_lock(store: RemoteDatasetStore) -> dict[str, Any] | None:
    """Read the remote ``.lerobot_writing`` lock payload, or ``None`` if absent/unreadable."""
    if not store.exists(WRITING_MARKER_REL_PATH):
        return None
    try:
        raw = json.loads(store.read_bytes(WRITING_MARKER_REL_PATH).decode("utf-8"))
        return raw if isinstance(raw, dict) else {"raw": raw}
    except Exception as exc:
        logger.warning(
            "Existing writer lock %s at %s could not be read (%s); treating as incomplete/stale.",
            WRITING_MARKER_REL_PATH,
            store.root_uri,
            exc,
        )
        return {"unreadable": True, "error": str(exc)}


def acquire_writer_lock(
    store: RemoteDatasetStore,
    *,
    session_id: str,
    base_version: int,
    allow_takeover: bool,
) -> bool:
    """Atomically acquire ``.lerobot_writing`` via ``put_bytes_if_not_exists``.

    Returns ``True`` if a stale lock existed and was taken over, ``False`` on clean acquisition.
    """
    payload = json.dumps(
        {
            "session_id": session_id,
            "base_version": base_version,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": time.time(),
        }
    ).encode("utf-8")

    try:
        store.put_bytes_if_not_exists(payload, WRITING_MARKER_REL_PATH)
        return False
    except FileExistsError:
        existing = read_writer_lock(store)
        if not allow_takeover:
            raise FileExistsError(
                f"GooseFS dataset at {store.root_uri} already has an active writer lock "
                f"({WRITING_MARKER_REL_PATH}: {existing}). Wait for the active writer to finish, "
                "or resume without goosefs_strict_lock=true to take over a crashed session."
            ) from None

        logger.warning(
            "Taking over existing %s lock at %s (previous owner: %s); "
            "cleaning residual temporary metadata files and uncommitted orphan shards.",
            WRITING_MARKER_REL_PATH,
            store.root_uri,
            existing,
        )
        store.delete(WRITING_MARKER_REL_PATH)
        try:
            store.put_bytes_if_not_exists(payload, WRITING_MARKER_REL_PATH)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Concurrent writer raced to acquire {WRITING_MARKER_REL_PATH} at {store.root_uri}."
            ) from exc
        return True


def verify_writer_lock(store: RemoteDatasetStore, *, session_id: str) -> None:
    """Verify this session still owns ``.lerobot_writing``; raise on lock loss."""
    lock = read_writer_lock(store)
    if lock is None or lock.get("session_id") != session_id:
        raise GoosefsCommitConflictError(
            f"Lost GooseFS writer lock at {store.root_uri} (expected session_id={session_id!r}, "
            f"found {lock!r}). Another writer took over this dataset."
        )


def release_writer_lock(store: RemoteDatasetStore, *, session_id: str) -> None:
    """Release ``.lerobot_writing`` only if it is still owned by ``session_id``."""
    lock = read_writer_lock(store)
    if lock is not None and lock.get("session_id") == session_id:
        with contextlib.suppress(Exception):
            store.delete(WRITING_MARKER_REL_PATH)


def project_v3_metadata_view(
    store: RemoteDatasetStore,
    local_root: Path,
    manifest: GoosefsCommitManifest,
    *,
    session_id: str | None = None,
) -> bool:
    """Project a committed manifest onto standard LeRobot v3 ``meta/*`` paths.

    Runs only after ``meta/commits/{version:012d}.json`` is durably committed and verifies
    that ``manifest`` is still the latest commit so a stale writer never overwrites a newer
    v3 view. ``meta/info.json`` is always published last.
    """
    latest = find_latest_commit(store)
    if latest is None or latest.version != manifest.version or latest.session_id != manifest.session_id:
        logger.warning(
            "Skipping v3 metadata projection for commit v%d at %s; remote head is already v%s.",
            manifest.version,
            store.root_uri,
            latest.version if latest is not None else None,
        )
        return False
    if session_id is not None:
        lock = read_writer_lock(store)
        if lock is not None and lock.get("session_id") != session_id:
            logger.warning(
                "Skipping v3 metadata projection for commit v%d at %s; writer lock is now owned by %s.",
                manifest.version,
                store.root_uri,
                lock.get("session_id"),
            )
            return False

    # 1. Project any episode shards stored in a generation copy or missing at canonical path
    for canonical_rel, remote_rel in sorted(manifest.files.items()):
        if not canonical_rel.startswith("meta/episodes/"):
            continue
        local_ep = local_root / canonical_rel
        if not local_ep.is_file():
            continue
        if remote_rel != canonical_rel or not store.exists(canonical_rel):
            store.put_file(local_ep, canonical_rel, overwrite=True, atomic=True)

    # 2. Project meta/tasks.parquet
    if TASKS_REL_PATH in manifest.files:
        tasks_local = local_root / TASKS_REL_PATH
        if tasks_local.is_file():
            store.put_file(tasks_local, TASKS_REL_PATH, overwrite=True, atomic=True)

    # 3. Project meta/stats.json
    if STATS_REL_PATH in manifest.files:
        stats_local = local_root / STATS_REL_PATH
        if stats_local.is_file():
            store.put_file(stats_local, STATS_REL_PATH, overwrite=True, atomic=True)

    # 4. Project meta/info.json VERY LAST
    if INFO_REL_PATH in manifest.files:
        info_local = local_root / INFO_REL_PATH
        if info_local.is_file():
            store.put_file(info_local, INFO_REL_PATH, overwrite=True, atomic=True)

    # 5. Remove any leftover .bak files under meta/ now that standard v3 view is aligned
    stale_baks = [
        rel for rel in store.list_files("meta", recursive=False) if posixpath.basename(rel).endswith(".bak")
    ]
    if stale_baks:
        with contextlib.suppress(Exception):
            store.batch_delete(stale_baks)
    return True


def prune_old_generations(
    store: RemoteDatasetStore,
    *,
    latest_version: int,
    keep_versions: int = DEFAULT_RETAINED_GENERATIONS,
) -> list[str]:
    """Prune unreferenced/old generation artifacts while preserving all ``meta/commits/*.json`` files.

    Commit manifests under ``meta/commits/`` are kept permanently so commit version numbers stay
    strictly monotonic and stale writers remain fenced forever.
    """
    if keep_versions <= 0:
        raise ValueError(f"keep_versions must be positive, got {keep_versions}")

    commit_entries: list[tuple[int, str]] = []
    for rel in store.list_files(COMMITS_REL_DIR, recursive=False):
        ver = parse_commit_version(rel)
        if ver is not None and ver <= latest_version:
            commit_entries.append((ver, rel))
    commit_entries.sort(key=lambda item: item[0], reverse=True)

    retained_remote_paths: set[str] = set()
    for _, commit_rel in commit_entries[:keep_versions]:
        with contextlib.suppress(Exception):
            manifest = GoosefsCommitManifest.from_bytes(store.read_bytes(commit_rel))
            retained_remote_paths.update(manifest.files.values())

    gen_files = store.list_files(GENERATIONS_REL_DIR, recursive=True)
    if not gen_files:
        return []

    files_by_gen_dir: dict[str, list[str]] = {}
    prefix = f"{GENERATIONS_REL_DIR}/"
    for rel in gen_files:
        if not rel.startswith(prefix):
            continue
        sub = rel[len(prefix) :]
        gen_name = sub.split("/", 1)[0]
        gen_dir = f"{GENERATIONS_REL_DIR}/{gen_name}"
        files_by_gen_dir.setdefault(gen_dir, []).append(rel)

    pruned: list[str] = []
    partial_deletes: list[str] = []
    for gen_dir, members in sorted(files_by_gen_dir.items()):
        stale = [rel for rel in members if rel not in retained_remote_paths]
        if not stale:
            continue
        if len(stale) == len(members):
            with contextlib.suppress(Exception):
                store.delete(gen_dir, recursive=True)
                pruned.extend(stale)
        else:
            partial_deletes.extend(stale)

    if partial_deletes:
        with contextlib.suppress(Exception):
            store.batch_delete(partial_deletes)
            pruned.extend(partial_deletes)
    return pruned


def create_remote_dataset_store(
    uri: str | Path,
    storage_options: Mapping[str, str] | None = None,
    *,
    staging_dir: str | Path | None = None,
) -> RemoteDatasetStore:
    """Create the configured GooseFS :class:`RemoteDatasetStore` backend for ``uri``."""
    cfg = GoosefsStorageConfig.from_uri(uri, storage_options=storage_options, staging_dir=staging_dir)
    logger.info(
        "Initialized GooseFS remote store: root=%s backend=%s write_type=%s block_size=%d "
        "upload_workers=%d max_pending=%d",
        cfg.root_uri,
        cfg.backend,
        cfg.write_type,
        cfg.block_size,
        cfg.upload_workers,
        cfg.upload_max_pending,
    )
    if cfg.backend == "opendal":
        return GoosefsOpenDalAdapter(cfg)
    return GoosefsSdkAdapter(cfg)


class RemoteShardUploader:
    """Bounded-concurrency background uploader for sealed dataset shards.

    Provides strict backpressure via a ``BoundedSemaphore`` (always released in ``finally``),
    fail-fast error propagation, and optional post-upload local deletion for data/video shards
    (never deleting ``meta/`` files prematurely).
    """

    def __init__(
        self,
        store: RemoteDatasetStore,
        *,
        max_workers: int | None = None,
        max_pending: int | None = None,
        delete_after_upload: bool = True,
    ) -> None:
        self._store = store
        workers = max_workers if max_workers is not None else store.config.upload_workers
        pending = max_pending if max_pending is not None else store.config.upload_max_pending
        if workers <= 0:
            raise ValueError(f"max_workers must be positive, got {workers}")
        if pending <= 0:
            raise ValueError(f"max_pending must be positive, got {pending}")

        self._delete_after_upload = delete_after_upload
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gfs-upload")
        self._sem = threading.BoundedSemaphore(pending)
        self._lock = threading.Lock()
        self._futures: list[tuple[str, Future[int]]] = []
        self._first_error: BaseException | None = None
        self._first_error_rel_path: str | None = None
        self._closed = False
        self.total_uploaded_files = 0
        self.total_uploaded_bytes = 0

    @property
    def has_error(self) -> bool:
        with self._lock:
            return self._first_error is not None

    def _raise_if_failed(self) -> None:
        with self._lock:
            err = self._first_error
            rel = self._first_error_rel_path
        if err is not None:
            raise RuntimeError(f"GooseFS shard upload failed for {rel!r}: {err}") from err

    def submit(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        atomic: bool = False,
        delete_local: bool | None = None,
    ) -> None:
        """Queue a sealed local shard for asynchronous upload to GooseFS."""
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("Cannot submit to a closed RemoteShardUploader")

        clean_rel = normalize_rel_path(rel_path)
        # Never delete local meta/ files while the writer is alive.
        should_delete = (
            self._delete_after_upload if delete_local is None else delete_local
        ) and not clean_rel.startswith("meta/")

        self._sem.acquire()
        try:
            self._raise_if_failed()

            def _worker() -> int:
                t0 = time.perf_counter()
                try:
                    nbytes = self._store.put_file(
                        local_path,
                        clean_rel,
                        overwrite=overwrite,
                        atomic=atomic,
                    )
                    if should_delete and local_path.exists():
                        local_path.unlink()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    mb = nbytes / (1024 * 1024)
                    mb_s = mb / max(elapsed_ms / 1000.0, 1e-6)
                    logger.debug(
                        "Uploaded GooseFS shard %s (%.2f MiB in %.1f ms, %.1f MiB/s)",
                        clean_rel,
                        mb,
                        elapsed_ms,
                        mb_s,
                    )
                    with self._lock:
                        self.total_uploaded_files += 1
                        self.total_uploaded_bytes += nbytes
                    return nbytes
                except BaseException as exc:
                    with self._lock:
                        if self._first_error is None:
                            self._first_error = exc
                            self._first_error_rel_path = clean_rel
                    logger.error("Failed uploading GooseFS shard %s: %s", clean_rel, exc)
                    raise
                finally:
                    self._sem.release()

            fut = self._pool.submit(_worker)
            with self._lock:
                self._futures.append((clean_rel, fut))
        except BaseException:
            # Only release here if pool.submit itself failed before _worker took ownership.
            self._sem.release()
            raise

    def wait_all(self, *, shutdown: bool = True) -> None:
        """Wait for all queued uploads to finish; raises on any upload failure."""
        with self._lock:
            pending = list(self._futures)
            self._futures.clear()

        if pending:
            wait([f for _, f in pending])
            for rel, fut in pending:
                exc = fut.exception()
                if exc is not None:
                    with self._lock:
                        if self._first_error is None:
                            self._first_error = exc
                            self._first_error_rel_path = rel

        if shutdown and not self._closed:
            self._pool.shutdown(wait=True)
            self._closed = True

        self._raise_if_failed()

    def cancel_all(self) -> None:
        """Best-effort cancellation for error/GC teardown (never raises)."""
        with self._lock:
            pending = list(self._futures)
            self._futures.clear()
        for _, fut in pending:
            fut.cancel()
        if not self._closed:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._closed = True


class GoosefsFsspecFile(AbstractBufferedFile):
    """Read-only seekable file backed by :meth:`GoosefsSdkAdapter.read_range`."""

    def __init__(
        self,
        fs: GoosefsFsspecFileSystem,
        path: str,
        mode: str = "rb",
        block_size: int | str = "default",
        autocommit: bool = True,
        cache_type: str = "readahead",
        **kwargs: Any,
    ) -> None:
        if "w" in mode or "a" in mode or "+" in mode:
            raise NotImplementedError(
                "GoosefsFsspecFile is read-only; write datasets via LeRobotDataset.create()"
            )
        super().__init__(
            fs,
            path,
            mode=mode,
            block_size=block_size,
            autocommit=autocommit,
            cache_type=cache_type,
            **kwargs,
        )

    def _fetch_range(self, start: int, end: int) -> bytes:
        length = max(0, end - start)
        if length == 0:
            return b""
        rel = self.fs._strip_protocol_to_rel(self.path)
        return self.fs._store.read_range(rel, start, length)


class GoosefsFsspecFileSystem(AbstractFileSystem):
    """Read-only ``fsspec`` filesystem bridging ``gfs://`` and ``goosefs://`` to GooseFS SDK."""

    protocol = ("gfs", "goosefs")

    def __init__(
        self,
        *args: Any,
        store: RemoteDatasetStore | None = None,
        root_uri: str | None = None,
        **storage_options: Any,
    ) -> None:
        super().__init__(*args, **storage_options)
        # Injected stores are already rooted at the dataset. URL-created stores are rooted at
        # goosefs_root, and URL paths are cluster-absolute, so only that root prefix is removed.
        self._dataset_rooted = store is not None
        if store is not None:
            self._store = store
        else:
            # Extract known goosefs_* keys and build a store rooted at "/" on the target cluster.
            gfs_opts = {
                k: str(v)
                for k, v in storage_options.items()
                if k in _KNOWN_STORAGE_OPTION_KEYS and v is not None
            }
            target_uri = root_uri or "goosefs:///"
            self._store = create_remote_dataset_store(target_uri, storage_options=gfs_opts)

    @classmethod
    def _strip_protocol(cls, path: str | list[str]) -> Any:
        if isinstance(path, list):
            return [cls._strip_protocol(p) for p in path]
        text = str(path)
        if text.startswith(("gfs://", "goosefs://")):
            _, _, norm_path = parse_goosefs_uri(text)
            return norm_path
        return "/" + text.lstrip("/")

    @staticmethod
    def _get_kwargs_from_urls(path: str) -> dict[str, Any]:
        if path.startswith(("gfs://", "goosefs://")):
            scheme, authority, _ = parse_goosefs_uri(path)
            root_uri = f"{scheme}://{authority or ''}/"
            return {"root_uri": root_uri}
        return {}

    def _strip_protocol_to_rel(self, path: str) -> str:
        stripped = str(self._strip_protocol(path))
        if self._dataset_rooted:
            prefix = self._store.config.base_path.rstrip("/")
        else:
            prefix = self._store.config.goosefs_root.rstrip("/")
        if prefix and prefix != "/" and stripped.startswith(prefix + "/"):
            return stripped[len(prefix) + 1 :]
        if prefix and stripped == prefix:
            return ""
        return stripped.lstrip("/")

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        if isinstance(self._store, GoosefsSdkAdapter):
            return self._store.stat_info(rel)
        size = self._store.stat_size(rel)
        return {"name": self._strip_protocol(path), "size": size, "type": "file"}

    def ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        files = self._store.list_files(rel, recursive=False)
        if not detail:
            return ["/" + f.lstrip("/") for f in files]
        return [self.info(f) for f in files]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **kwargs: Any) -> bytes:
        del kwargs
        rel = self._strip_protocol_to_rel(path)
        if start is None and end is None:
            return self._store.read_bytes(rel)
        size = self._store.stat_size(rel)
        s = 0 if start is None else (max(0, size + start) if start < 0 else start)
        e = size if end is None else (max(0, size + end) if end < 0 else min(end, size))
        return self._store.read_range(rel, s, max(0, e - s))

    def _open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        autocommit: bool = True,
        cache_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> io.BufferedIOBase | AbstractBufferedFile:
        return GoosefsFsspecFile(
            self,
            path,
            mode=mode,
            block_size=block_size or "default",
            autocommit=autocommit,
            cache_options=cache_options,
            **kwargs,
        )


def register_goosefs_fsspec() -> None:
    """Register ``gfs://`` and ``goosefs://`` protocols with ``fsspec`` (idempotent)."""
    global _fsspec_registered
    if _fsspec_registered:
        return
    with _fsspec_register_lock:
        if _fsspec_registered:
            return
        for scheme in ("gfs", "goosefs"):
            fsspec.register_implementation(scheme, GoosefsFsspecFileSystem, clobber=True)
        _fsspec_registered = True
