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

from __future__ import annotations

import importlib
import logging
import sys
import threading
from importlib.metadata import distributions
from pathlib import Path
from types import FrameType, ModuleType
from typing import TYPE_CHECKING, Literal

# Root parsing is shared with the streaming primitives, which cannot depend on this package.
from lerobot.streaming import (
    LocationKind,
    StorageLocation,
    hf_bucket_uri,
    hf_dataset_uri,
)

if TYPE_CHECKING:
    from .dataset_metadata import LeRobotDatasetMetadata
    from .dataset_reader import BaseDatasetReader

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_FORMAT = "lerobot"

DATASET_PLUGIN_PREFIX = "lerobot_dataset_"

# Supported non-default storage formats and the module implementing each.
# Modules are imported lazily so their optional dependencies stay optional;
# each must expose a ``DATASET_READER`` class implementing
# :class:`~lerobot.datasets.dataset_reader.BaseDatasetReader` (constructed with
# the keyword arguments ``meta``, ``root``, ``episodes``, ``delta_timestamps``,
# ``image_transforms``, ``tolerance_s``, ``revision``, ``return_uint8``,
# ``depth_output_unit`` and ``token``, plus ``video_decoder_cache_size`` when
# the caller sets it) and a ``localize_root`` hook for object-store roots.
# Non-empty ``storage_options`` are forwarded to both the reader and the hook
# when supplied by the caller.
_DATASET_READER_MODULES: dict[str, str] = {"lance": "lerobot.datasets.lance_backend"}

# Formats two or more installed packages disagree over, mapped to a description
# of each claimant. Such a format is deliberately absent from the registry
# above: reading it raises rather than picking a winner. See
# :func:`_discover_plugin_readers`.
_AMBIGUOUS_READER_PROVIDERS: dict[str, list[str]] = {}
# Resolved plugin claims for each format plugins serve or contest, as
# format -> module -> providers. An explicit registration removes its format.
_PLUGIN_READER_PROVIDERS: dict[str, dict[str, set[str]]] = {}
_PLUGINS_DISCOVERED = False
_DISCOVERY_LOCK = threading.Condition(threading.RLock())
_DISCOVERY_THREAD: int | None = None
# Import-time calls are claims, not explicit application choices. Keep them, with
# the module that made them, until a lookup after that module finished importing.
_PLUGIN_READER_CLAIMS: dict[str, tuple[ModuleType, dict[str, set[str]]]] = {}


def _importing_dataset_plugin() -> str | None:
    """Identify registration through an importing plugin, including helper calls."""
    frame: FrameType | None = sys._getframe(1)
    try:
        while frame is not None:
            name: str = frame.f_globals.get("__name__", "").partition(".")[0]
            spec = getattr(sys.modules.get(name), "__spec__", None)
            if name.startswith(DATASET_PLUGIN_PREFIX) and getattr(spec, "_initializing", False):
                return name
            frame = frame.f_back
    finally:
        del frame
    return None


def register_dataset_reader(storage_format: str, module: str) -> None:
    """Register a reader module, or declare a claim from a plugin's ``__init__.py``.

    Installed ``lerobot_dataset_*`` packages call this while importing. Their
    claims are recorded and resolved together, by the same rules, at the first
    registry lookup after the package has finished importing; a package whose
    import fails contributes none. An application call outside a plugin import
    explicitly selects a module and clears any conflict; once discovery has
    run, it first resolves the claims of packages that have finished importing.
    """
    caller = _importing_dataset_plugin()
    with _DISCOVERY_LOCK:
        if caller is not None:
            package = sys.modules[caller]
            record = _PLUGIN_READER_CLAIMS.get(caller)
            if record is None or record[0] is not package:
                record = (package, {})
                _PLUGIN_READER_CLAIMS[caller] = record
            record[1].setdefault(storage_format, set()).add(module)
            return
        if _PLUGINS_DISCOVERED:
            _resolve_plugin_claims({})
        existing = _DATASET_READER_MODULES.get(storage_format, module)
        if storage_format == DEFAULT_STORAGE_FORMAT or existing != module:
            raise ValueError(f"storage_format {storage_format!r} is already registered.")
        _DATASET_READER_MODULES[storage_format] = module
        _AMBIGUOUS_READER_PROVIDERS.pop(storage_format, None)
        _PLUGIN_READER_PROVIDERS.pop(storage_format, None)


def _discover_plugin_readers() -> None:
    """Import installed dataset plugins once, then resolve recorded claims.

    Used by both CLI startup and library lookups. Concurrent callers wait for
    the complete registry. Imports run outside the condition lock: an import
    started in another thread may itself need to call register_dataset_reader.
    A scan interrupted by ``KeyboardInterrupt`` or ``SystemExit`` is not
    recorded as complete, so the next lookup scans again. Every call resolves
    the claims of packages that have finished importing since the last one.
    """
    global _PLUGINS_DISCOVERED, _DISCOVERY_THREAD
    with _DISCOVERY_LOCK:
        while _DISCOVERY_THREAD is not None:
            if threading.get_ident() == _DISCOVERY_THREAD or _importing_dataset_plugin() is not None:
                raise RuntimeError("Dataset plugin initializers must not open datasets during discovery.")
            _DISCOVERY_LOCK.wait()
        if _PLUGINS_DISCOVERED:
            _resolve_plugin_claims({})
            return
        _DISCOVERY_THREAD = threading.get_ident()
    versions: dict[str, str] = {}
    interrupted = False
    try:
        _import_plugin_packages(versions)
    except BaseException as error:
        interrupted = not isinstance(error, Exception)
        raise
    finally:
        with _DISCOVERY_LOCK:
            try:
                if not interrupted:
                    _resolve_plugin_claims(versions)
                    _PLUGINS_DISCOVERED = True
            finally:
                _DISCOVERY_THREAD = None
                _DISCOVERY_LOCK.notify_all()


def _import_plugin_packages(versions: dict[str, str]) -> None:
    """Import prefixed distributions, recording the version of each that imports."""
    try:
        discovered = list(distributions())
    except Exception as error:  # pragma: no cover -- importlib.metadata is robust
        logger.warning("Could not discover dataset plugins: %s", type(error).__name__)
        return

    for dist in discovered:
        name = dist.metadata.get("Name", "")
        if not name.startswith(DATASET_PLUGIN_PREFIX):
            continue
        try:
            importlib.import_module(name)
        except BaseException as error:
            # A failed initializer may already have declared some formats. None
            # of those claims may survive to shadow a working package.
            with _DISCOVERY_LOCK:
                _PLUGIN_READER_CLAIMS.pop(name, None)
            if not isinstance(error, Exception):
                raise
            logger.warning("Ignoring dataset plugin %s: import raised %s", name, type(error).__name__)
            continue
        versions[name] = dist.version


def _resolve_plugin_claims(versions: dict[str, str]) -> None:
    """Resolve the recorded claims of every package that has finished importing.

    Called with the discovery condition lock held, whether the package was
    scanned or imported directly, before or after discovery. A package still
    initializing keeps its claims recorded: its import can still fail.
    """
    claims: dict[str, dict[str, set[str]]] = {}  # format -> module -> providers
    finished: list[str] = []
    for name, (package, declared) in list(_PLUGIN_READER_CLAIMS.items()):
        # A manual import may have failed and then been retried successfully
        # without declaring the same formats. Its old module instance must not
        # contribute claims to the successful import.
        if sys.modules.get(name) is not package:
            del _PLUGIN_READER_CLAIMS[name]
            continue
        if getattr(package.__spec__, "_initializing", False):
            continue
        finished.append(name)
        label = f"{name} {versions[name]}" if name in versions else name
        for storage_format, modules in declared.items():
            for module in modules:
                claims.setdefault(storage_format, {}).setdefault(module, set()).add(f"{label} -> {module}")
    _register_plugin_claims(claims)
    for name in finished:
        del _PLUGIN_READER_CLAIMS[name]


def _register_plugin_claims(claims: dict[str, dict[str, set[str]]]) -> None:
    """Apply collected plugin claims while holding the discovery condition lock."""

    for storage_format, by_module in claims.items():
        if storage_format == DEFAULT_STORAGE_FORMAT or (
            storage_format in _DATASET_READER_MODULES and storage_format not in _PLUGIN_READER_PROVIDERS
        ):
            incumbent = _DATASET_READER_MODULES.get(storage_format, "lerobot.datasets.dataset_reader")
            ignored = sorted(
                provider for module, group in by_module.items() if module != incumbent for provider in group
            )
            if ignored:
                logger.warning(
                    "Ignoring dataset reader plugin(s) for storage_format %r [%s]: that format is "
                    "already served by %r.",
                    storage_format,
                    "; ".join(ignored),
                    incumbent,
                )
            continue
        resolved = _PLUGIN_READER_PROVIDERS.setdefault(storage_format, {})
        for module, group in by_module.items():
            resolved.setdefault(module, set()).update(group)
        if len(resolved) > 1:
            # Recorded, not raised: a conflict over one format must not stop
            # datasets in every other format from loading. _reader_module()
            # raises when this format is the one actually asked for.
            providers = sorted({provider for group in resolved.values() for provider in group})
            _DATASET_READER_MODULES.pop(storage_format, None)
            _AMBIGUOUS_READER_PROVIDERS[storage_format] = providers
            logger.warning(
                "storage_format %r is claimed by %d reader modules [%s]; it will not be "
                "loaded until one is uninstalled or register_dataset_reader() picks one.",
                storage_format,
                len(resolved),
                "; ".join(providers),
            )
            continue
        _DATASET_READER_MODULES[storage_format] = next(iter(resolved))


def is_remote_uri(root: str | Path) -> bool:
    """True for object-store style roots (``hf://…``, ``file://…``, …)."""
    return StorageLocation.parse(root).is_remote


def dataset_location(
    repo_id: str,
    root: str | Path | None = None,
    repo_type: Literal["dataset", "bucket"] = "dataset",
    subfolder: str | None = None,
) -> StorageLocation:
    """Where a dataset's files live: an explicit ``root``, else its Hub repository or bucket."""
    if root is not None:
        return StorageLocation.parse(root)
    return StorageLocation.parse(
        hf_bucket_uri(repo_id, subfolder)
        if repo_type == "bucket"
        else hf_dataset_uri(repo_id, path=subfolder)
    )


def is_bucket_root(repo_id: str, root: str | Path | None) -> bool:
    """True when ``root`` is the ``hf://buckets/OWNER/BUCKET`` URI of ``repo_id``'s bucket.

    The inverse of ``LeRobotDataset`` deriving ``hf://buckets/{repo_id}`` from
    ``repo_type="bucket"``: streaming readers treat such a root as bucket mode.
    """
    if root is None:
        return False
    location = StorageLocation.parse(root)
    if location.kind is not LocationKind.HF_BUCKET:
        return False
    if location.path_in_repo:
        raise ValueError(
            f"Expected a bucket root of the form {hf_bucket_uri('OWNER/BUCKET')}, got {str(root)!r}. "
            f"Pass the path inside the bucket as subfolder={location.path_in_repo!r}."
        )
    if location.repo_id != repo_id:
        raise ValueError(f"Bucket root {str(root)!r} does not match repo_id {repo_id!r}.")
    return True


def _ambiguous_format_error(storage_format: str) -> ValueError:
    """Explain a format two installed packages claim, and how to settle it."""
    providers = "\n  ".join(_AMBIGUOUS_READER_PROVIDERS[storage_format])
    return ValueError(
        f"storage_format {storage_format!r} is claimed by more than one reader module, so "
        f"which reader serves it is ambiguous:\n  {providers}\n"
        f"Uninstall all but one, or choose explicitly before opening the dataset:\n"
        f"  from lerobot.datasets.storage import register_dataset_reader\n"
        f'  register_dataset_reader("{storage_format}", "<module>")'
    )


def _reader_module(storage_format: str):
    _discover_plugin_readers()
    module_name = _DATASET_READER_MODULES.get(storage_format)
    if module_name is None:
        if storage_format in _AMBIGUOUS_READER_PROVIDERS:
            raise _ambiguous_format_error(storage_format)
        raise ValueError(
            f"Unknown storage_format {storage_format!r}. Supported formats: "
            f"{[DEFAULT_STORAGE_FORMAT, *_DATASET_READER_MODULES]}."
        )
    return importlib.import_module(module_name)


def make_dataset_reader(storage_format: str, **kwargs) -> BaseDatasetReader:
    """Instantiate the reader class serving ``storage_format``."""
    if storage_format == DEFAULT_STORAGE_FORMAT:
        from .dataset_reader import DatasetReader  # noqa: PLC0415  (import cycle)

        return DatasetReader(**kwargs)
    return _reader_module(storage_format).DATASET_READER(**kwargs)


def _probe_note(storage_format: str, error: Exception, storage_options: dict[str, str] | None) -> str:
    """Say, in fixed library-written words, why probing ``storage_format`` did not succeed.

    Never the error's own text: it may quote credentials or a signed root, and
    every backend tried before the owner receives them.
    """
    if isinstance(error, FileNotFoundError):
        return "not found"
    if isinstance(error, ImportError):
        if storage_format == "lance":
            return "optional dependencies missing; install them with: pip install 'lerobot[lancedb]'"
        return "optional dependencies missing"
    if (
        storage_format == "lance"
        and isinstance(error, ValueError)
        and any(key.lower() == "revision" for key in storage_options or {})
    ):
        return "storage_options must not contain 'revision'; use the revision argument instead"
    return "probe failed; check the connection settings and access to the root"


def localize_remote_root(
    repo_id: str | None,
    root: str | Path,
    revision: str | None = None,
    token: str | bool | None = None,
    force_cache_sync: bool = False,
    *,
    storage_options: dict[str, str] | None = None,
) -> Path:
    """Materialize ``meta/`` for an object-store dataset and return the local dir holding it.

    The format cannot be read from ``meta/info.json`` before ``meta/`` exists
    locally, so each backend is asked in turn to recognize and localize the
    root, until one succeeds. Data files are never downloaded — backends read
    them in place. ``storage_options`` configures the connection used to read
    remote metadata.

    A backend that raises ``FileNotFoundError`` does not own the root, one that
    raises ``ImportError`` lacks its optional dependencies, and any other error
    is a failed probe; in every case the next backend is still tried. If none
    succeeds and every backend raised one of the first two, ``FileNotFoundError``
    is raised. A failed probe or a contested format left unprobed makes the
    result inconclusive instead, and ``RuntimeError`` is raised: a format that
    could not be checked does not show the dataset is absent.
    """
    _discover_plugin_readers()
    attempts: list[str] = []
    inconclusive = bool(_AMBIGUOUS_READER_PROVIDERS)
    options_kwargs = {"storage_options": storage_options} if storage_options else {}
    for storage_format, module_name in list(_DATASET_READER_MODULES.items()):
        stage = "import"
        try:
            module = _reader_module(storage_format)
            stage = "localize_root lookup"
            hook = module.localize_root
            stage = "localize_root"
            return hook(
                repo_id, root, revision, token=token, force_cache_sync=force_cache_sync, **options_kwargs
            )
        except Exception as error:
            # One backend failing must not stop the probe from reaching the others.
            inconclusive = inconclusive or not isinstance(error, (FileNotFoundError, ImportError))
            attempts.append(
                f"{storage_format} ({module_name}): {stage} raised {type(error).__name__}; "
                f"{_probe_note(storage_format, error, storage_options)}"
            )
    for storage_format in sorted(_AMBIGUOUS_READER_PROVIDERS):
        # A format no backend could be chosen for was never probed; say so here
        # rather than let it read as "that dataset does not exist".
        attempts.append(f"{storage_format}: not probed. {_ambiguous_format_error(storage_format)}")
    tried = "".join(f"\n- {attempt}" for attempt in attempts)
    hint = (
        f"For {DEFAULT_STORAGE_FORMAT!r} datasets on an HF Storage Bucket, use "
        "repo_type='bucket' with dataset.streaming=true."
    )
    if inconclusive:
        raise RuntimeError(
            "Could not localize the dataset root: no storage backend recognized it, but some formats "
            "could not be checked (a failed probe or a contested format), so this does not show "
            f"that no dataset exists there. Tried:{tried}\n{hint}"
        )
    raise FileNotFoundError(f"No dataset found at the given root. Tried:{tried}\n{hint}")


def load_dataset_metadata(
    repo_id: str,
    root: str | Path | None = None,
    revision: str | None = None,
    repo_type: Literal["dataset", "bucket"] = "dataset",
    token: str | bool | None = None,
    force_cache_sync: bool = False,
    *,
    storage_options: dict[str, str] | None = None,
    subfolder: str | None = None,
) -> LeRobotDatasetMetadata:
    """Load dataset metadata wherever the dataset lives.

    Same as constructing :class:`LeRobotDatasetMetadata` directly, except that a
    remote object-store ``root`` has its ``meta/`` localized first.
    """
    from .dataset_metadata import LeRobotDatasetMetadata  # noqa: PLC0415  (import cycle)

    if root is not None and is_remote_uri(root):
        if subfolder is not None:
            raise ValueError(
                f"subfolder={subfolder!r} cannot be combined with object-store root {str(root)!r}. "
                "Include the subfolder in root for remote map-style loading, or use StreamingLeRobotDataset "
                "for default-format buckets."
            )
        root = localize_remote_root(
            repo_id,
            root,
            revision,
            token=token,
            force_cache_sync=force_cache_sync,
            storage_options=storage_options,
        )
        force_cache_sync = False  # the localized meta/ is already fresh
    return LeRobotDatasetMetadata(
        repo_id,
        root=root,
        revision=revision,
        repo_type=repo_type,
        token=token,
        force_cache_sync=force_cache_sync,
        subfolder=subfolder,
    )
