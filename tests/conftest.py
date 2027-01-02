#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import functools
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import traceback
from collections.abc import Iterator
from pathlib import Path

import draccus.wrappers.docstring as _draccus_docstring
import httpx
import pytest
import torch
import yaml
from huggingface_hub import constants as hf_constants
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from huggingface_hub.utils import set_client_factory

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.utils.import_utils import is_package_available
from tests.utils import DEVICE

# On every `draccus.parse()`, draccus rebuilds each dataclass field's help text by
# re-reading and re-parsing the class source (draccus.wrappers.docstring). For a config
# as large as TrainPipelineConfig this costs ~2.5s per parse — negligible for the single
# parse a CLI does, but tests parse configs hundreds of times. The source can't change
# within a run, so memoize it for the whole test session.
_draccus_docstring.get_attribute_docstring = functools.cache(_draccus_docstring.get_attribute_docstring)

# Import fixture modules as plugins.
# Fixtures that depend on optional packages are only registered when those packages are available,
# so that tests can be collected and run even with a minimal install.
pytest_plugins = [
    "tests.fixtures.cadence",
    "tests.fixtures.optimizers",
    "tests.fixtures.sim_server",
]

if is_package_available("datasets"):
    pytest_plugins += [
        "tests.fixtures.dataset_factories",
        "tests.fixtures.files",
        "tests.fixtures.hub",
    ]


@pytest.fixture
def restore_torch_backend_flags() -> Iterator[None]:
    """Restore training's global backend settings without monkeypatching dynamic attributes."""
    benchmark = torch.backends.cudnn.benchmark
    deterministic = torch.backends.cudnn.deterministic
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


# Marks selecting the tests of each Fast Tests tier (`-m dataset`, see .github/workflows/fast_tests.yml);
# every other test is marked `base`. Marks only select tests: skipping when an extra is missing is still
# done by `pytest.importorskip` and friends.
TIER_MARKS = ("dataset", "hardware", "viz")


# The GPU Tests job (`-m gpu`, see .github/workflows/full_tests.yml) only runs tests marked `gpu`. The mark is added
# to policy tests, `require_cuda` tests and tests skipped without CUDA; other tests that use CUDA mark themselves.
# An unmarked test that skips for lack of CUDA fails instead, so it cannot silently miss the GPU job.
POLICY_TESTS = Path(__file__).parent / "policies"
NEEDS_GPU_REASON = re.compile(r"cuda|gpu|accelerator", re.IGNORECASE)


def _needs_gpu(item) -> bool:
    if item.path.is_relative_to(POLICY_TESTS) or getattr(
        getattr(item, "function", None), "requires_cuda", False
    ):
        return True
    return any(NEEDS_GPU_REASON.search(mark.kwargs.get("reason", "")) for mark in item.iter_markers("skipif"))


# Tests run offline: the Hugging Face Hub is unreachable unless `--hub` is passed. Tests that need the Hub are
# marked `hub` and skipped without it; Full Tests and GPU Tests pass `--hub`, which also lifts the guard for the
# tests that only run there (they need extras Fast Tests does not install). Hub calls in other tests should use
# local fixtures or mocks (tests/fixtures/hub.py).
HUB_OPTION = "--hub"
HUB_HINT = (
    "This test reached for the Hugging Face Hub, which tests cannot do by default. Build what it needs locally "
    f"(tests/fixtures/) or mock the call; if it really needs the Hub, mark it `@pytest.mark.hub` and run it with "
    f"`{HUB_OPTION}`."
)


class HubAccessInTestsError(OfflineModeIsEnabled):
    """Raised for any request to the Hugging Face Hub made by a test run without `--hub`."""


def _refuse_hub_request(request: httpx.Request) -> None:
    raise HubAccessInTestsError(f"Cannot reach {request.url}. {HUB_HINT}")


def _go_offline(config) -> None:
    """Put the Hub in offline mode for the whole session, as an offline user would see it."""
    monkeypatch = pytest.MonkeyPatch()
    config.add_cleanup(monkeypatch.undo)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # read by subprocesses and by libraries imported later
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    if (datasets_config := sys.modules.get("datasets.config")) is not None:
        monkeypatch.setattr(datasets_config, "HF_HUB_OFFLINE", True)
    # Requests that still go out (offline mode does not stop every code path) fail with the hint.
    set_client_factory(lambda: httpx.Client(event_hooks={"request": [_refuse_hub_request]}))


def _is_hub_error(exc: BaseException | None) -> bool:
    """Whether `exc`, or an exception it was raised from, comes from the Hub being offline."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (OfflineModeIsEnabled, LocalEntryNotFoundError)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def pytest_addoption(parser):
    parser.addoption(
        HUB_OPTION,
        action="store_true",
        help="Allow Hugging Face Hub access: run the tests marked `hub` and let every test go online.",
    )


def _write_libero_config(config) -> None:
    """Give an installed LIBERO its default config, which it otherwise asks for on stdin when imported."""
    spec = importlib.util.find_spec("libero")
    if spec is None or spec.origin is None or "LIBERO_CONFIG_PATH" in os.environ:
        return
    root = Path(spec.origin).parent / "libero"
    paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": root.parent / "datasets",
        "assets": root / "assets",
    }
    config_dir = tempfile.mkdtemp(prefix="libero_config_")
    config.add_cleanup(functools.partial(shutil.rmtree, config_dir, ignore_errors=True))
    Path(config_dir, "config.yaml").write_text(
        yaml.safe_dump({key: str(path) for key, path in paths.items()})
    )
    os.environ["LIBERO_CONFIG_PATH"] = config_dir


def pytest_configure(config):
    config.addinivalue_line("markers", "base: Fast Tests base tier (added to tests without a tier mark)")
    for mark in TIER_MARKS:
        config.addinivalue_line("markers", f"{mark}: Fast Tests tier that installs the `{mark}` extra")
    config.addinivalue_line(
        "markers", "gpu: run by the GPU Tests job (added to policy tests and `require_cuda` tests)"
    )
    config.addinivalue_line(
        "markers",
        f"hub: needs the Hugging Face Hub; skipped unless `{HUB_OPTION}` is passed (Full Tests passes it)",
    )
    if not config.getoption(HUB_OPTION, default=False):
        _go_offline(config)
    _write_libero_config(config)


@pytest.hookimpl(tryfirst=True)  # before `-m` deselects by mark
def pytest_collection_modifyitems(config, items):
    skip_hub = pytest.mark.skip(reason=f"needs the Hugging Face Hub: run with `{HUB_OPTION}`")
    run_hub = config.getoption(HUB_OPTION, default=False)
    for item in items:
        if not run_hub and item.get_closest_marker("hub") is not None:
            item.add_marker(skip_hub)
        if not any(mark.name in TIER_MARKS for mark in item.iter_markers()):
            item.add_marker(pytest.mark.base)
        if _needs_gpu(item):
            item.add_marker(pytest.mark.gpu)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None and _is_hub_error(call.excinfo.value):
        report.sections.append(("Hugging Face Hub", HUB_HINT))
    if report.skipped and isinstance(report.longrepr, tuple) and item.get_closest_marker("gpu") is None:
        reason = report.longrepr[2]
        if NEEDS_GPU_REASON.search(reason):
            report.outcome = "failed"
            report.longrepr = (
                f"{item.nodeid} skips without CUDA ({reason}) but is not marked `gpu`: add `@pytest.mark.gpu`"
            )


def pytest_collection_finish():
    print(f"\nTesting with {DEVICE=}")


def _is_serial_exception(exc: Exception) -> bool:
    """Check if an exception is a SerialException without requiring pyserial."""
    if not is_package_available("pyserial", import_name="serial"):
        return False
    from serial import SerialException

    return isinstance(exc, SerialException)


def _check_component_availability(component_type, available_components, make_component):
    """Generic helper to check if a hardware component is available"""
    if component_type not in available_components:
        raise ValueError(
            f"The {component_type} type is not valid. Expected one of these '{available_components}'"
        )

    try:
        component = make_component(component_type)
        component.connect()
        del component
        return True

    except Exception as e:
        print(f"\nA {component_type} is not available.")

        if isinstance(e, ModuleNotFoundError):
            print(f"\nInstall module '{e.name}'")
        elif _is_serial_exception(e):
            print("\nNo physical device detected.")
        elif isinstance(e, ValueError) and "camera_index" in str(e):
            print("\nNo physical camera detected.")
        else:
            traceback.print_exc()

        return False


@pytest.fixture
def patch_builtins_input(monkeypatch):
    def print_text(text=None):
        if text is not None:
            print(text)

    monkeypatch.setattr("builtins.input", print_text)


@pytest.fixture
def policy_feature_factory():
    """PolicyFeature factory"""

    def _pf(ft: FeatureType, shape: tuple[int, ...]) -> PolicyFeature:
        return PolicyFeature(type=ft, shape=shape)

    return _pf


def assert_contract_is_typed(features: dict[PipelineFeatureType, dict[str, PolicyFeature]]) -> None:
    assert isinstance(features, dict)
    assert all(isinstance(k, PipelineFeatureType) for k in features)
    assert all(isinstance(v, dict) for v in features.values())
    assert all(all(isinstance(nk, str) for nk in v) for v in features.values())
    assert all(all(isinstance(nv, PolicyFeature) for nv in v.values()) for v in features.values())
