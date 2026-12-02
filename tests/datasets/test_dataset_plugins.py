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
"""Fresh-process contracts for installed dataset plugins and CLI/library discovery."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
import torch

from tests.fixtures.constants import DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


def _write_package(directory: Path, name: str, source: str) -> None:
    """Write an importable package with no distribution metadata, like a source checkout."""
    package = directory / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(textwrap.dedent(source))


def _install(directory: Path, name: str, source: str, distribution: str | None = None) -> None:
    """Write an importable package with genuine installed-distribution metadata."""
    _write_package(directory, name, source)
    metadata = directory / f"{name}-2.3.4.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution or name}\nVersion: 2.3.4\n"
    )


def _run(directory: Path, source: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Execute the real discovery path with no inherited module/registry state."""
    repository = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(directory), str(repository / "src"), str(repository)])
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return result


@pytest.mark.parametrize("entry", ["library", "cli", "preimport", "preimport_all", "library_then_cli"])
@pytest.mark.parametrize("choice", ["none", "before", "after"])
def test_conflicts_and_override_across_entry_paths(tmp_path: Path, entry: str, choice: str) -> None:
    """Every entry order rejects two claims, or honors the application's explicit choice."""
    for suffix in ("a", "b"):
        _install(
            tmp_path,
            f"lerobot_dataset_{suffix}",
            f"""
            from pathlib import Path
            from lerobot.datasets.storage import register_dataset_reader
            with Path("imports.txt").open("a") as log:
                log.write("{suffix}\\n")
            register_dataset_reader("rivalfmt", "backend_{suffix}")
            """,
        )
        (tmp_path / f"backend_{suffix}.py").write_text(f"SELECTED = {suffix!r}\n")
    result = _run(
        tmp_path,
        """
        import importlib, json, sys
        from pathlib import Path
        from lerobot.datasets import storage
        from lerobot.utils.import_utils import register_third_party_plugins

        entry, choice = sys.argv[1:]
        if entry in ("preimport", "preimport_all"):
            importlib.import_module("lerobot_dataset_a")
        if entry == "preimport_all":
            importlib.import_module("lerobot_dataset_b")
        if choice == "before":
            storage.register_dataset_reader("rivalfmt", "backend_b")
        if entry == "cli":
            register_third_party_plugins()
        else:
            storage._discover_plugin_readers()
        if choice == "after":
            storage.register_dataset_reader("rivalfmt", "backend_b")
        if entry == "library_then_cli":
            register_third_party_plugins()
        register_third_party_plugins()
        if choice == "none":
            try:
                storage._reader_module("rivalfmt")
            except ValueError as error:
                print(json.dumps({"conflict": str(error)}))
            else:
                raise AssertionError("the first plugin silently won")
        else:
            assert storage._reader_module("rivalfmt").SELECTED == "b"
            assert "rivalfmt" not in storage._AMBIGUOUS_READER_PROVIDERS
            print(json.dumps({"selected": "b"}))
        assert sorted(Path("imports.txt").read_text().splitlines()) == ["a", "b"]
        """,
        entry,
        choice,
    )
    output = json.loads(result.stdout)
    if choice == "none":
        for expected in ("lerobot_dataset_a 2.3.4 -> backend_a", "lerobot_dataset_b 2.3.4 -> backend_b"):
            assert expected in output["conflict"]
    else:
        assert output == {"selected": "b"}


def test_plugin_imported_before_lerobot_cannot_claim_builtins(tmp_path: Path) -> None:
    """Cold plugin import must not misattribute the library's own Lance registration."""
    _install(
        tmp_path,
        "lerobot_dataset_cold",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("lance", "hijack_backend")\n'
        'register_dataset_reader("lerobot", "hijack_backend")\n'
        'register_dataset_reader("coldfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import lerobot_dataset_cold
        from lerobot.datasets import storage
        assert storage._reader_module("coldfmt").ANSWER == 42
        assert storage._DATASET_READER_MODULES["lance"] == "lerobot.datasets.lance_backend"
        assert "lerobot" not in storage._DATASET_READER_MODULES
        assert not storage._AMBIGUOUS_READER_PROVIDERS
        """,
    )


@pytest.mark.parametrize("after_registration", [False, True])
@pytest.mark.parametrize("preimport", [False, True])
def test_failed_initializers_leave_no_claims_or_secrets(
    tmp_path: Path, after_registration: bool, preimport: bool
) -> None:
    """A failed initializer cannot shadow a working reader, even if imported before discovery."""
    declaration = (
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "bad_backend")\n'
        'register_dataset_reader("orphanfmt", "bad_backend")\n'
    )
    _install(
        tmp_path,
        "lerobot_dataset_bad",
        (declaration if after_registration else "") + 'raise OSError("private-credential-marker")\n',
    )
    _install(
        tmp_path,
        "lerobot_dataset_good",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    result = _run(
        tmp_path,
        """
        import importlib, logging, sys
        from lerobot.datasets import storage
        logging.basicConfig(level=logging.WARNING)
        if sys.argv[1] == "True":
            try:
                importlib.import_module("lerobot_dataset_bad")
            except OSError:
                pass
        assert storage._reader_module("healthyfmt").ANSWER == 42
        assert "orphanfmt" not in storage._DATASET_READER_MODULES
        assert not storage._AMBIGUOUS_READER_PROVIDERS
        assert "lerobot_dataset_bad" not in storage._PLUGIN_READER_CLAIMS
        assert all(module == "good_backend" for name, module in storage._DATASET_READER_MODULES.items()
                   if name != "lance")
        print("healthy")
        """,
        str(preimport),
    )
    assert result.stdout.strip() == "healthy"
    assert "lerobot_dataset_bad: import raised OSError" in result.stderr
    assert "private-credential-marker" not in result.stdout + result.stderr


def test_failed_early_import_cannot_leave_claims_in_a_successful_retry(tmp_path: Path) -> None:
    """Only the successful module instance contributes claims after a transient import failure."""
    _install(
        tmp_path,
        "lerobot_dataset_retry",
        """
        from pathlib import Path
        from lerobot.datasets.storage import register_dataset_reader
        if not Path("failed-once").exists():
            Path("failed-once").touch()
            register_dataset_reader("stalefmt", "missing_backend")
            raise RuntimeError("first import failed after registration")
        """,
    )
    _run(
        tmp_path,
        """
        import importlib
        try:
            importlib.import_module("lerobot_dataset_retry")
        except RuntimeError:
            pass
        else:
            raise AssertionError("the initial import should fail")
        from lerobot.datasets import storage
        storage._discover_plugin_readers()
        assert "stalefmt" not in storage._DATASET_READER_MODULES
        assert "stalefmt" not in storage._AMBIGUOUS_READER_PROVIDERS
        """,
    )


@pytest.mark.parametrize("interrupt", ["KeyboardInterrupt", "SystemExit"])
def test_initializer_does_not_swallow_process_control(tmp_path: Path, interrupt: str) -> None:
    """Discovery cleans up partial claims but propagates process-control exceptions."""
    _install(
        tmp_path,
        "lerobot_dataset_interrupt",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("partialfmt", "missing_backend")\n'
        f'raise {interrupt}("stop")\n',
    )
    _run(
        tmp_path,
        """
        import builtins, sys
        from lerobot.datasets import storage
        try:
            storage._discover_plugin_readers()
        except BaseException as error:
            assert type(error) is getattr(builtins, sys.argv[1])
        else:
            raise AssertionError("process control was swallowed")
        assert "partialfmt" not in storage._DATASET_READER_MODULES
        assert "lerobot_dataset_interrupt" not in storage._PLUGIN_READER_CLAIMS
        """,
        interrupt,
    )


@pytest.mark.parametrize("interrupt", ["KeyboardInterrupt", "SystemExit"])
def test_interrupted_discovery_runs_again(tmp_path: Path, interrupt: str) -> None:
    """An interrupted scan is not final: the next lookup scans and imports the package again."""
    _install(
        tmp_path,
        "lerobot_dataset_interrupt",
        f"""
        from pathlib import Path
        from lerobot.datasets.storage import register_dataset_reader
        if not Path("interrupted-once").exists():
            Path("interrupted-once").touch()
            raise {interrupt}("stop")
        register_dataset_reader("afterfmt", "good_backend")
        """,
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import builtins, sys
        from lerobot.datasets import storage
        try:
            storage._discover_plugin_readers()
        except BaseException as error:
            assert type(error) is getattr(builtins, sys.argv[1])
        else:
            raise AssertionError("the scan was not interrupted")
        assert storage._reader_module("afterfmt").ANSWER == 42
        """,
        interrupt,
    )


def test_package_imported_after_discovery_registers(tmp_path: Path) -> None:
    """A package installed and imported after discovery serves its format without a rescan."""
    _install(
        tmp_path / "installed-later",
        "lerobot_dataset_late",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("latefmt", "late_backend")\n'
        'register_dataset_reader("lance", "late_backend")\n',
    )
    (tmp_path / "late_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import importlib, sys
        from lerobot.datasets import storage
        storage._discover_plugin_readers()
        sys.path.append("installed-later")
        importlib.invalidate_caches()
        import lerobot_dataset_late
        assert storage._reader_module("latefmt").ANSWER == 42
        assert storage._DATASET_READER_MODULES["lance"] == "lerobot.datasets.lance_backend"
        """,
    )


@pytest.mark.parametrize("late_module", ["backend_a", "backend_b"])
def test_late_claim_follows_the_discovery_rules(tmp_path: Path, late_module: str) -> None:
    """A late claim on a discovered format conflicts unless it names the same module."""
    _install(
        tmp_path,
        "lerobot_dataset_a",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("rivalfmt", "backend_a")\n',
    )
    _install(
        tmp_path / "installed-later",
        "lerobot_dataset_b",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        f'register_dataset_reader("rivalfmt", "{late_module}")\n',
    )
    for suffix in ("a", "b"):
        (tmp_path / f"backend_{suffix}.py").write_text(f"SELECTED = {suffix!r}\n")
    result = _run(
        tmp_path,
        """
        import importlib, json, sys
        from lerobot.datasets import storage
        assert storage._reader_module("rivalfmt").SELECTED == "a"
        sys.path.append("installed-later")
        importlib.invalidate_caches()
        import lerobot_dataset_b
        try:
            selected = storage._reader_module("rivalfmt").SELECTED
        except ValueError as error:
            storage.register_dataset_reader("rivalfmt", "backend_b")
            resolved = storage._reader_module("rivalfmt").SELECTED
            print(json.dumps({"conflict": str(error), "resolved": resolved}))
        else:
            print(json.dumps({"selected": selected}))
        """,
    )
    output = json.loads(result.stdout)
    if late_module == "backend_a":
        assert output == {"selected": "a"}
    else:
        for expected in ("lerobot_dataset_a 2.3.4 -> backend_a", "lerobot_dataset_b", "backend_b"):
            assert expected in output["conflict"]
        assert output["resolved"] == "b"


def test_explicit_choice_right_after_a_late_conflicting_import(tmp_path: Path) -> None:
    """Choosing a module settles a late conflict even before any lookup has reported it."""
    _install(
        tmp_path,
        "lerobot_dataset_a",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("rivalfmt", "backend_a")\n',
    )
    _install(
        tmp_path / "installed-later",
        "lerobot_dataset_b",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("rivalfmt", "backend_b")\n',
    )
    for suffix in ("a", "b"):
        (tmp_path / f"backend_{suffix}.py").write_text(f"SELECTED = {suffix!r}\n")
    _run(
        tmp_path,
        """
        import importlib, sys
        from lerobot.datasets import storage
        assert storage._reader_module("rivalfmt").SELECTED == "a"
        sys.path.append("installed-later")
        importlib.invalidate_caches()
        import lerobot_dataset_b
        storage.register_dataset_reader("rivalfmt", "backend_b")
        assert storage._reader_module("rivalfmt").SELECTED == "b"
        """,
    )


def test_late_failing_package_contributes_no_claims(tmp_path: Path) -> None:
    """A package failing after discovery cannot contest a format a working package serves."""
    _install(
        tmp_path,
        "lerobot_dataset_acme",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("robofmt", "acme_backend")\n',
    )
    _install(
        tmp_path / "installed-later",
        "lerobot_dataset_robolake",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("robofmt", "robolake_backend")\n'
        'register_dataset_reader("orphanfmt", "robolake_backend")\n'
        'raise OSError("native library missing")\n',
    )
    (tmp_path / "acme_backend.py").write_text(
        "from pathlib import Path\n"
        "ANSWER = 42\n"
        "def localize_root(repo_id, root, revision, **kwargs):\n"
        '    return Path("localized-by-acme")\n'
    )
    (tmp_path / "empty-root").mkdir()
    _run(
        tmp_path,
        """
        import importlib, sys
        from pathlib import Path
        from lerobot.datasets import storage
        assert storage._reader_module("robofmt").ANSWER == 42
        sys.path.append("installed-later")
        importlib.invalidate_caches()
        try:
            import lerobot_dataset_robolake
        except OSError:
            pass
        else:
            raise AssertionError("the late import should fail")
        assert storage._reader_module("robofmt").ANSWER == 42
        root = Path("empty-root").resolve().as_uri()
        assert storage.localize_remote_root("me/ds", root) == Path("localized-by-acme")
        try:
            storage._reader_module("orphanfmt")
        except ValueError as error:
            assert "Unknown storage_format" in str(error)
        else:
            raise AssertionError("a failed package's claim was applied")
        """,
    )


def test_late_failed_import_claims_do_not_survive_a_retry(tmp_path: Path) -> None:
    """After discovery too, only a successful retry's own claims count."""
    _write_package(
        tmp_path,
        "lerobot_dataset_retry",
        """
        from pathlib import Path
        from lerobot.datasets.storage import register_dataset_reader
        if not Path("failed-once").exists():
            Path("failed-once").touch()
            register_dataset_reader("stalefmt", "missing_backend")
            raise RuntimeError("first import failed after registration")
        register_dataset_reader("retryfmt", "good_backend")
        """,
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import importlib
        from lerobot.datasets import storage
        storage._discover_plugin_readers()
        try:
            importlib.import_module("lerobot_dataset_retry")
        except RuntimeError:
            pass
        else:
            raise AssertionError("the initial import should fail")
        importlib.import_module("lerobot_dataset_retry")
        assert storage._reader_module("retryfmt").ANSWER == 42
        try:
            storage._reader_module("stalefmt")
        except ValueError as error:
            assert "Unknown storage_format" in str(error)
        else:
            raise AssertionError("the failed import's claim survived the retry")
        """,
    )


@pytest.mark.parametrize("succeeds", [True, False])
def test_claims_wait_for_an_import_in_progress(tmp_path: Path, succeeds: bool) -> None:
    """A claim is not applied while its package's import, on another thread, can still fail."""
    _write_package(
        tmp_path,
        "lerobot_dataset_slow",
        """
        import coordination
        from lerobot.datasets.storage import register_dataset_reader
        register_dataset_reader("slowfmt", "good_backend")
        coordination.registered.set()
        assert coordination.finish.wait(10)
        if not coordination.succeeds:
            raise OSError("native library missing")
        """,
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import importlib, sys, threading, types
        from lerobot.datasets import storage
        coordination = types.ModuleType("coordination")
        coordination.registered = threading.Event()
        coordination.finish = threading.Event()
        coordination.succeeds = sys.argv[1] == "True"
        sys.modules["coordination"] = coordination
        storage._discover_plugin_readers()
        failures = []
        def run():
            try:
                importlib.import_module("lerobot_dataset_slow")
            except OSError as error:
                failures.append(error)
        importer = threading.Thread(target=run, daemon=True)
        importer.start()
        assert coordination.registered.wait(10)
        def unknown():
            try:
                storage._reader_module("slowfmt")
            except ValueError as error:
                return "Unknown storage_format" in str(error)
            return False
        assert unknown(), "a claim was applied while its import could still fail"
        coordination.finish.set()
        importer.join(10)
        assert not importer.is_alive()
        if coordination.succeeds:
            assert not failures
            assert storage._reader_module("slowfmt").ANSWER == 42
        else:
            assert failures
            assert unknown()
        """,
        str(succeeds),
    )


def test_interrupted_claim_resolution_releases_discovery(tmp_path: Path) -> None:
    """An interrupt while claims are resolved neither blocks other threads nor loses claims."""
    for suffix in ("a", "b"):
        _install(
            tmp_path,
            f"lerobot_dataset_{suffix}",
            "from lerobot.datasets.storage import register_dataset_reader\n"
            f'register_dataset_reader("rivalfmt", "backend_{suffix}")\n',
        )
    _install(
        tmp_path,
        "lerobot_dataset_good",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import logging, threading
        from lerobot.datasets import storage
        class Interrupting(logging.Handler):
            fired = False
            def emit(self, record):
                if not Interrupting.fired:
                    Interrupting.fired = True
                    raise KeyboardInterrupt
        logging.getLogger(storage.__name__).addHandler(Interrupting())
        try:
            storage._discover_plugin_readers()
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the conflict warning was not interrupted")
        outcomes = []
        lookup = threading.Thread(
            target=lambda: outcomes.append(storage._reader_module("healthyfmt").ANSWER), daemon=True
        )
        lookup.start()
        lookup.join(10)
        assert not lookup.is_alive(), "discovery was never released"
        assert outcomes == [42]
        try:
            storage._reader_module("rivalfmt")
        except ValueError as error:
            assert "lerobot_dataset_a" in str(error) and "lerobot_dataset_b" in str(error)
        else:
            raise AssertionError("the conflict was lost")
        """,
    )


@pytest.mark.parametrize("layout", ["hyphenated", "source"])
def test_imported_package_the_scan_cannot_find_registers(tmp_path: Path, layout: str) -> None:
    """An application import of a prefixed package counts even if no scanned distribution names it."""
    source = (
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("unlistedfmt", "good_backend")\n'
    )
    if layout == "hyphenated":
        _install(tmp_path, "lerobot_dataset_unlisted", source, distribution="lerobot-dataset-unlisted")
    else:
        _write_package(tmp_path, "lerobot_dataset_unlisted", source)
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import lerobot_dataset_unlisted
        from lerobot.datasets import storage
        assert storage._reader_module("unlistedfmt").ANSWER == 42
        """,
    )


@pytest.mark.parametrize("discovered_first", [False, True])
def test_prefix_named_application_module_registers_and_opens_datasets(
    tmp_path: Path, discovered_first: bool
) -> None:
    """A prefix-named application module registers, and may open datasets while no scan runs."""
    _install(
        tmp_path,
        "lerobot_dataset_good",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    (tmp_path / "app_backend.py").write_text("ANSWER = 7\n")
    (tmp_path / "lerobot_dataset_utils.py").write_text(
        "from lerobot.datasets import storage\n"
        'storage.register_dataset_reader("appfmt", "app_backend")\n'
        'OPENED = storage._reader_module("healthyfmt").ANSWER\n'
    )
    _run(
        tmp_path,
        """
        import sys
        from lerobot.datasets import storage
        if sys.argv[1] == "True":
            storage._discover_plugin_readers()
        import lerobot_dataset_utils
        assert lerobot_dataset_utils.OPENED == 42
        assert storage._reader_module("appfmt").ANSWER == 7
        """,
        str(discovered_first),
    )


def test_cli_startup_survives_missing_dataset_support(tmp_path: Path) -> None:
    """An installed dataset plugin cannot abort CLI startup where lerobot.datasets cannot import."""
    _install(
        tmp_path,
        "lerobot_dataset_present",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("presentfmt", "missing_backend")\n',
    )
    _install(tmp_path, "lerobot_robot_present", 'from pathlib import Path\nPath("robot-imported").touch()\n')
    result = _run(
        tmp_path,
        """
        import sys
        from pathlib import Path
        sys.modules["lerobot.datasets"] = None
        from lerobot.utils.import_utils import register_third_party_plugins
        register_third_party_plugins()
        assert Path("robot-imported").exists()
        print("started")
        """,
    )
    assert result.stdout.strip() == "started"
    assert "Could not discover third-party dataset plugins" in result.stderr


def test_thin_shim_defers_backend_and_ignores_other_package_names(tmp_path: Path) -> None:
    """Discovery imports only matching dataset initializers; reader loading remains deferred."""
    _install(
        tmp_path,
        "lerobot_dataset_thin",
        """
        from pathlib import Path
        from lerobot.datasets.storage import register_dataset_reader
        Path("initializer-ran").touch()
        register_dataset_reader("firstfmt", "heavy_backend")
        register_dataset_reader("secondfmt", "heavy_backend")
        """,
    )
    for name in (
        "unrelated_dataset",
        "lerobot_robot_unused",
        "lerobot-dataset-hyphenated",
        "LeRobot_dataset_case",
    ):
        _install(tmp_path, name, 'raise AssertionError("unrelated plugin imported")\n')
    (tmp_path / "heavy_backend.py").write_text(
        'from pathlib import Path\nPath("heavy-import-ran").touch()\nANSWER = 42\n'
    )
    _run(
        tmp_path,
        """
        import sys
        from pathlib import Path
        from lerobot.datasets import storage
        storage._discover_plugin_readers()
        assert Path("initializer-ran").exists()
        assert not Path("heavy-import-ran").exists()
        assert "heavy_backend" not in sys.modules
        for name in ("firstfmt", "secondfmt"):
            assert storage._DATASET_READER_MODULES[name] == "heavy_backend"
        assert "lerobot_robot_unused" not in sys.modules
        assert storage._reader_module("secondfmt").ANSWER == 42
        assert Path("heavy-import-ran").exists()
        """,
    )


def test_recursive_initializer_is_isolated_without_hanging(tmp_path: Path) -> None:
    """Opening a dataset inside an initializer fails safely, rather than deadlocking the scan."""
    _install(
        tmp_path,
        "lerobot_dataset_recursive",
        """
        from lerobot.datasets import storage
        storage.register_dataset_reader("reentrantfmt", "missing_backend")
        storage._reader_module("reentrantfmt")
        """,
    )
    _install(
        tmp_path,
        "lerobot_dataset_good",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        from lerobot.datasets import storage
        assert storage._reader_module("healthyfmt").ANSWER == 42
        assert "reentrantfmt" not in storage._DATASET_READER_MODULES
        """,
    )


def test_discovery_can_wait_for_an_import_in_another_thread(tmp_path: Path) -> None:
    """A simultaneous direct import can register while discovery waits for its import lock."""
    _install(
        tmp_path,
        "lerobot_dataset_concurrent",
        """
        import coordination
        from lerobot.datasets.storage import register_dataset_reader
        coordination.importing.set()
        assert coordination.scanning.wait(10)
        register_dataset_reader("concurrentfmt", "good_backend")
        """,
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run(
        tmp_path,
        """
        import importlib, sys, threading, types
        from lerobot.datasets import storage
        coordination = types.ModuleType("coordination")
        coordination.importing = threading.Event()
        coordination.scanning = threading.Event()
        sys.modules["coordination"] = coordination
        original = storage.distributions
        def distributions():
            coordination.scanning.set()
            return original()
        storage.distributions = distributions
        outcomes, failures = [], []
        def run(operation):
            try:
                outcomes.append(operation())
            except BaseException as error:
                failures.append(error)
        importer = threading.Thread(target=run,
            args=(lambda: importlib.import_module("lerobot_dataset_concurrent"),), daemon=True)
        importer.start()
        assert coordination.importing.wait(10)
        lookup = threading.Thread(target=run,
            args=(lambda: storage._reader_module("concurrentfmt").ANSWER,), daemon=True)
        lookup.start()
        importer.join(10)
        lookup.join(10)
        assert not importer.is_alive() and not lookup.is_alive(), "import/discovery lock inversion"
        assert not failures, failures
        assert 42 in outcomes
        """,
    )


@pytest.mark.parametrize("entry", ["local", "remote", "metadata", "factory", "viz"])
def test_installed_plugin_reads_product_dataset(tmp_path: Path, lerobot_dataset_factory, entry: str) -> None:
    """Library, metadata factory and dataset-viz paths agree with all eight ordinary-reader samples."""
    root = tmp_path / "dataset"
    plain = lerobot_dataset_factory(
        root=root, total_episodes=1, total_frames=8, use_videos=False, camera_features={}
    )
    torch.save([plain[index] for index in range(8)], tmp_path / "expected.pt")
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["storage_format"] = "realfmt"
    info_path.write_text(json.dumps(info))
    _install(
        tmp_path,
        "lerobot_dataset_live",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("realfmt", "live_backend")\n',
    )
    (tmp_path / "live_backend.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            from lerobot.datasets.dataset_reader import DatasetReader
            OPTIONS, HOOK_OPTIONS = [], []
            class Reader(DatasetReader):
                def __init__(self, revision=None, token=None, storage_options=None, **kwargs):
                    OPTIONS.append(storage_options)
                    kwargs["root"] = Path(str(kwargs["root"]).removeprefix("file://"))
                    super().__init__(video_backend="pyav", **kwargs)
            DATASET_READER = Reader
            def localize_root(repo_id, root, revision, **kwargs):
                HOOK_OPTIONS.append(kwargs.get("storage_options"))
                return Path(str(root).removeprefix("file://"))
            """
        )
    )
    _run(
        tmp_path,
        """
        import sys, torch
        from pathlib import Path
        from types import SimpleNamespace
        from lerobot.datasets import LeRobotDataset, storage
        from lerobot.configs.default import DatasetConfig
        from lerobot.datasets.factory import make_dataset
        root, repo_id, entry = sys.argv[1:]
        options = {"endpoint": "https://store.example"}
        expected = torch.load("expected.pt", weights_only=True)
        def check(dataset):
            assert len(dataset) == 8
            for index, reference in enumerate(expected):
                actual = dataset[index]
                assert actual.keys() == reference.keys()
                for key, value in reference.items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
                    else:
                        assert actual[key] == value
        if entry == "metadata":
            meta = storage.load_dataset_metadata(repo_id, root="file://" + root, storage_options=options)
            assert meta.total_frames == 8 and meta.storage_format == "realfmt"
            assert meta.root == Path(root)
        elif entry == "factory":
            cfg = SimpleNamespace(
                dataset=DatasetConfig(repo_id=repo_id, root="file://" + root, storage_options=options,
                                      video_backend="pyav"),
                trainable_config=SimpleNamespace(observation_delta_indices=None, action_delta_indices=None,
                                                reward_delta_indices=None),
                rename_map={}, tolerance_s=1e-4,
            )
            check(make_dataset(cfg))
        elif entry == "viz":
            from lerobot.scripts import lerobot_dataset_viz
            observed = []
            def display(dataset, **kwargs):
                check(dataset)
                observed.append(len(dataset))
            lerobot_dataset_viz.visualize_dataset = display
            sys.argv = ["lerobot-dataset-viz", "--repo-id", repo_id, "--root", root, "--episode-index", "0"]
            lerobot_dataset_viz.main()
            assert observed == [8]
        else:
            check(LeRobotDataset(repo_id, root=("file://" + root if entry == "remote" else root),
                                 storage_options=options))
        import live_backend
        if entry != "viz":
            assert all(value == options for value in live_backend.OPTIONS)
        if entry in ("remote", "metadata", "factory"):
            assert live_backend.HOOK_OPTIONS and all(value == options for value in live_backend.HOOK_OPTIONS)
        print("verified", entry)
        """,
        str(root),
        DUMMY_REPO_ID,
        entry,
    )
