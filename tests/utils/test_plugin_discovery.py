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

"""Third-party plugin discovery, against real ``.dist-info`` metadata in a temporary site directory."""

import importlib.metadata
import logging
import sys
from pathlib import Path

import pytest

from lerobot.scripts import lerobot_info
from lerobot.utils import import_utils
from lerobot.utils.import_utils import find_third_party_plugins, register_third_party_plugins

ALL_DISTRIBUTIONS = importlib.metadata.distributions


class SitePackages:
    """A temporary site directory that is the only place plugin discovery looks."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def install(
        self,
        dist_name: str,
        *,
        packages: tuple[str, ...] = (),
        top_level: tuple[str, ...] | None = None,
        source: str = "",
        version: str = "0.1.0",
    ) -> None:
        """Write a distribution's metadata, as an installer would, and the packages it ships.

        Args:
            dist_name: The ``Name`` written in ``METADATA``.
            packages: Top-level packages to create, each with ``source`` as its ``__init__.py``.
            top_level: Content of ``top_level.txt`` (setuptools writes one, hatchling and uv_build don't).
            source: Body of every package's ``__init__.py``.
            version: The ``Version`` written in ``METADATA``.
        """
        dist_info = self.root / f"{dist_name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {dist_name}\nVersion: {version}\n")
        if top_level is not None:
            (dist_info / "top_level.txt").write_text("".join(f"{name}\n" for name in top_level))
        for package in packages:
            (self.root / package).mkdir()
            (self.root / package / "__init__.py").write_text(source)


@pytest.fixture
def site_dir(tmp_path, monkeypatch):
    """Make discovery see only the distributions installed in a temporary directory, and import from it."""
    monkeypatch.setattr(
        import_utils.importlib.metadata, "distributions", lambda: ALL_DISTRIBUTIONS(path=[str(tmp_path)])
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    before = set(sys.modules)
    yield SitePackages(tmp_path)
    for name in set(sys.modules) - before:
        if name.startswith(import_utils.PLUGIN_PREFIXES):
            del sys.modules[name]


@pytest.mark.parametrize(
    "dist_name",
    [
        "lerobot_robot_demo",  # the documented spelling, written as is by setuptools and hatchling
        "lerobot-robot-demo",  # hyphens, the usual PyPI spelling
        "LeRobot.Robot.Demo",  # any spelling PEP 503 normalizes to the same name
    ],
)
def test_finds_plugin_whatever_the_distribution_name_spelling(site_dir, dist_name):
    site_dir.install(dist_name, packages=("lerobot_robot_demo",))

    assert find_third_party_plugins() == {"lerobot_robot_demo": dist_name}


def test_finds_a_mixed_case_package_named_like_its_distribution(site_dir):
    site_dir.install("lerobot-robot-SO101Pro", packages=("lerobot_robot_SO101Pro",))

    assert find_third_party_plugins() == {"lerobot_robot_SO101Pro": "lerobot-robot-SO101Pro"}


def test_finds_every_plugin_package_a_distribution_declares(site_dir):
    # A distribution not named like a plugin, shipping two (setuptools writes top_level.txt).
    site_dir.install(
        "acme-lerobot-arm",
        packages=("lerobot_robot_acme", "lerobot_teleoperator_acme", "acme_common"),
        top_level=("acme_common", "lerobot_robot_acme", "lerobot_teleoperator_acme"),
    )

    assert find_third_party_plugins() == {
        "lerobot_robot_acme": "acme-lerobot-arm",
        "lerobot_teleoperator_acme": "acme-lerobot-arm",
    }


def test_every_plugin_kind_is_found(site_dir):
    for prefix in import_utils.PLUGIN_PREFIXES:
        site_dir.install(f"{prefix}demo".replace("_", "-"), packages=(f"{prefix}demo",))

    assert sorted(find_third_party_plugins()) == sorted(
        f"{prefix}demo" for prefix in import_utils.PLUGIN_PREFIXES
    )


def test_ignores_distributions_that_are_not_plugins(site_dir):
    site_dir.install("numpy-addon", packages=("numpy_addon",))
    site_dir.install("lerobot", packages=())
    site_dir.install("test_lerobot_policy_demo", packages=("test_lerobot_policy_demo",))

    assert find_third_party_plugins() == {}


def test_warns_about_a_plugin_named_distribution_without_its_package(site_dir, caplog):
    site_dir.install("lerobot-camera-ghost", packages=("ghost_camera",))

    with caplog.at_level(logging.WARNING):
        assert find_third_party_plugins() == {}

    assert "installs no package named 'lerobot_camera_ghost'" in caplog.text


def test_lists_a_package_once_when_its_distribution_is_visible_twice(site_dir, tmp_path, monkeypatch):
    site_dir.install("lerobot-robot-demo", packages=("lerobot_robot_demo",))
    monkeypatch.setattr(
        import_utils.importlib.metadata,
        "distributions",
        lambda: ALL_DISTRIBUTIONS(path=[str(tmp_path), str(tmp_path)]),
    )

    assert find_third_party_plugins() == {"lerobot_robot_demo": "lerobot-robot-demo"}


def test_register_imports_hyphenated_plugins(site_dir):
    # uv_build writes `lerobot-robot-demo` in METADATA even when pyproject.toml says `lerobot_robot_demo`.
    site_dir.install("lerobot-robot-demo", packages=("lerobot_robot_demo",), source="REGISTERED = True\n")

    register_third_party_plugins()

    assert sys.modules["lerobot_robot_demo"].REGISTERED


def test_register_skips_a_broken_plugin_and_imports_the_others(site_dir, caplog):
    site_dir.install(
        "lerobot-policy-broken", packages=("lerobot_policy_broken",), source="raise RuntimeError('boom')\n"
    )
    site_dir.install("lerobot-policy-fine", packages=("lerobot_policy_fine",), source="REGISTERED = True\n")

    with caplog.at_level(logging.ERROR):
        register_third_party_plugins()

    assert "Could not import third-party plugin 'lerobot_policy_broken' (from 'lerobot-policy-broken')" in (
        caplog.text
    )
    assert "lerobot_policy_broken" not in sys.modules
    assert sys.modules["lerobot_policy_fine"].REGISTERED


def test_lerobot_info_lists_plugins_with_their_distribution_and_version(site_dir):
    site_dir.install("lerobot-robot-demo", packages=("lerobot_robot_demo",), version="1.2.3")
    site_dir.install("lerobot_camera_demo", packages=("lerobot_camera_demo",), version="0.4.0")

    assert lerobot_info.get_third_party_plugins() == (
        "lerobot_camera_demo (lerobot_camera_demo 0.4.0), lerobot_robot_demo (lerobot-robot-demo 1.2.3)"
    )


def test_lerobot_info_without_plugins(site_dir):
    assert lerobot_info.get_third_party_plugins() == "None"
