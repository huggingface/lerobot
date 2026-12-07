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

from importlib.metadata import PackageNotFoundError

import pytest

from lerobot.utils import import_utils


@pytest.mark.parametrize("distribution", ["pygame", "pygame-ce", None])
def test_pygame_distribution_availability(monkeypatch: pytest.MonkeyPatch, distribution: str | None) -> None:
    monkeypatch.setattr(import_utils.importlib.util, "find_spec", lambda name: object())

    def version(name: str) -> str:
        if name == distribution:
            return "2.5.8"
        raise PackageNotFoundError(name)

    monkeypatch.setattr(import_utils.importlib.metadata, "version", version)
    monkeypatch.setattr(import_utils, "_require_package_cache", {})
    assert import_utils.is_package_available("pygame") is (distribution is not None)
    if distribution:
        assert import_utils.is_package_available("pygame", return_version=True) == (True, "2.5.8")
        import_utils.require_package("pygame", extra="gamepad")
    else:
        with pytest.raises(ImportError, match="lerobot\\[gamepad\\]"):
            import_utils.require_package("pygame", extra="gamepad")
