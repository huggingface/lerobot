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
import importlib
import importlib.metadata
import importlib.util
import logging
import re
from typing import Any, Literal, overload

from draccus.choice_types import ChoiceRegistry


@overload
def is_package_available(
    pkg_name: str, import_name: str | None = None, return_version: Literal[False] = False
) -> bool: ...


@overload
def is_package_available(
    pkg_name: str, import_name: str | None = None, *, return_version: Literal[True]
) -> tuple[bool, str]: ...


@overload
def is_package_available(
    pkg_name: str, import_name: str | None = None, return_version: bool = False
) -> tuple[bool, str] | bool: ...


def is_package_available(
    pkg_name: str, import_name: str | None = None, return_version: bool = False
) -> tuple[bool, str] | bool:
    """
    Check if the package spec exists and grab its version to avoid importing a local directory.

    Args:
        pkg_name: The name of the package as installed via pip (e.g. "python-can").
        import_name: The actual name used to import the package (e.g. "can").
                     Defaults to pkg_name if not provided.
        return_version: Whether to return the version string.
    """
    if import_name is None:
        import_name = pkg_name

    # Check if the module spec exists using the import name
    package_exists = importlib.util.find_spec(import_name) is not None
    package_version = "N/A"
    if package_exists:
        try:
            # Primary method to get the package version
            package_version = importlib.metadata.version(pkg_name)

        except importlib.metadata.PackageNotFoundError:
            # Fallback method: Only for "torch" and versions containing "dev"
            if pkg_name == "torch":
                try:
                    package = importlib.import_module(import_name)
                    temp_version = getattr(package, "__version__", "N/A")
                    # Check if the version contains "dev"
                    if "dev" in temp_version:
                        package_version = temp_version
                        package_exists = True
                    else:
                        package_exists = False
                except ImportError:
                    # If the package can't be imported, it's not available
                    package_exists = False
            else:
                # For packages other than "torch", don't attempt the fallback and set as not available
                package_exists = False
        logging.debug(f"Detected {pkg_name} version: {package_version}")
    if return_version:
        return package_exists, package_version
    else:
        return package_exists


def get_safe_default_video_backend() -> Literal["torchcodec", "pyav"]:
    logger = logging.getLogger(__name__)
    if importlib.util.find_spec("torchcodec"):
        # Despite being installed, torchcodec may not be loadable at runtime.
        try:
            # Recent releases import even when FFmpeg fails to load; older ones raise here instead.
            core = importlib.import_module("torchcodec._core")
            if getattr(core, "ffmpeg_major_version", True) is None:
                raise RuntimeError("TorchCodec could not load the FFmpeg libraries.")
            return "torchcodec"
        except (ImportError, OSError, RuntimeError) as e:
            logger.warning(
                f"{e}\n'torchcodec' is installed but cannot decode videos (see the error above). "
                "Falling back to 'pyav' as a default decoder."
            )
            return "pyav"
    else:
        logger.warning(
            "'torchcodec' is not available in your platform, falling back to 'pyav' as a default decoder"
        )
        return "pyav"


_require_package_cache: dict[str, bool] = {}


def require_package(pkg_name: str, extra: str, import_name: str | None = None) -> None:
    """Raise an informative ImportError if a package required by an optional feature is missing."""
    cache_key = import_name or pkg_name
    if cache_key not in _require_package_cache:
        _require_package_cache[cache_key] = is_package_available(pkg_name, import_name)
    if not _require_package_cache[cache_key]:
        raise ImportError(
            f"'{pkg_name}' is required but not installed. Install it with: "
            f"pip install 'lerobot[{extra}]' (or uv pip install 'lerobot[{extra}]')"
        )


# ── Centralised availability flags ────────────────────────────────────────
# Every optional-dependency check lives here so that the rest of the codebase
# can simply ``from lerobot.utils.import_utils import _foo_available``.
# Do NOT define ad-hoc ``is_package_available(...)`` calls in other modules.

# ML / training
_lancedb_available = is_package_available("lancedb")
_transformers_available = is_package_available("transformers")
_peft_available = is_package_available("peft")
_accelerate_available = is_package_available("accelerate")
_trackio_available = is_package_available("trackio")
_scipy_available = is_package_available("scipy")
_diffusers_available = is_package_available("diffusers")
_natten_available = is_package_available("natten")
_liger_kernel_available = is_package_available("liger-kernel", import_name="liger_kernel")
_kernels_available = is_package_available("kernels")

# Hardware SDKs
_serial_available = is_package_available("pyserial", import_name="serial")
_deepdiff_available = is_package_available("deepdiff")
_rustypot_available = is_package_available("rustypot")
_can_available = is_package_available("python-can", "can")
_motorbridge_available = is_package_available("motorbridge")
_motorbridge_smart_servo_available = is_package_available(
    "motorbridge-smart-servo", import_name="motorbridge_smart_servo"
)
_unitree_sdk_available = is_package_available("unitree-sdk2py", "unitree_sdk2py")
_menlo_sdk_available = is_package_available("menlo-sdk", import_name="menlo")
_pyrealsense2_available = is_package_available("pyrealsense2") or is_package_available(
    "pyrealsense2-macosx", import_name="pyrealsense2"
)
_zmq_available = is_package_available("pyzmq", import_name="zmq")
_hebi_available = is_package_available("hebi-py", import_name="hebi")
_teleop_available = is_package_available("teleop")
_placo_available = is_package_available("placo")
_hidapi_available = is_package_available("hidapi", import_name="hid")

# Data / serialization
_datasets_available = is_package_available("datasets")
_pandas_available = is_package_available("pandas")
_pyarrow_available = is_package_available("pyarrow")
_faker_available = is_package_available("faker")
_msgpack_available = is_package_available("msgpack")
_zenoh_available = is_package_available("eclipse-zenoh", import_name="zenoh")

# Video encoding / decoding
_av_available = is_package_available("av")

# Misc
_pynput_available = is_package_available("pynput")
_pygame_available = is_package_available("pygame-ce", import_name="pygame")
_matplotlib_available = is_package_available("matplotlib")
_qwen_vl_utils_available = is_package_available("qwen-vl-utils", import_name="qwen_vl_utils")
_grpc_available = is_package_available("grpcio", import_name="grpc")
_wallx_deps_available = _transformers_available and _peft_available and _qwen_vl_utils_available


def make_device_from_device_class(config: ChoiceRegistry) -> Any:
    """
    Dynamically instantiates an object from its `ChoiceRegistry` configuration.

    This factory uses the module path and class name from the `config` object's
    type to locate and instantiate the corresponding device class (not the config).
    It derives the device class name by removing a trailing 'Config' from the config
    class name and tries a few candidate modules where the device implementation is
    commonly located.
    """
    if not isinstance(config, ChoiceRegistry):
        raise ValueError(f"Config should be an instance of `ChoiceRegistry`, got {type(config)}")

    config_cls = config.__class__
    module_path = config_cls.__module__  # typical: lerobot_teleop_mydevice.config_mydevice
    config_name = config_cls.__name__  # typical: MyDeviceConfig

    # Derive device class name (strip "Config")
    if not config_name.endswith("Config"):
        raise ValueError(f"Config class name '{config_name}' does not end with 'Config'")

    device_class_name = config_name[:-6]  # typical: MyDeviceConfig -> MyDevice

    # Build candidate modules to search for the device class
    parts = module_path.split(".")
    parent_module = ".".join(parts[:-1]) if len(parts) > 1 else module_path
    candidates = [
        module_path,  # the config's own module (single-file plugins)
        parent_module,  # typical: lerobot_teleop_mydevice
        parent_module + "." + device_class_name.lower(),  # typical: lerobot_teleop_mydevice.mydevice
    ]

    # handle modules named like "config_xxx" -> try replacing that piece with "xxx"
    last = parts[-1] if parts else ""
    if last.startswith("config_"):
        candidates.append(".".join(parts[:-1] + [last.replace("config_", "")]))

    # de-duplicate while preserving order
    candidates = list(dict.fromkeys(candidates))

    tried: list[str] = []
    for candidate in candidates:
        tried.append(candidate)
        try:
            module = importlib.import_module(candidate)
        except ImportError:
            continue

        if hasattr(module, device_class_name):
            cls = getattr(module, device_class_name)
            if callable(cls):
                try:
                    return cls(config)
                except TypeError as e:
                    raise TypeError(
                        f"Failed to instantiate '{device_class_name}' from module '{candidate}': {e}"
                    ) from e

    raise ImportError(
        f"Could not locate device class '{device_class_name}' for config '{config_name}'. "
        f"Tried modules: {tried}. Ensure your device class name is the config class name without "
        f"'Config' and that it's importable from one of those modules."
    )


PLUGIN_PREFIXES = (
    "lerobot_robot_",
    "lerobot_camera_",
    "lerobot_teleoperator_",
    "lerobot_policy_",
    "lerobot_env_",
    "lerobot_strategy_",
)


# Runs of these separate words in a distribution name (PEP 503); import names use an underscore.
_NAME_SEPARATORS = re.compile(r"[-_.]+")


def _importable_plugin_name(spelled_name: str) -> str | None:
    """Return the plugin package a distribution is named after, tried as written then lowercase, if importable."""
    for name in dict.fromkeys((spelled_name, spelled_name.lower())):
        if name.startswith(PLUGIN_PREFIXES) and importlib.util.find_spec(name) is not None:
            return name
    return None


def find_third_party_plugins() -> dict[str, str]:
    """Find the installed third-party LeRobot plugins, without importing them.

    A plugin is a top-level package whose import name starts with one of `PLUGIN_PREFIXES`. It is
    found through the distribution that installs it, so editable installs (PEP 660) count too:

    - every package the distribution declares in ``top_level.txt`` (written by setuptools) that
      starts with a prefix, whatever the distribution itself is called;
    - otherwise the distribution's own name, normalized to an import name, if it starts with a prefix
      and that package can be imported. ``lerobot-robot-foo``, ``lerobot.robot.foo`` and
      ``lerobot_robot_foo`` all mean the package ``lerobot_robot_foo``.

    A distribution named like a plugin that installs no such package is reported with a warning.

    Returns:
        dict[str, str]: Plugin import names, sorted, each mapped to the name of the distribution that
            installs it.
    """
    plugins: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        dist_name = dist.metadata.get("Name")
        if not dist_name:
            continue
        declared = (dist.read_text("top_level.txt") or "").split()
        module_names = [name for name in declared if name.startswith(PLUGIN_PREFIXES)]
        # Build backends may write the name normalized: uv_build turns `lerobot_robot_foo` into `lerobot-robot-foo`.
        spelled_name = _NAME_SEPARATORS.sub("_", dist_name)
        expected = spelled_name.lower()
        if not module_names and expected.startswith(PLUGIN_PREFIXES):
            import_name = _importable_plugin_name(spelled_name)
            if import_name is None:
                logging.warning(
                    "Distribution '%s' is named like a LeRobot plugin, but installs no package named '%s'. "
                    "LeRobot imports plugins by package name: name the package '%s'.",
                    dist_name,
                    expected,
                    expected,
                )
                continue
            module_names = [import_name]
        for module_name in module_names:
            # The same distribution can be visible twice, e.g. from two sys.path entries.
            plugins.setdefault(module_name, dist_name)
    return dict(sorted(plugins.items()))


def register_third_party_plugins() -> None:
    """Import every installed third-party LeRobot plugin so it can register itself.

    Plugins are found by `find_third_party_plugins`. A plugin that fails to import is logged and
    skipped, so one broken plugin does not stop the others or the command.
    """
    imported: list[str] = []
    failed: list[str] = []
    for module_name, dist_name in find_third_party_plugins().items():
        try:
            importlib.import_module(module_name)
        except Exception:
            logging.exception("Could not import third-party plugin '%s' (from '%s')", module_name, dist_name)
            failed.append(module_name)
            continue
        imported.append(module_name)
        logging.info("Imported third-party plugin: %s", module_name)

    logging.debug("Third-party plugin import summary: imported=%s failed=%s", imported, failed)
