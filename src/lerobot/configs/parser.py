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
import inspect
import json
import pkgutil
import sys
import tempfile
from argparse import ArgumentError
from collections.abc import Callable, Iterable, Sequence
from dataclasses import is_dataclass
from functools import wraps
from itertools import pairwise
from pathlib import Path
from pkgutil import ModuleInfo
from types import ModuleType
from typing import Any, Literal, TypeVar, cast, get_args, get_origin, get_type_hints

import draccus
import torch
import yaml
from draccus.help_formatter import SimpleHelpFormatter
from draccus.utils import DecodingError, ParsingError
from draccus.wrappers import DataclassWrapper
from draccus.wrappers.choice_wrapper import ChoiceWrapper, UnionWrapper
from draccus.wrappers.field_wrapper import FieldWrapper
from draccus.wrappers.suppressing_argparse import SuppressingArgumentParser
from draccus.wrappers.wrapper import AggregateWrapper, Wrapper

from lerobot.utils.constants import TRAIN_CONFIG_NAME
from lerobot.utils.hub import sanitize_checkpoint_consent
from lerobot.utils.utils import has_method

F = TypeVar("F", bound=Callable[..., object])

PATH_KEY = "path"
PLUGIN_DISCOVERY_SUFFIX = "discover_packages_path"

# Storage for path args extracted from YAML/JSON config files, so that
# get_path_arg() can find them even when they weren't passed via CLI.
_config_path_args: dict[str, str] = {}

# Storage for non-path YAML overrides so validate() can pass them to from_pretrained.
_config_yaml_overrides: dict[str, list[str]] = {}


# Register draccus encode/decode functions for the torch.dtype values held by dtype fields.
@draccus.decode.register(torch.dtype)
def _decode_dtype(value: Any, path: Sequence[str] = ()) -> torch.dtype:
    """Resolve a dtype name coming from config.json or the command line.

    Args:
        value: The raw serialized value, e.g. "bfloat16".
        path: The field breadcrumb draccus prefixes onto error messages, e.g. ("policy", "dtype").
    """
    dtype = getattr(torch, str(value).removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Invalid dtype {value!r}: expected a torch dtype name.")
    return dtype


@draccus.encode.register(torch.dtype)
def _encode_dtype(value: torch.dtype, declared_type: type | None = None) -> str:
    """Serialize a dtype to its bare name, e.g. torch.bfloat16 -> "bfloat16"."""
    return str(value).removeprefix("torch.")


def _flatten_to_cli_args(d: dict, prefix: str = "") -> list[str]:
    """Recursively flatten a nested dict to CLI-style args (e.g. {"lr": 1e-4} -> ["--lr=0.0001"]).

    Explicit None values become JSON null so nullable checkpoint settings can be cleared.
    """
    args = []
    for key, value in d.items():
        if key in (PATH_KEY, draccus.CHOICE_TYPE_KEY):
            continue
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, bool) or value is None:
            value = json.dumps(value)
        if isinstance(value, dict):
            args.extend(_flatten_to_cli_args(value, full_key))
        elif isinstance(value, list):
            args.append(f"--{full_key}={json.dumps(value)}")
        else:
            args.append(f"--{full_key}={value}")
    return args


def parse_pretrained_config[T](config_cls: type[T], config_file: str, overrides: list[str]) -> T:
    """Apply checkpoint overrides and reject null values on non-nullable dataclass fields."""
    with draccus.config_type("json"):
        config = draccus.parse(config_cls, config_file, args=overrides)

    # draccus 0.11.6 passes null through scalar decoders even for required fields.
    # Check the resolved value so a CLI override can still replace a null from YAML.
    for arg, following in pairwise([*overrides, ""]):
        key, separator, value = arg.partition("=")
        if not key.startswith("--") or (value if separator else following) != "null":
            continue
        *parents, name = key[2:].split(".")
        owner: Any = config
        for parent in parents:
            owner = getattr(owner, parent, None)
        if is_dataclass(owner) and getattr(owner, name, ...) is None:
            hint = get_type_hints(type(owner))[name]
            choices = get_args(hint) if draccus.utils.is_union(hint) else (hint,)
            if not any(
                choice in (Any, object, type(None))
                or (get_origin(choice) is Literal and None in get_args(choice))
                for choice in choices
            ):
                raise ValueError(f"{key[2:]} cannot be null in {config_cls.__name__}")
    return config


def get_cli_overrides(field_name: str, args: Sequence[str] | None = None) -> list[str] | None:
    """Parses arguments from cli at a given nested attribute level.

    For example, supposing the main script was called with:
    python myscript.py --arg1=1 --arg2.subarg1=abc --arg2.subarg2=some/path

    If called during execution of myscript.py, get_cli_overrides("arg2") will return:
    ["--subarg1=abc" "--subarg2=some/path"]
    """
    if args is None:
        args = sys.argv[1:]
    attr_level_args = []
    detect_string = f"--{field_name}."
    excluded_names = (draccus.CHOICE_TYPE_KEY, PATH_KEY)
    for index, arg in enumerate(args):
        if not arg.startswith(detect_string):
            continue

        denested_arg = arg.removeprefix(detect_string)
        if denested_arg.split("=", maxsplit=1)[0] in excluded_names:
            continue

        attr_level_args.append(f"--{denested_arg}")
        if "=" not in arg and index + 1 < len(args) and not args[index + 1].startswith("--"):
            attr_level_args.append(args[index + 1])

    return attr_level_args


def parse_arg(arg_name: str, args: Sequence[str] | None = None) -> str | None:
    if args is None:
        args = sys.argv[1:]
    option = f"--{arg_name}"
    for index, arg in enumerate(args):
        if arg.startswith(f"{option}="):
            return arg.removeprefix(f"{option}=")
        if arg == option and index + 1 < len(args) and not args[index + 1].startswith("--"):
            return args[index + 1]
    return None


def parse_plugin_args(plugin_arg_suffix: str, args: Sequence[str]) -> dict[str, str]:
    """Parse plugin-related arguments from command-line arguments.

    This function extracts arguments from command-line arguments that match a specified suffix pattern.
    It accepts arguments in the formats '--key=value' and '--key value' and returns them as a dictionary.

    Args:
        plugin_arg_suffix (str): The suffix to identify plugin-related arguments.
        cli_args (Sequence[str]): A sequence of command-line arguments to parse.

    Returns:
        dict: A dictionary containing the parsed plugin arguments where:
            - Keys are the argument names (with '--' prefix removed if present)
            - Values are the corresponding argument values

    Example:
        >>> args = ["--env.discover_packages_path=my_package", "--other_arg=value"]
        >>> parse_plugin_args("discover_packages_path", args)
        {'env.discover_packages_path': 'my_package'}
    """
    plugin_args = {}
    for index, arg in enumerate(args):
        if not arg.startswith("--"):
            continue

        key, separator, value = arg[2:].partition("=")
        if plugin_arg_suffix not in key:
            continue
        if not separator:
            if index + 1 >= len(args) or args[index + 1].startswith("--"):
                continue
            value = args[index + 1]
        plugin_args[key] = value
    return plugin_args


class PluginLoadError(Exception):
    """Raised when a plugin fails to load."""


def load_plugin(plugin_path: str) -> None:
    """Load and initialize a plugin from a given Python package path.

    This function attempts to load a plugin by importing its package and any submodules.
    Plugin registration is expected to happen during package initialization, i.e. when
    the package is imported the gym environment should be registered and the config classes
    registered with their parents using the `register_subclass` decorator.

    Args:
        plugin_path (str): The Python package path to the plugin (e.g. "mypackage.plugins.myplugin")

    Raises:
        PluginLoadError: If the plugin cannot be loaded due to import errors or if the package path is invalid.

    Examples:
        >>> load_plugin("external_plugin.core")  # Loads plugin from external package

    Notes:
        - The plugin package should handle its own registration during import
        - All submodules in the plugin package will be imported
        - Implementation follows the plugin discovery pattern from Python packaging guidelines

    See Also:
        https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/
    """
    try:
        package_module = importlib.import_module(plugin_path, __package__)
    except (ImportError, ModuleNotFoundError) as e:
        raise PluginLoadError(
            f"Failed to load plugin '{plugin_path}'. Verify the path and installation: {str(e)}"
        ) from e

    def iter_namespace(ns_pkg: ModuleType) -> Iterable[ModuleInfo]:
        return pkgutil.iter_modules(ns_pkg.__path__, ns_pkg.__name__ + ".")

    try:
        for _finder, pkg_name, _ispkg in iter_namespace(package_module):
            importlib.import_module(pkg_name)
    except ImportError as e:
        raise PluginLoadError(
            f"Failed to load plugin '{plugin_path}'. Verify the path and installation: {str(e)}"
        ) from e


def get_path_arg(field_name: str, args: Sequence[str] | None = None) -> str | None:
    result = parse_arg(f"{field_name}.{PATH_KEY}", args)
    if result is None:
        result = _config_path_args.get(field_name)
    return result


def get_yaml_overrides(field_name: str) -> list[str]:
    return _config_yaml_overrides.get(field_name, [])


def get_pretrained_revision(field_name: str) -> str | None:
    """Return `--<field_name>.pretrained_revision` from the CLI, else from the `--config_path` file."""
    revision = parse_arg("pretrained_revision", get_cli_overrides(field_name) or [])
    if revision is None:
        revision = parse_arg("pretrained_revision", get_yaml_overrides(field_name))
    return revision


def get_type_arg(field_name: str, args: Sequence[str] | None = None) -> str | None:
    return parse_arg(f"{field_name}.{draccus.CHOICE_TYPE_KEY}", args)


def _register_scoped_actions(
    wrapper: Wrapper, parser: SuppressingArgumentParser, cli_args: Sequence[str]
) -> None:
    """Like draccus's own Wrapper.register_actions, but for a ChoiceType field only recurses into
    the already-selected subclass (per CLI `.type` args), instead of every registered choice.

    This mirrors draccus 0.11.x's internal wrapper traversal because its public parser eagerly registers
    every choice before parsing the command line. Keep this in sync when updating draccus.
    """
    if isinstance(wrapper, ChoiceWrapper):
        group = parser.add_argument_group(title=wrapper.title, description=wrapper.description)
        children = wrapper._children
        arg_name = f"{wrapper.dest}.{draccus.CHOICE_TYPE_KEY}" if wrapper.dest else draccus.CHOICE_TYPE_KEY
        group.add_argument(
            f"--{arg_name}",
            choices=list(children.keys()),
            help=f"Which type of {wrapper.title} to use",
            required=wrapper.required,
        )
        selected = get_type_arg(wrapper.dest, cli_args) if wrapper.dest else None
        if selected in children:
            _register_scoped_actions(children[selected], parser, cli_args)
    elif isinstance(wrapper, DataclassWrapper):
        group = parser.add_argument_group(title=wrapper.title, description=wrapper.description)
        for child in wrapper._children:
            if isinstance(child, AggregateWrapper):
                parser.add_argument(
                    f"--{child.name}", type=str, required=False, help=f"Config file for {child.name}"
                )
                _register_scoped_actions(child, parser, cli_args)
            elif isinstance(child, FieldWrapper):
                child.add_action(group)
    elif isinstance(wrapper, UnionWrapper):
        group = parser.add_argument_group(title=wrapper.title, description=wrapper.description)
        has_field_wrapper = False
        for child in wrapper._children:
            if isinstance(child, (DataclassWrapper, ChoiceWrapper)):
                _register_scoped_actions(child, parser, cli_args)
            elif isinstance(child, FieldWrapper):
                has_field_wrapper = True
        if has_field_wrapper:
            group.add_argument(f"--{wrapper.dest}", required=False)
    else:
        wrapper.register_actions(parser)


def print_scoped_help(config_class: type, cli_args: Sequence[str]) -> None:
    """Prints --help output scoped to the choices already resolved on the CLI (e.g. --env.type=pusht),
    instead of draccus's default of expanding every registered subclass of every ChoiceType field."""
    parser = SuppressingArgumentParser(formatter_class=SimpleHelpFormatter)
    parser.add_argument(
        f"--{draccus.utils.CONFIG_ARG}", type=str, help="Path for a config file to parse with draccus"
    )
    _register_scoped_actions(DataclassWrapper(config_class), parser, cli_args)
    parser.print_help()


def filter_arg(field_to_filter: str, args: Sequence[str] | None = None) -> list[str]:
    if args is None:
        return []
    option = f"--{field_to_filter}"
    filtered_args = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == option:
            index += 1
            if index < len(args) and not args[index].startswith("--"):
                index += 1
            continue
        if arg.startswith(f"{option}="):
            index += 1
            continue
        filtered_args.append(arg)
        index += 1
    return filtered_args


def filter_path_args(fields_to_filter: str | list[str], args: Sequence[str] | None = None) -> list[str]:
    """
    Filters command-line arguments related to fields with specific path arguments.

    Args:
        fields_to_filter (str | list[str]): A single str or a list of str whose arguments need to be filtered.
        args (Sequence[str] | None): The sequence of command-line arguments to be filtered.
            Defaults to None.

    Returns:
        list[str]: A filtered list of arguments, with arguments related to the specified
        fields removed.

    Raises:
        ArgumentError: If both a path argument (e.g., `--field_name.path`) and a type
            argument (e.g., `--field_name.type`) are specified for the same field.
    """
    if isinstance(fields_to_filter, str):
        fields_to_filter = [fields_to_filter]

    filtered_args = [] if args is None else list(args)

    for field in fields_to_filter:
        if get_path_arg(field, args):
            if get_type_arg(field, args):
                raise ArgumentError(
                    argument=None,
                    message=f"Cannot specify both --{field}.{PATH_KEY} and --{field}.{draccus.CHOICE_TYPE_KEY}",
                )
            option_prefix = f"--{field}."
            retained_args = []
            index = 0
            while index < len(filtered_args):
                arg = filtered_args[index]
                if arg.startswith(option_prefix):
                    index += 1
                    if (
                        "=" not in arg
                        and index < len(filtered_args)
                        and not filtered_args[index].startswith("--")
                    ):
                        index += 1
                    continue
                retained_args.append(arg)
                index += 1
            filtered_args = retained_args

    return filtered_args


def extract_path_fields_from_config(config_path: str, path_fields: list[str]) -> str:
    """Extract `path` fields from a YAML/JSON config before draccus processes it.

    When a user specifies e.g. ``policy.path: lerobot/smolvla_base`` in a YAML config,
    draccus will fail because ``path`` is not a valid field on policy config classes.
    This function extracts those path values, stores them in ``_config_path_args`` for
    later retrieval by ``get_path_arg()``, and returns a cleaned temp config file path.
    """
    config_file = Path(config_path)
    suffix = config_file.suffix.lower()

    if suffix in (".yaml", ".yml"):
        with open(config_file) as f:
            config_data = yaml.safe_load(f)
    elif suffix == ".json":
        with open(config_file) as f:
            config_data = json.load(f)
    else:
        return config_path

    if not isinstance(config_data, dict):
        return config_path

    modified = False
    # Sanitize before extracting overrides or losing the checkpoint filename to a temp path.
    if config_file.name == TRAIN_CONFIG_NAME:
        modified = sanitize_checkpoint_consent(config_data)
    for field in path_fields:
        if field in config_data and isinstance(config_data[field], dict) and PATH_KEY in config_data[field]:
            _config_path_args[field] = str(config_data[field].pop(PATH_KEY))
            remaining = config_data[field]
            if remaining:
                _config_yaml_overrides[field] = _flatten_to_cli_args(remaining)
            del config_data[field]
            modified = True

    if not modified:
        return config_path

    # Write cleaned config to a temp file
    with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as tmp:
        if suffix in (".yaml", ".yml"):
            yaml.dump(config_data, tmp, default_flow_style=False)
        else:
            json.dump(config_data, tmp, indent=2)
    return tmp.name


def wrap(config_path: Path | None = None) -> Callable[[F], F]:
    """
    HACK: Similar to draccus.wrap but does three additional things:
        - Will remove '.path' arguments from CLI in order to process them later on.
        - If a 'config_path' is passed and the main config class has a 'from_pretrained' method, will
          initialize it from there to allow to fetch configs from the hub directly
        - Will load plugins specified in the CLI arguments. These plugins will typically register
            their own subclasses of config classes, so that draccus can find the right class to instantiate
            from the CLI '.type' arguments
    """

    def wrapper_outer(fn: F) -> F:
        @wraps(fn)
        def wrapper_inner(*args: Any, **kwargs: Any) -> Any:
            argspec = inspect.getfullargspec(fn)
            argtype = argspec.annotations[argspec.args[0]]
            if len(args) > 0 and type(args[0]) is argtype:
                cfg = args[0]
                args = args[1:]
            else:
                cli_args = sys.argv[1:]
                plugin_args = parse_plugin_args(PLUGIN_DISCOVERY_SUFFIX, cli_args)
                for plugin_cli_arg, plugin_path in plugin_args.items():
                    try:
                        load_plugin(plugin_path)
                    except PluginLoadError as e:
                        # add the relevant CLI arg to the error message
                        raise PluginLoadError(f"{e}\nFailed plugin CLI Arg: {plugin_cli_arg}") from e
                    cli_args = filter_arg(plugin_cli_arg, cli_args)
                if "--help" in cli_args or "-h" in cli_args:
                    print_scoped_help(argtype, cli_args)
                    sys.exit(0)
                config_path_cli = parse_arg("config_path", cli_args)
                if has_method(argtype, "__get_path_fields__"):
                    path_fields = argtype.__get_path_fields__()
                    # Extract first so CLI overrides of file-provided paths are filtered too.
                    if config_path_cli:
                        config_path_cli = extract_path_fields_from_config(config_path_cli, path_fields)
                    cli_args = filter_path_args(path_fields, cli_args)
                try:
                    if has_method(argtype, "from_pretrained") and config_path_cli:
                        cli_args = filter_arg("config_path", cli_args)
                        cfg = argtype.from_pretrained(config_path_cli, cli_args=cli_args)
                    else:
                        if config_path_cli:
                            cli_args = filter_arg("config_path", cli_args)
                        cfg = draccus.parse(
                            config_class=argtype,
                            config_path=config_path_cli or config_path,
                            args=cli_args,
                        )
                except DecodingError as e:
                    print(f"error: {e}", file=sys.stderr)
                    # draccus reports an exception raised by a config's `__post_init__` as a `ParsingError`
                    # ("Couldn't instantiate class ...") and keeps the exception itself only as the cause.
                    cause = e.__cause__
                    while isinstance(cause, DecodingError):
                        cause = cause.__cause__
                    if isinstance(cause, ParsingError) and cause.__cause__ is not None:
                        print(f"{type(cause.__cause__).__name__}: {cause.__cause__}", file=sys.stderr)
                    sys.exit(1)
            response = fn(cfg, *args, **kwargs)
            return response

        return cast(F, wrapper_inner)

    return cast(Callable[[F], F], wrapper_outer)
