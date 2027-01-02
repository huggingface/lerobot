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
"""Policy runtimes: installed engines that compute a policy instead of its own forward pass.

A runtime lives in its own package and registers a class under the ``lerobot.runtimes``
entry point group, for example in its ``pyproject.toml``::

    [project.entry-points."lerobot.runtimes"]
    myruntime = "my_package.lerobot:MyRuntime"

LeRobot never imports a runtime by name. ``--policy.runtime=myruntime`` selects one and
``--policy.runtime_kwargs='{...}'`` passes its options. Every entry point that builds a policy
(``make_policy``, ``lerobot-rollout``, ``lerobot-policy-server``) calls
:func:`prepare_policy_runtime` once on the built policy; the runtime returns the policy to use
in its place, with the same interface, so the scripts that drive it do not change.
"""

from __future__ import annotations

import logging
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from lerobot.configs.policies import PreTrainedConfig

logger = logging.getLogger(__name__)

RUNTIME_ENTRY_POINT_GROUP = "lerobot.runtimes"

RuntimeMode = Literal["inference", "training"]


@runtime_checkable
class PolicyRuntime(Protocol):
    """What a runtime registered under ``lerobot.runtimes`` provides.

    ``prepare`` receives a built policy with its weights loaded and on its device, and returns the
    policy to use instead: the same object with methods replaced, or a wrapper with the same
    interface (``select_action``, ``predict_action_chunk``, ``reset``, ``forward``, ``config``).
    ``mode`` says what the policy is about to be used for. ``sample_batch``, when the caller has
    one, is a batch as the policy's preprocessor produces it (for warm-up or calibration); it may
    be ``None``, in which case a runtime that needs data takes it from the first real batch.
    A runtime that cannot compute the policy, mode or device it is given raises with the reason.
    """

    name: str

    def prepare(
        self,
        policy: torch.nn.Module,
        *,
        mode: RuntimeMode,
        sample_batch: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> torch.nn.Module: ...


def available_runtimes() -> dict[str, EntryPoint]:
    """The runtimes installed in this environment, by name."""
    return {ep.name: ep for ep in entry_points(group=RUNTIME_ENTRY_POINT_GROUP)}


def load_runtime(name: str) -> PolicyRuntime:
    """Load the runtime registered as ``name``; an instance is made from a registered class."""
    installed = available_runtimes()
    if name not in installed:
        raise ValueError(
            f"Unknown policy runtime {name!r}. Installed runtimes: {sorted(installed) or 'none'}. "
            f"A runtime registers itself under the {RUNTIME_ENTRY_POINT_GROUP!r} entry point group "
            "of the package that provides it; install that package."
        )
    target = installed[name].load()
    runtime = target() if isinstance(target, type) else target
    if not callable(getattr(runtime, "prepare", None)):
        raise TypeError(f"Policy runtime {name!r} ({installed[name].value}) has no prepare() method.")
    return runtime


def prepare_policy_runtime(
    policy: torch.nn.Module,
    config: PreTrainedConfig,
    *,
    mode: RuntimeMode,
    sample_batch: dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Hand ``policy`` to the runtime ``config.runtime`` names; without one, return it unchanged."""
    name = getattr(config, "runtime", None)
    if not name:
        return policy
    runtime = load_runtime(name)
    options = dict(getattr(config, "runtime_kwargs", None) or {})
    logger.info(
        "Preparing the %s policy with runtime %r for %s (options: %s)", config.type, name, mode, options
    )
    prepared = runtime.prepare(policy, mode=mode, sample_batch=sample_batch, **options)
    if not isinstance(prepared, torch.nn.Module):
        raise TypeError(
            f"Policy runtime {name!r} returned a {type(prepared).__name__}; it must return the policy "
            "(a torch.nn.Module with the policy's interface)."
        )
    return prepared
