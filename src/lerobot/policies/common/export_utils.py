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

"""Helpers to export a policy one part at a time."""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from threading import get_ident

from torch import Tensor, nn
from torch.nn.modules.module import register_module_parameter_registration_hook

from ..utils import rename_legacy_vision_model_keys


@contextmanager
def parameters_on_meta() -> Iterator[None]:
    """Move each new weight of modules that this thread builds inside to the meta device, which holds no data.

    Buffers, like rotary tables, stay real. A policy that moves itself to its device, like pi0.5, needs a copy of
    its config. Set `device` to None in the copy: `dataclasses.replace` would pick a device again. GR00T takes
    `_load_base_weights=False`, or it reads the weights of its base model. A policy that runs its layers while it
    is built, like Diffusion, or moves one of them, like FastWAM, fails in it. FLUX.3 and LongWAM fail in
    `load_modules`, because they move other tensors along. Open it in one thread at a time.
    """

    thread = get_ident()

    def to_meta(module: nn.Module, name: str, weight: nn.Parameter) -> nn.Parameter | None:
        # None keeps the weight as it is, so one that two modules share stays shared.
        if weight.is_meta or get_ident() != thread:
            return None
        return nn.Parameter(weight.to("meta"), requires_grad=weight.requires_grad)

    hook = register_module_parameter_registration_hook(to_meta)
    try:
        yield
    finally:
        hook.remove()


def load_modules(
    policy: nn.Module, checkpoint: Mapping[str, Tensor], modules: Iterable[str], device: str
) -> None:
    """Load `modules` of a `policy` built under `parameters_on_meta`. Code that needs another module then fails.

    So a part can be exported with memory for only its own weights: an empty module replaces each other one that
    owns a weight or a saved buffer. The modules around `modules` stay: what they own themselves, like ACT's
    `vae_encoder_pos_enc`, is loaded too. The policy is then in evaluation mode.

    Args:
        policy: A new policy, built for this call.
        checkpoint: The tensors of a file that LeRobot or OpenPI saved. Only those that are loaded are read. So they
            can point into the file, as those of safetensors' `load_file` do. On Linux, that function fails for a
            file larger than memory plus swap. There, a mapping can read each one when it is asked for. A file
            that only the policy's `from_pretrained` can convert, like `lerobot/xvla-base`, must be saved again first.
        modules: Their names in the policy, such as "model.action_in_proj", or "" for the whole policy.
        device: Where the policy's own `to` moves what is loaded. Praxis's needs its encoder, so list that too.
    """
    # Inside the block, loaded weights lose their data. A second call would take the empty modules as loaded.
    if nn.LayerNorm(1).weight.is_meta or not all(weight.is_meta for weight in policy.parameters()):
        raise ValueError("Build a new policy inside `parameters_on_meta`, and load it once, outside of it.")
    # Not the values of `state_dict`: a hook can copy them, as in NAT-VLA.
    own: dict[str, Tensor] = dict(policy.named_parameters(remove_duplicate=False))
    saved = policy.state_dict().keys()
    own |= {name: value for name, value in policy.named_buffers(remove_duplicate=False) if name in saved}
    listed = {module for name in modules for module in policy.get_submodule(name).modules()}
    wanted: dict[str, Tensor] = {}
    unlisted = set()
    for name, weight in own.items():
        owner = name.rpartition(".")[0]
        if listed.isdisjoint(policy.get_submodule(owner).modules()):
            parent, _, child = owner.rpartition(".")
            unlisted.add((policy.get_submodule(parent), child))
        else:
            wanted[name] = weight
    if not wanted:
        raise ValueError("The listed modules have no weights.")
    # Names in place of the tensors, so that the conversion of OpenPI's names reads none of them.
    names = getattr(policy, "_convert_openpi_state_dict", dict)({name: name for name in checkpoint})
    # The policy's load hook would rename SigLIP's old names only after the look-up below.
    rename_legacy_vision_model_keys(policy, names, "")
    # By tensor: a saved checkpoint holds a weight that two modules share under one of its names only.
    sources = {weight: names[name] for name, weight in own.items() if isinstance(names.get(name), str)}
    # That conversion can also take a weight from the policy itself, where it has no data.
    if lacking := [name for name, weight in wanted.items() if weight not in sources]:
        raise RuntimeError(f"The checkpoint lacks {', '.join(lacking)}.")
    loaded = {}
    for weight in dict.fromkeys(wanted.values()):  # one Parameter for all modules that share it
        # On the CPU first: a copy from the file straight to a Jetson's GPU leaves its pages in memory.
        value = checkpoint[sources[weight]].to(weight.dtype, copy=True).to(device)
        loaded[weight] = nn.Parameter(value) if isinstance(weight, nn.Parameter) else value
    weights = {name: loaded[weight] for name, weight in wanted.items()}
    policy.load_state_dict(weights, strict=False, assign=True)
    for parent, child in unlisted:
        # Not None: pi0.5 with past states skips a projection that is None.
        setattr(parent, child, nn.Module())
    policy.to(device).eval()
