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

from types import SimpleNamespace

import pytest
import torch.nn as nn

pytest.importorskip("transformers")

from lerobot.policies.lingbot_vla_v2.modeling_lingbot_vla_v2 import QwenvlWithExpertV2Model  # noqa: E402
from lerobot.policies.pi0.modeling_pi0 import (  # noqa: E402
    PaliGemmaWithExpertModel as Pi0PaliGemmaWithExpertModel,
)
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    PaliGemmaWithExpertModel as Pi05PaliGemmaWithExpertModel,
)
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel  # noqa: E402


class _DummyContainer(nn.Module):
    def __init__(self, **children: nn.Module):
        super().__init__()
        for name, mod in children.items():
            setattr(self, name, mod)


def _make_smolvlm(freeze_vision_encoder: bool, train_expert_only: bool):
    inst = SmolVLMWithExpertModel.__new__(SmolVLMWithExpertModel)
    nn.Module.__init__(inst)
    vision = nn.Linear(2, 2)
    text = nn.Linear(2, 2)
    inst.vlm = _DummyContainer(model=_DummyContainer(vision_model=vision, text_model=text))
    inst.lm_expert = nn.Linear(2, 2)
    inst.freeze_vision_encoder = freeze_vision_encoder
    inst.train_expert_only = train_expert_only
    return inst, vision, inst.vlm, inst.lm_expert


def _make_paligemma(cls, freeze_vision_encoder: bool, train_expert_only: bool):
    inst = cls.__new__(cls)
    nn.Module.__init__(inst)
    vision = nn.Linear(2, 2)
    text = nn.Linear(2, 2)
    inst.paligemma = _DummyContainer(model=_DummyContainer(vision_tower=vision, language_model=text))
    inst.gemma_expert = nn.Linear(2, 2)
    inst.freeze_vision_encoder = freeze_vision_encoder
    inst.train_expert_only = train_expert_only
    return inst, vision, inst.paligemma, inst.gemma_expert


def _make_qwenvl(freeze_vision_encoder: bool, train_expert_only: bool):
    inst = QwenvlWithExpertV2Model.__new__(QwenvlWithExpertV2Model)
    nn.Module.__init__(inst)
    vision = nn.Linear(2, 2)
    text = nn.Linear(2, 2)
    inst.config = SimpleNamespace(
        freeze_vision_encoder=freeze_vision_encoder,
        train_expert_only=train_expert_only,
    )
    inst.qwenvl = _DummyContainer(model=_DummyContainer(visual=vision, language_model=text))
    inst.qwen_expert = nn.Linear(2, 2)
    return inst, vision, inst.qwenvl, inst.qwen_expert


_BUILDERS = [
    pytest.param(_make_smolvlm, id="smolvla"),
    pytest.param(lambda fv, te: _make_paligemma(Pi0PaliGemmaWithExpertModel, fv, te), id="pi0"),
    pytest.param(lambda fv, te: _make_paligemma(Pi05PaliGemmaWithExpertModel, fv, te), id="pi05"),
    pytest.param(_make_qwenvl, id="lingbot_vla_v2"),
]


@pytest.mark.parametrize("builder", _BUILDERS)
@pytest.mark.parametrize("freeze_vision_encoder", [False, True])
@pytest.mark.parametrize("train_expert_only", [False, True])
def test_vla_expert_train_and_eval_return_self_and_preserve_frozen_modes(
    builder,
    freeze_vision_encoder: bool,
    train_expert_only: bool,
):
    model, vision, vlm, expert = builder(freeze_vision_encoder, train_expert_only)

    assert model.train(True) is model
    assert model.training is True
    assert expert.training is True
    assert vision.training is (not freeze_vision_encoder and not train_expert_only)
    assert vlm.training is (not train_expert_only)

    assert model.eval() is model
    assert model.training is False
    assert expert.training is False
    assert vision.training is False
    assert vlm.training is False

    assert model.train(False) is model
    assert model.training is False

    assert model.train().eval() is model
    assert model.training is False

    assert model.eval().train() is model
    assert model.training is True
    assert expert.training is True
    assert vision.training is (not freeze_vision_encoder and not train_expert_only)
    assert vlm.training is (not train_expert_only)
