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

import pickle

import pytest
from torch.utils.data._utils.worker import ExceptionWrapper

from lerobot.utils.errors import HubRateLimitError


def test_hub_rate_limit_error_survives_dataloader_exception_wrapper():
    try:
        raise HubRateLimitError("dummy/repo", "hf://datasets/dummy/repo")
    except HubRateLimitError:
        wrapper = ExceptionWrapper(where="in DataLoader worker process 0")

    with pytest.raises(HubRateLimitError) as excinfo:
        wrapper.reraise()

    message = str(excinfo.value)
    assert message.startswith("Caught HubRateLimitError in DataLoader worker process 0.")
    assert "Failed to read dataset 'dummy/repo'" in message
    assert "HF_TOKEN" in message
    assert "hf auth login" in message
    assert excinfo.value.repo_id is None
    assert excinfo.value.uri is None

    restored = pickle.loads(pickle.dumps(excinfo.value))
    assert str(restored) == message
