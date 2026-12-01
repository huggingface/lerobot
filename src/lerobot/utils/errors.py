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

import re
from collections.abc import Iterator
from contextlib import contextmanager

from lerobot.streaming.location import StorageLocation


class HubRateLimitError(OSError):
    """A dataset read from the Hugging Face Hub was rate-limited (HTTP 429)."""

    def __init__(self, repo_id: str | None = None, uri: str | None = None):
        if uri is None:
            # DataLoader's ExceptionWrapper reconstructs worker errors with the
            # formatted message as the only argument. Keep that message verbatim.
            self.repo_id = None
            self.uri = None
            super().__init__(repo_id)
            return
        self.repo_id = repo_id
        self.uri = uri
        dataset = f"dataset {repo_id!r}" if repo_id else f"dataset at {uri!r}"
        super().__init__(
            f"Failed to read {dataset} from the Hugging Face Hub: the Hub "
            "rate-limited this request (HTTP 429, RateLimited). Set HF_TOKEN or run "
            "`hf auth login` to authenticate for a higher rate limit, then retry."
        )

    def __reduce__(self):
        # OSError pickles by args, which would lose the dataset fields this error is
        # meant to carry across DataLoader worker boundaries.
        if self.uri is None:
            return (type(self), (str(self),))
        return (type(self), (self.repo_id, self.uri))


# The released Lance Python bindings map object-store failures to OSError and do not
# expose OpenDAL's error kind. Its Hugging Face service renders an HTTP 429 as
# ``RateLimited (temporary)``; once Lance's RetryLayer exhausts its retries the same
# kind is marked ``RateLimited (persistent)``. Match the kind and ignore that status
# suffix rather than treating every OSError or bare 429 as a Hub rate limit.
_HUB_RATE_LIMIT_PATTERN = re.compile(r"\brate\s*limited\b", re.IGNORECASE)


def _is_hub_rate_limit(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, HubRateLimitError):
            return False
        seen.add(id(current))
        if isinstance(current, OSError) and _HUB_RATE_LIMIT_PATTERN.search(str(current)):
            return True
        current = current.__cause__ or current.__context__
    return False


@contextmanager
def _translate_hub_rate_limit(repo_id: str | None, uri: str) -> Iterator[None]:
    """Turn a final Hub rate limit into a LeRobot error while preserving its cause."""
    try:
        yield
    except HubRateLimitError:
        raise
    except Exception as error:
        location = StorageLocation.parse(uri)
        if location.is_hf and _is_hub_rate_limit(error):
            raise HubRateLimitError(repo_id or location.repo_id, uri) from error
        raise


class DeviceNotConnectedError(ConnectionError):
    """Exception raised when the device is not connected."""

    def __init__(self, message="This device is not connected. Try calling `connect()` first."):
        self.message = message
        super().__init__(self.message)


class DeviceAlreadyConnectedError(ConnectionError):
    """Exception raised when the device is already connected."""

    def __init__(
        self,
        message="This device is already connected. Try not calling `connect()` twice.",
    ):
        self.message = message
        super().__init__(self.message)
