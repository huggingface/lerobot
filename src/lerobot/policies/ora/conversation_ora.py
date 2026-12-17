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

# The turn layout, state text and gapped M-RoPE positions follow amazon-far/Ora (Apache-2.0, Copyright
# Amazon.com, Inc. or its affiliates): ora/models/qwen3_5/{eviction,mrope}.py, ora/models/tokenizers/state.py and
# ora/inference/streaming/trt_backend.py.
"""Ora's conversation: the token layout of a turn, the state text and the positions of an episode's steps.

An episode is one chat. Each policy step opens a user turn (camera images, the binned state and, on the opening
step only, the task) that the assistant answers with a reasoning turn, an action turn or the end of the episode.
A step whose answer is an action leaves the full-attention layers' context before the next step and gives its
positions back; the opening step and reasoning steps stay. The processor lays a training window out with these
helpers and the policy lays out the steps it runs with them, so both agree token for token.
"""

from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError, RepositoryNotFoundError
from torch import Tensor

from lerobot.utils.hub import split_hub_reference
from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
else:
    AutoTokenizer = None
    smart_resize = None

# Ora appends 4,096 action tokens, then <|robot_task_done|> and <|action_mask|>, to the Qwen3.5 tokenizer. The
# codec's local id i is the token `<|action_i|>`.
ACTION_TOKEN_COUNT = 4_096
TASK_DONE_TOKEN = "<|robot_task_done|>"  # nosec B105
ACTION_MASK_TOKEN = "<|action_mask|>"  # nosec B105
ORA_ADDED_TOKENS = [f"<|action_{i}|>" for i in range(ACTION_TOKEN_COUNT)] + [
    TASK_DONE_TOKEN,
    ACTION_MASK_TOKEN,
]

# Qwen3.5 vision: 16-pixel patches, merged 2x2 into one language-model token.
PATCH_SIZE = 16
MERGE_SIZE = 2
STATE_BINS = 256

IMAGE_PAD = "<|image_pad|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
USER_HEADER = "<|im_start|>user\n"
ASSISTANT_HEADER = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>\n"
# Tokens of the turn protocol, by role, as `OraConfig.token_ids` records their ids.
PROTOCOL_TOKENS = {
    "pad": "<|endoftext|>",
    "image_pad": IMAGE_PAD,
    "think": THINK_OPEN,
    "im_end": "<|im_end|>",
    "newline": "\n",
    "first_action": "<|action_0|>",
    "task_done": TASK_DONE_TOKEN,
    "action_mask": ACTION_MASK_TOKEN,
}


# The folder of a checkpoint where its preprocessor saves the tokenizer.
TOKENIZER_FOLDER = "tokenizer"


def checkpoint_tokenizer(checkpoint: str | PathLike | None) -> Path | None:
    """The tokenizer folder saved in the checkpoint at `checkpoint` (a folder, or a Hub repository whose folder is
    downloaded), or None when there is none, as for a policy built from the VLM."""
    if checkpoint is None:
        return None
    if Path(checkpoint).is_dir():
        folder = Path(checkpoint) / TOKENIZER_FOLDER
        return folder if folder.is_dir() else None
    repo_id, revision = split_hub_reference(str(checkpoint))
    try:
        snapshot = snapshot_download(
            str(repo_id), revision=revision, allow_patterns=[f"{TOKENIZER_FOLDER}/*"]
        )
    except (HFValidationError, RepositoryNotFoundError, LocalEntryNotFoundError):
        return None
    folder = Path(snapshot) / TOKENIZER_FOLDER
    return folder if folder.is_dir() else None


def load_ora_tokenizer(name: str, revision: str | None = None):
    """The Qwen3.5 tokenizer of `name` with Ora's 4,098 added tokens, appended in order when missing."""
    require_package("transformers", extra="ora")
    repo_id, revision = split_hub_reference(name, revision)
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    vocab = tokenizer.get_vocab()
    missing = [token for token in ORA_ADDED_TOKENS if token not in vocab]
    if missing and len(missing) != len(ORA_ADDED_TOKENS):
        raise ValueError(f"{name} holds only some of Ora's added tokens.")
    if missing:
        tokenizer.add_tokens(missing, special_tokens=True)
    ids = tokenizer.convert_tokens_to_ids(ORA_ADDED_TOKENS)
    if ids != list(range(ids[0], ids[0] + len(ORA_ADDED_TOKENS))):
        raise ValueError(f"Ora's added tokens of {name} must have consecutive ids.")
    return tokenizer


def protocol_token_ids(tokenizer) -> dict[str, int]:
    """The ids of the turn protocol's tokens (`PROTOCOL_TOKENS`) in `tokenizer`."""
    ids = {}
    for role, token in PROTOCOL_TOKENS.items():
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"{token!r} must be a single token, got {encoded}")
        ids[role] = encoded[0]
    return ids


def image_grid(height: int, width: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Patch grid (rows, columns) of an image after Qwen's aspect-preserving resize."""
    resized_height, resized_width = smart_resize(
        height, width, factor=PATCH_SIZE * MERGE_SIZE, min_pixels=min_pixels, max_pixels=max_pixels
    )
    return resized_height // PATCH_SIZE, resized_width // PATCH_SIZE


def image_token_count(grid: tuple[int, int]) -> int:
    return grid[0] * grid[1] // MERGE_SIZE**2


def state_text(normalized_state: Tensor) -> list[str]:
    """`State: ddd ... ddd;` for each row of (B, state_dim) quantile-normalized states.

    Each dimension falls in one of 256 bins of [-1, 1) (values outside land in the first or last bin), written
    with three digits, as upstream's `BinningStateTokenizer` with zero-padded indices.
    """
    edges = torch.linspace(-1.0, 1.0, STATE_BINS + 1, dtype=torch.float64)[:-1]
    bins = (torch.bucketize(normalized_state.detach().cpu().double(), edges, right=True) - 1).clamp(
        0, STATE_BINS - 1
    )
    return ["State: " + " ".join(f"{int(value):03d}" for value in row) + ";" for row in bins]


def user_turn_text(camera_labels: Sequence[str], state: str, prompt: str = "") -> str:
    """A user observation turn with one `<|image_pad|>` per camera (expanded by `expand_image_pads`)."""
    cameras = "".join(f"{label}: <|vision_start|>{IMAGE_PAD}<|vision_end|>" for label in camera_labels)
    return f"{USER_HEADER}{cameras}{state}{prompt}{TURN_END}"


def reasoning_turn_text(reasoning: str, content: str = "") -> str:
    """The body of a reasoning turn after the assistant header, as Ora's chat template renders it."""
    return f"{THINK_OPEN}\n{reasoning}\n{THINK_CLOSE}\n\n{content}{TURN_END}"


def expand_image_pads(token_ids: Sequence[int], image_pad_id: int, counts: Sequence[int]) -> list[int]:
    """Replace the i-th `<|image_pad|>` of `token_ids` by `counts[i]` of them.

    `<|image_pad|>` is a special token, so tokenizing one per image and expanding gives the same ids as
    tokenizing the expanded text.
    """
    expanded: list[int] = []
    image = 0
    for token in token_ids:
        if token == image_pad_id:
            expanded.extend([image_pad_id] * counts[image])
            image += 1
        else:
            expanded.append(token)
    if image != len(counts):
        raise ValueError(f"Expected {len(counts)} images in the turn, found {image}.")
    return expanded


def mrope_positions(
    token_ids: Sequence[int], grids: Sequence[tuple[int, int]], start: int, image_pad_id: int
) -> tuple[Tensor, int]:
    """3-D M-RoPE positions (temporal, height, width) of a run of tokens laid out from position `start`.

    A text token takes the next position on all three axes. An image's tokens share the temporal position and
    spread over its merged grid on the other two; the image then advances the position by the larger grid
    side, as `Qwen3_5Model.get_rope_index`. Returns the (3, n) positions and the next free position.
    """
    pieces = []
    cursor = start
    index = 0
    image = 0
    while index < len(token_ids):
        if token_ids[index] != image_pad_id:
            end = index
            while end < len(token_ids) and token_ids[end] != image_pad_id:
                end += 1
            pieces.append(torch.arange(cursor, cursor + end - index).expand(3, -1))
            cursor += end - index
            index = end
            continue
        rows, columns = (side // MERGE_SIZE for side in grids[image])
        row = torch.arange(rows).repeat_interleave(columns)
        column = torch.arange(columns).repeat(rows)
        pieces.append(torch.stack((torch.full_like(row, cursor), cursor + row, cursor + column)))
        cursor += max(rows, columns)
        index += rows * columns
        image += 1
    if image != len(grids):
        raise ValueError(f"Expected {len(grids)} images in the tokens, found {image}.")
    positions = torch.cat(pieces, dim=1) if pieces else torch.zeros(3, 0, dtype=torch.long)
    return positions, cursor
