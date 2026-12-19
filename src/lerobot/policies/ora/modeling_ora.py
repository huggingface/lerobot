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

# Ora is released by Amazon FAR (amazon-far/Ora, Apache-2.0, Copyright Amazon.com, Inc. or its affiliates). The
# decoding (route, action and text vocabularies, forced opening reasoning, adaptive action temperature) follows
# its streaming runtime, ora/inference/streaming/trt_backend.py and ora/inference/trtllm/turn_protocol.py; the
# attention rule of evicted steps follows ora/models/qwen3_5/eviction.py.
"""Ora: Qwen3.5 writing robot actions as tokens of an FSQ action codec, one episode as one conversation."""

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from huggingface_hub.constants import CONFIG_NAME
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from lerobot.lerobot_types import PolicyOutput
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.utils.device_utils import resolve_safetensors_device
from lerobot.utils.import_utils import _transformers_available, require_package
from lerobot.utils.language import require_single_text_output

from ..checkpoint import SafetensorsCheckpoint
from ..chunk import ChunkPolicySpec, ExecutionMode
from ..pretrained import PreTrainedPolicy
from ..utils import log_model_loading_keys
from .action_codec_ora import CODEC_WEIGHTS_NAME, OraActionCodec, codec_folder
from .configuration_ora import OraConfig
from .conversation_ora import (
    ACTION_TOKEN_COUNT,
    MERGE_SIZE,
    PATCH_SIZE,
    THINK_CLOSE,
    checkpoint_tokenizer,
    load_ora_tokenizer,
    mrope_positions,
)
from .processor_ora import (
    ORA_ACTION_SLOTS,
    ORA_IMAGE_STEPS,
    ORA_LOSS_MASK,
    ORA_POSITION_IDS,
    ORA_PRESERVED,
    ORA_PROMPT_ATTENTION_MASK,
    ORA_PROMPT_TOKENS,
    ORA_STEP_ATTENTION_MASK,
    ORA_STEP_IDS,
    ORA_STEP_TOKENS,
    OraRelativeActionsProcessorStep,
)

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoConfig, DynamicCache, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    from .action_runtime_ora import ActionRuntime, ReplayCache
else:
    AutoConfig = DynamicCache = Qwen3_5ForConditionalGeneration = Qwen2VLImageProcessor = None

# Upstream's robot client sends the same observation again at most this many times after reasoning turns; the
# last turn is then made to act.
MAX_REASONING_TURNS = 8
ADAPTIVE_TEMPERATURE_STEP = 0.1


def eviction_mask(step_ids: Tensor, preserved: Tensor, padding: Tensor) -> Tensor:
    """(B, 1, T, T) boolean attention of the full-attention layers over a training window.

    A token of step S sees, causally, the tokens of its own step and the kept tokens of earlier steps (upstream's
    `query in step S attends key k iff (k preserved and step(k) <= S) or step(k) == S`). Padding tokens see only
    themselves, so that no attention row is empty, and no other token sees them.
    """
    length = step_ids.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool, device=step_ids.device).tril()
    query_step, key_step = step_ids[:, :, None], step_ids[:, None, :]
    visible = (preserved[:, None, :] & (key_step <= query_step)) | (key_step == query_step)
    itself = torch.eye(length, dtype=torch.bool, device=step_ids.device)
    return (causal & ((visible & padding[:, None, :]) | itself)).unsqueeze(1)


def sample_token(logits: Tensor, allowed: Tensor, temperature: float, top_k: int) -> int:
    """One token among `allowed`: the most likely at temperature 0, else sampled among the `top_k` most likely."""
    scores = logits.float().masked_fill(~allowed, float("-inf"))
    if temperature == 0 or top_k == 1:
        return int(scores.argmax())
    if top_k:
        scores, indices = scores.topk(min(top_k, int(allowed.sum())))
    else:
        indices = None
    choice = torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)
    return int(choice if indices is None else indices[choice])


@dataclass
class OraSession:
    """One environment's episode: the model's context and the state of its turn protocol."""

    cache: Any
    action_temperature: float
    kept_length: int = 0  # tokens the full-attention layers keep
    preserved_end: int = 0  # position where the next step starts
    opening: bool = True
    prompt: list[int] | None = None
    new_instruction: bool = False  # the prompt changed: the next step opens with the user's new instruction
    done: bool = False
    last_codes: list[int] | None = None
    last_row: Tensor | None = None
    reasoning: list[str] = field(default_factory=list)
    replay: "ReplayCache | None" = None


class OraPolicy(PreTrainedPolicy):
    """Ora (Amazon FAR): Qwen3.5 answering each observation with reasoning, an action chunk or the end of the task.

    Training predicts every token of the window's assistant turns (`OraConversationStep`) under Ora's attention
    rule. Inference keeps one conversation per environment: each step's observation is prefilled into the
    conversation's cache, the first sampled token routes the answer, and an action answer leaves the
    full-attention layers' cache (the Gated DeltaNet layers keep every token in their state).
    """

    config_class = OraConfig
    name = "ora"

    def __init__(self, config: OraConfig, **kwargs: Any) -> None:
        super().__init__(config)
        # A new policy starts from the language model's and the codec's weights; a checkpoint brings its own
        # (`from_pretrained` and `make_policy` set pretrained_path before building), except a codec other than
        # its own, which `_load_checkpoint` loads.
        starts_from_pretrained = config.pretrained_path is None
        config.validate_features()
        require_package("transformers", extra="ora")
        self.config = config
        codec_config, token_ids, vlm_config_dict = config.assets()

        codec_config = {key: value for key, value in codec_config.items() if key != "source"}
        self.action_codec = OraActionCodec(codec_config)
        # Whether the codec's weights are loaded; otherwise they come with the checkpoint (see _load_checkpoint).
        self._codec_loaded = starts_from_pretrained
        if starts_from_pretrained:
            self._load_codec_weights()
        self.action_codec.requires_grad_(False).eval()
        self._check_codec()

        vocab_size = token_ids["action_mask"] + 1
        if starts_from_pretrained:
            vlm_config = AutoConfig.from_pretrained(config.vlm, revision=config.vlm_revision)
            vlm_config.text_config.mtp_num_hidden_layers = 0
            self.vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
                config.vlm, config=vlm_config, revision=config.vlm_revision, dtype=config.dtype,
                attn_implementation="sdpa",
            )  # fmt: skip
            if self.vlm.config.text_config.vocab_size < vocab_size:
                self.vlm.resize_token_embeddings(vocab_size)
        else:
            self.vlm = Qwen3_5ForConditionalGeneration._from_config(
                AutoConfig.for_model(**vlm_config_dict), attn_implementation="sdpa", dtype=config.dtype
            )
        self._check_vlm(vocab_size)

        if config.freeze_vision_encoder:
            self.vlm.model.visual.requires_grad_(False)
        if config.gradient_checkpointing:
            self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.image_processor = Qwen2VLImageProcessor(
            min_pixels=config.image_min_pixels,
            max_pixels=config.image_max_pixels,
            patch_size=PATCH_SIZE,
            temporal_patch_size=self.vlm.config.vision_config.temporal_patch_size,
            merge_size=MERGE_SIZE,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            do_rescale=False,
        )
        self.full_attention_layers = [
            index
            for index, layer_type in enumerate(self.vlm.config.text_config.layer_types)
            if layer_type == "full_attention"
        ]
        first_action = token_ids["first_action"]
        vocab = self.vlm.config.text_config.vocab_size
        allowed = torch.zeros(3, vocab, dtype=torch.bool)
        allowed[0, first_action : first_action + self.action_codec.codebook_size] = True
        allowed[1] = allowed[0]
        allowed[1, [token_ids["think"], token_ids["task_done"]]] = True
        allowed[2, :first_action] = True
        allowed[2, token_ids["task_done"]] = True
        # Vocabularies of an action slot, of a turn's first token and of reasoning text.
        self.register_buffer("allowed_tokens", allowed, persistent=False)
        self._tokenizer = None
        self._action_runtime: ActionRuntime | None = None
        self.reset()

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """LoRA on the language model's projections, and on the token embedding and LM head: a new codec gives
        the 4,096 action tokens new meanings, which only those two layers can re-learn."""
        projections = "q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj"
        return {
            "target_modules": rf"vlm\.(model\.language_model\.(layers\..*\.({projections})|embed_tokens)|lm_head)",
            "modules_to_save": [],
        }

    def _check_codec(self) -> None:
        codec, config = self.action_codec, self.config
        action_feature = config.action_feature
        if action_feature is None:
            raise ValueError("Ora needs an action feature.")
        if codec.chunk_length != config.chunk_size:
            raise ValueError(f"chunk_size must be the action codec's chunk length, {codec.chunk_length}")
        if codec.action_dim != action_feature.shape[0]:
            raise ValueError(
                f"The action codec writes {codec.action_dim}-D actions, the policy's actions have "
                f"{action_feature.shape[0]} dimensions."
            )
        if codec.codebook_size > ACTION_TOKEN_COUNT:
            raise ValueError(
                f"Ora has {ACTION_TOKEN_COUNT} action tokens, the codec needs {codec.codebook_size}."
            )
        codec_relative = (config.action_codec_config or {}).get("relative_action_names")
        if (
            codec_relative is None or config.action_feature_names is None
        ):  # the converted release records none
            return
        if config.pose_action_arms:
            raise ValueError(
                "lerobot-train-tokenizer makes actions relative by subtraction, so its codecs can't encode the "
                "composed poses of pose_action_arms."
            )
        names = config.action_feature_names
        codec_names = config.action_codec_config.get("action_names")
        if codec_names is not None and list(codec_names) != list(names):
            raise ValueError(
                f"The action codec encodes the actions {codec_names}, in this order; the policy's actions are "
                f"{names}."
            )
        relative = self._relative_step().relative_mask(len(names)) if config.use_relative_actions else []
        policy_relative = [name for name, is_relative in zip(names, relative, strict=False) if is_relative]
        if sorted(codec_relative) != sorted(policy_relative):
            raise ValueError(
                f"The action codec was trained with {codec_relative or 'no'} relative dimensions, the policy makes "
                f"{policy_relative or 'none'} relative (use_relative_actions, relative_exclude_joints)."
            )

    def _relative_step(self) -> OraRelativeActionsProcessorStep:
        return OraRelativeActionsProcessorStep(
            exclude_joints=self.config.relative_exclude_joints,
            action_names=self.config.action_feature_names,
            pose_arms=self.config.pose_action_arms,
        )

    def _hold(self, last_row: Tensor) -> Tensor:
        """The action that keeps the robot where the last action left it, (1, action_dim)."""
        if not self.config.use_relative_actions:
            return last_row[None]
        return self._relative_step().still(last_row[None])

    def _check_vlm(self, vocab_size: int) -> None:
        vision = self.vlm.config.vision_config
        if vision.patch_size != PATCH_SIZE or vision.spatial_merge_size != MERGE_SIZE:
            raise ValueError(f"Ora expects {PATCH_SIZE}-pixel patches merged {MERGE_SIZE}x{MERGE_SIZE}.")
        if self.vlm.config.text_config.vocab_size < vocab_size:
            raise ValueError(f"The VLM's vocabulary is smaller than Ora's tokenizer ({vocab_size}).")

    @property
    def tokenizer(self):
        """The checkpoint's tokenizer, which its preprocessor saves, or the VLM's for a new policy."""
        if self._tokenizer is None:
            if self.config.pretrained_path is None:
                self._tokenizer = load_ora_tokenizer(self.config.vlm, self.config.vlm_revision)
            else:
                self._tokenizer = load_ora_tokenizer(str(checkpoint_tokenizer(self.config.pretrained_path)))
        return self._tokenizer

    def get_optim_params(self) -> list[Tensor]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def reset(self) -> None:
        self._sessions: list[OraSession] = []
        self._action_queue: deque[Tensor] = deque(maxlen=self.config.n_action_steps)
        self._ahead: deque[tuple[Tensor, list[str] | None]] = deque()  # predicted chunks not played yet
        self._new_reasoning: list[str] | None = None

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        """Chunks of the current observation; the window history is a training-time layout only.

        Ora keeps each environment's conversation between chunks, within one session that `reset()` ends.
        """
        return ChunkPolicySpec(
            prediction_steps=self.config.chunk_size,
            execution_steps=self.config.n_action_steps,
            modes=(ExecutionMode.CHUNK,),
            training_max_delay=0,
        )

    # Model inputs

    def _image_features(self, images: list[Tensor]) -> tuple[list[Tensor], list[tuple[int, int]]]:
        """Language-model features of each (C, H, W) image in [0, 1], and its patch grid."""
        inputs = self.image_processor(images=images, return_tensors="pt", device=images[0].device)
        grid_thw = inputs["image_grid_thw"].to(images[0].device)
        outputs = self.vlm.model.get_image_features(inputs["pixel_values"], grid_thw)
        grids = [(int(h), int(w)) for _, h, w in grid_thw.tolist()]
        return list(outputs.pooler_output), grids

    def _embed(self, token_ids: Tensor, image_features: list[Tensor]) -> Tensor:
        embeddings = self.vlm.get_input_embeddings()(token_ids)
        if not image_features:
            return embeddings
        features = torch.cat(image_features).to(embeddings.dtype)
        image_tokens = (token_ids == self.config.token_ids["image_pad"]).unsqueeze(-1)
        if int(image_tokens.sum()) != len(features):
            raise ValueError(f"{int(image_tokens.sum())} image tokens for {len(features)} image features.")
        return embeddings.masked_scatter(image_tokens, features)

    def _language_model(self, embeddings: Tensor, full_attention: Tensor, padding: Tensor | None, positions: Tensor,
                        cache: Any = None) -> Tensor:  # fmt: skip
        return self.vlm.model.language_model(
            inputs_embeds=embeddings,
            attention_mask={"full_attention": full_attention, "linear_attention": padding},
            position_ids=positions,
            past_key_values=cache,
            use_cache=cache is not None,
        ).last_hidden_state

    # Training

    def window_hidden_states(self, batch: dict[str, Tensor], token_ids: Tensor) -> Tensor:
        """Last hidden states of training windows whose action placeholders `token_ids` fills, (B, T, hidden)."""
        padding = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
        # Each observation turn shows the images of one window step; a step sent twice is encoded once.
        image_steps = batch[ORA_IMAGE_STEPS].tolist()
        shown = sorted({(b, step) for b, steps in enumerate(image_steps) for step in steps if step >= 0})
        images = [batch[key][b, step] for b, step in shown for key in self.config.image_features]
        features, _ = self._image_features(images)
        cameras = len(self.config.image_features)
        index = {item: i * cameras for i, item in enumerate(shown)}
        ordered = [
            features[index[(b, step)] + camera]
            for b, steps in enumerate(image_steps)
            for step in steps
            if step >= 0
            for camera in range(cameras)
        ]
        embeddings = self._embed(token_ids, ordered)
        attention = eviction_mask(batch[ORA_STEP_IDS], batch[ORA_PRESERVED].bool(), padding)
        positions = batch[ORA_POSITION_IDS].permute(1, 0, 2)
        return self._language_model(embeddings, attention, padding.to(embeddings.dtype), positions)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        token_ids = batch[OBS_LANGUAGE_TOKENS]
        slots = batch[ORA_ACTION_SLOTS]
        actions = batch[ACTION]
        codec = self.action_codec
        codes = codec.encode(actions.reshape(-1, codec.chunk_length, codec.action_dim).float())
        codes = codes.reshape(len(token_ids), -1) + self.config.token_ids["first_action"]
        is_slot = slots >= 0
        token_ids = torch.where(is_slot, codes.gather(1, slots.clamp(min=0)), token_ids)
        hidden = self.window_hidden_states(batch, token_ids)

        supervised = batch[ORA_LOSS_MASK].bool()[:, 1:]
        logits = self.vlm.lm_head(hidden[:, :-1][supervised]).float()
        labels = token_ids[:, 1:][supervised]
        losses = functional.cross_entropy(logits, labels, reduction="none")
        is_action = is_slot[:, 1:][supervised]
        loss = losses.mean()
        metrics = {"loss": loss.item()}
        if bool(is_action.any()):
            metrics["action_loss"] = losses[is_action].mean().item()
            metrics["action_accuracy"] = (
                (logits[is_action].argmax(-1) == labels[is_action]).float().mean().item()
            )
        if bool((~is_action).any()):
            metrics["text_loss"] = losses[~is_action].mean().item()
        return loss, metrics

    # Inference

    def _new_session(self) -> OraSession:
        cache = DynamicCache(config=self.vlm.config.text_config)
        if self.config.action_cuda_graph or self.config.action_compile != "none":
            if not self.allowed_tokens.is_cuda:
                raise ValueError("Ora action compilation and graph replay require a CUDA policy")
            if self._action_runtime is None:
                self._action_runtime = ActionRuntime(self)
        return OraSession(
            cache=cache,
            action_temperature=self.config.action_temperature,
            replay=ReplayCache(cache, self.full_attention_layers) if self.config.action_cuda_graph else None,
        )

    def _feed(self, session: OraSession, token_ids: list[int] | Tensor, tail: list[int],
              image_features: Sequence[Tensor] = (), grids: Sequence[tuple[int, int]] = ()) -> Tensor:  # fmt: skip
        """Append tokens to the session's step and return the next-token logits."""
        device = self.allowed_tokens.device
        action_feed = (
            self._action_runtime is not None
            and session.last_codes is not None
            and (
                bool(image_features)
                or (
                    isinstance(token_ids, list)
                    and self.config.token_ids["first_action"]
                    <= token_ids[0]
                    < self.config.token_ids["first_action"] + self.action_codec.codebook_size
                )
            )
        )
        token_ids = torch.as_tensor(token_ids, device=device).reshape(1, -1)
        positions, end = mrope_positions(
            token_ids[0].tolist(), grids, session.preserved_end + tail[1], self.config.token_ids["image_pad"]
        )
        length = token_ids.shape[1]
        seen = session.kept_length + tail[0]
        attention = torch.ones(1, 1, length, seen + length, dtype=torch.bool, device=device)
        attention[..., seen:] = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        embeddings = self._embed(token_ids, list(image_features))
        positions = positions.to(device).unsqueeze(1)
        if self._action_runtime is None:
            hidden = self._language_model(embeddings, attention, None, positions, cache=session.cache)
        else:
            hidden = self._action_runtime.forward(
                self._language_model,
                embeddings,
                attention,
                positions,
                session.cache,
                session.replay,
                action_feed,
            )
        tail[0] += length
        tail[1] = end - session.preserved_end
        return self.vlm.lm_head(hidden[0, -1]).float()

    def _end_step(self, session: OraSession, tail: list[int], keep: bool) -> None:
        """Keep the step in the full-attention layers' context, or drop it and give its positions back."""
        if keep:
            session.kept_length += tail[0]
            session.preserved_end += tail[1]
        else:
            for layer in self.full_attention_layers:
                session.cache.layers[layer].crop(-tail[0])

    def _reason(
        self, session: OraSession, logits: Tensor, tail: list[int], first: int
    ) -> tuple[list[int], bool]:
        """Decode a reasoning turn after its first token; returns its tokens and whether it ended the task."""
        token_ids = self.config.token_ids
        text = [first]
        if first == token_ids["task_done"]:
            self._feed(session, [first], tail)
            return text, True
        logits = self._feed(session, [first], tail)
        while True:
            token = sample_token(
                logits, self.allowed_tokens[2], self.config.text_temperature, self.config.text_top_k
            )
            text.append(token)
            if token == token_ids["task_done"]:
                self._feed(session, [token], tail)
                return text, True
            if token == token_ids["im_end"] or len(text) >= self.config.max_text_tokens:
                ending = [token_ids["im_end"]] if token != token_ids["im_end"] else []
                self._feed(session, [token, *ending, token_ids["newline"]], tail)
                return text, False
            logits = self._feed(session, [token], tail)

    def _reasoning_text(self, token_ids: list[int]) -> str:
        """The text of a reasoning turn's tokens, without its opening and stop tokens."""
        stops = {self.config.token_ids[name] for name in ("think", "im_end", "task_done")}
        return self.tokenizer.decode([token for token in token_ids if token not in stops]).strip()

    def _act(self, session: OraSession, opening: Tensor, later: Tensor, image_features: list[Tensor],
             grids: list[tuple[int, int]]) -> Tensor | None:  # fmt: skip
        """Run one policy step of the session: the codec ids of its action chunk, or None once the task is done."""
        config, token_ids = self.config, self.config.token_ids
        tokens_per_chunk = self.action_codec.tokens_per_chunk
        for turn in range(MAX_REASONING_TURNS):
            tail = [0, 0]  # tokens and positions of this step
            instruction = session.new_instruction
            session.new_instruction = False
            prompt = opening if session.opening or instruction else later
            logits = self._feed(session, prompt, tail, image_features, grids)
            if instruction or (session.opening and config.opening_reasoning):
                route = token_ids["think"]
            else:
                allowed = self.allowed_tokens[0 if turn == MAX_REASONING_TURNS - 1 else 1]
                route = sample_token(logits, allowed, session.action_temperature, config.action_top_k)

            if route in (token_ids["think"], token_ids["task_done"]):
                text, done = self._reason(session, logits, tail, route)
                self._end_step(session, tail, keep=True)
                session.opening = False
                session.reasoning.append(self._reasoning_text(text))
                if done and session.last_codes is not None:
                    session.done = True
                    return None
                continue  # nothing to hold before the first chunk: the episode acts first

            codes = [route]
            for _ in range(tokens_per_chunk - 1):
                logits = self._feed(session, [codes[-1]], tail)
                codes.append(
                    sample_token(
                        logits, self.allowed_tokens[0], session.action_temperature, config.action_top_k
                    )
                )
            self._feed(session, [codes[-1], token_ids["im_end"], token_ids["newline"]], tail)
            self._end_step(session, tail, keep=session.opening)
            session.opening = False
            if config.adaptive_action_temperature:
                repeated = codes == session.last_codes
                step = ADAPTIVE_TEMPERATURE_STEP if repeated else -ADAPTIVE_TEMPERATURE_STEP
                session.action_temperature = min(
                    max(session.action_temperature + step, config.action_temperature), 1.0
                )
            session.last_codes = codes
            return torch.tensor(codes, device=logits.device) - token_ids["first_action"]
        raise RuntimeError("Unreachable: the last reasoning turn is made to act.")

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """The next chunk of each environment's conversation, (B, chunk_size, action_dim).

        After the model ends the task, the chunk holds the robot still (`_hold`).
        """
        self.eval()
        opening, later = batch[OBS_LANGUAGE_TOKENS], batch[ORA_STEP_TOKENS]
        opening_mask = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
        later_mask = batch[ORA_STEP_ATTENTION_MASK].bool()
        prompts, prompt_mask = batch[ORA_PROMPT_TOKENS], batch[ORA_PROMPT_ATTENTION_MASK].bool()
        batch_size = len(opening)
        if len(self._sessions) != batch_size:
            self._sessions = [self._new_session() for _ in range(batch_size)]
        cameras = list(self.config.image_features)
        images = [batch[key][b] for b in range(batch_size) for key in cameras]
        features, grids = self._image_features(images)

        chunks = []
        reasoning = []
        for b, session in enumerate(self._sessions):
            before = len(session.reasoning)
            prompt = prompts[b][prompt_mask[b]].tolist()
            if session.prompt is not None and prompt != session.prompt:
                # A new instruction mid-episode, as upstream's operator chat: a user turn with the current
                # observation and the new text, answered with reasoning that stays in context. It can reopen
                # a task the model had ended.
                session.new_instruction, session.done = True, False
            session.prompt = prompt
            codes = None
            if not session.done:
                codes = self._act(
                    session,
                    opening[b][opening_mask[b]],
                    later[b][later_mask[b]],
                    features[b * len(cameras) : (b + 1) * len(cameras)],
                    grids[b * len(cameras) : (b + 1) * len(cameras)],
                )
            if codes is None:
                chunk = self._hold(session.last_row).expand(self.config.chunk_size, -1)
            else:
                chunk = self.action_codec.decode(codes[None])[0]
            session.last_row = chunk[-1]
            chunks.append(chunk)
            reasoning.append("\n".join(session.reasoning[before:]))
        self._new_reasoning = reasoning if any(reasoning) else None
        return torch.stack(chunks).float()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor | PolicyOutput:
        """The next action, from chunks predicted `config.chunk_lag` predictions ahead.

        A chunk predicted from the observation at t starts at t + `action_start_offset`, as the released model
        runs while the previous chunk plays. Synchronously, the chunk played from t was predicted from the
        observation at t - `action_start_offset`; the first observation of an episode predicts the first
        `chunk_lag + 1` chunks. Its relative-action step anchors each chunk on the state it was predicted from.
        `drop_queued_actions` (a new instruction, a text query) drops the chunk being played but keeps the chunks
        predicted ahead, which the robot has committed to as upstream's keep playing.
        """
        self.eval()
        if len(self._action_queue) == 0:
            while len(self._ahead) <= self.config.chunk_lag:
                actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
                self._ahead.append((actions, self._new_reasoning))
            actions, reasoning = self._ahead.popleft()
            self._action_queue.extend(actions.transpose(0, 1))
            if self.config.return_reasoning and reasoning is not None:
                action = self._action_queue.popleft()
                return PolicyOutput(action=action, prediction={"language": {"cot": reasoning}})
        return self._action_queue.popleft()

    def supports_text_generation(self) -> bool:
        return True

    @torch.no_grad()
    def generate_text(self, batch: dict[str, Tensor]) -> str:
        """Answer the rendered query in a reasoning turn opened on the current observation.

        The answer runs in a conversation of its own, so the episode's conversations are unchanged.
        """
        self.eval()
        session = self._new_session()
        prompt = batch[OBS_LANGUAGE_TOKENS]
        if len(prompt) != 1:
            raise ValueError("Ora answers one query at a time.")
        prompt = prompt[0][batch[OBS_LANGUAGE_ATTENTION_MASK][0].bool()]
        features, grids = self._image_features([batch[key][0] for key in self.config.image_features])
        tail = [0, 0]
        logits = self._feed(session, prompt, tail, features, grids)
        text, _ = self._reason(session, logits, tail, self.config.token_ids["think"])
        reasoning, _, content = self._reasoning_text(text).partition(THINK_CLOSE)
        return require_single_text_output([content.strip() or reasoning.strip()], policy_name="Ora")

    # Loading

    def _load_codec_weights(self) -> None:
        folder = codec_folder(self.config.action_codec, self.config.action_codec_revision)
        self.action_codec.load_state_dict(load_file(folder / CODEC_WEIGHTS_NAME), strict=True)

    @classmethod
    def _load_checkpoint(
        cls, model: "OraPolicy", checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> "OraPolicy":
        """Load the checkpoint; its action codec only if it is the policy's codec.

        A checkpoint saved with another codec is a base for a new embodiment, as when fine-tuning the released
        checkpoint with `--policy.action_codec` or loading a LoRA adapter over it: the policy's codec then
        comes from `action_codec`.
        """
        saved_config = checkpoint.files[0].parent / CONFIG_NAME
        saved_codec = (
            json.loads(saved_config.read_text()).get("action_codec_config") if saved_config.exists() else None
        )
        # A codec is identified by its source: the converted release records none, a trained one its folder or repo.
        same_codec = saved_codec is not None and saved_codec == model.config.action_codec_config
        if same_codec and not model._codec_loaded:
            return super()._load_checkpoint(model, checkpoint, map_location, strict)
        if not model._codec_loaded:
            model._load_codec_weights()
            model._codec_loaded = True
        device = resolve_safetensors_device(map_location)
        expected = {key for key in model.state_dict() if not key.startswith("action_codec.")}
        loaded: set[str] = set()
        unexpected_keys: list[str] = []
        for file in checkpoint.files:  # one shard at a time, as the base loader
            shard = {
                key: tensor
                for key, tensor in load_file(str(file), device=device).items()
                if not key.startswith("action_codec.")
            }
            unexpected = model.load_state_dict(shard, strict=False).unexpected_keys
            loaded.update(set(shard) - set(unexpected))
            unexpected_keys += unexpected
            del shard
        missing_keys = sorted(expected - loaded)
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(model).__name__}: "
                f"missing keys {missing_keys}, unexpected keys {unexpected_keys}"
            )
        log_model_loading_keys(missing_keys, unexpected_keys)
        return model
