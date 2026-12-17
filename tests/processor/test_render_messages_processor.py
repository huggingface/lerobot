#!/usr/bin/env python

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot.datasets.recipe import MessageTurn, TrainingRecipe  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.processor.converters import create_transition  # noqa: E402
from lerobot.processor.render_messages_processor import (  # noqa: E402
    RenderTrainingMessagesStep,
    _fallback_low_level_render,
    _select_batch_indices,
)

pytestmark = pytest.mark.dataset


def test_render_messages_step_renders_task_fallback_without_language_columns():
    """No language columns + a task string → low-level task fallback render,
    matching what the policy sees at eval time on unannotated observations."""
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="low_level", target=True),
        ]
    )
    transition = create_transition(action=torch.zeros(1), complementary_data={"task": "do it"})

    out = RenderTrainingMessagesStep(recipe)(transition)
    data = out[TransitionKey.COMPLEMENTARY_DATA]

    assert data["messages_rendered"] == [{"role": "user", "content": "do it"}]
    assert data["message_streams"] == ["low_level"]
    assert data["target_message_indices"] == []
    assert data["task"] == "do it"


def test_render_messages_step_noops_without_language_columns_or_task():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="low_level", target=True),
        ]
    )
    transition = create_transition(complementary_data={})

    assert RenderTrainingMessagesStep(recipe)(transition) == transition


def test_raw_language_remains_authoritative_when_messages_are_already_present():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="low_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="high_level", target=True),
        ]
    )
    transition = create_transition(
        complementary_data={
            "task": "pick the cube",
            "timestamp": 0.0,
            "messages_rendered": [{"role": "user", "content": "stale"}],
            "language_persistent": [
                {
                    "role": "assistant",
                    "content": "reach carefully",
                    "style": "subtask",
                    "timestamp": 0.0,
                }
            ],
            "language_events": [],
        }
    )

    output = RenderTrainingMessagesStep(recipe)(transition)
    data = output[TransitionKey.COMPLEMENTARY_DATA]

    assert data["messages_rendered"] == [
        {"role": "user", "content": "pick the cube"},
        {"role": "assistant", "content": "reach carefully"},
    ]
    assert data["message_streams"] == ["low_level", "high_level"]
    assert data["target_message_indices"] == [1]


def test_render_messages_step_renders_and_drops_raw_language():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="low_level", target=True),
        ]
    )
    transition = create_transition(
        complementary_data={
            "task": "do it",
            "timestamp": torch.tensor(0.0),
            "index": torch.tensor(7),
            "language_persistent": [
                {
                    "role": "assistant",
                    "content": "reach carefully",
                    "style": "subtask",
                    "timestamp": 0.0,
                    "camera": None,
                    "tool_calls": None,
                }
            ],
            "language_events": [],
        }
    )

    out = RenderTrainingMessagesStep(recipe)(transition)
    data = out[TransitionKey.COMPLEMENTARY_DATA]

    assert "language_persistent" not in data
    assert "language_events" not in data
    assert data["messages_rendered"][-1]["content"] == "reach carefully"
    assert data["message_streams"] == ["high_level", "low_level"]
    assert data["target_message_indices"] == [1]


def test_render_messages_step_falls_back_to_low_level_task_when_recipe_misses():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant",
                content="${subtask}",
                stream="high_level",
                target=True,
                if_present="subtask",
            ),
        ]
    )
    transition = create_transition(
        complementary_data={
            "task": "pick the cube",
            "timestamp": torch.tensor(0.0),
            "index": torch.tensor(7),
            "language_persistent": [],
            "language_events": [{"style": "unmatched", "timestamp": 0.0}],
        }
    )

    out = RenderTrainingMessagesStep(recipe)(transition)
    data = out[TransitionKey.COMPLEMENTARY_DATA]

    assert data["messages_rendered"] == [{"role": "user", "content": "pick the cube"}]
    assert data["message_streams"] == ["low_level"]
    assert data["target_message_indices"] == []


def test_render_messages_step_falls_back_per_sample_in_batched_language():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant",
                content="${subtask}",
                stream="high_level",
                target=True,
                if_present="subtask",
            ),
        ]
    )
    transition = create_transition(
        action=torch.arange(4).reshape(2, 2),
        complementary_data={
            "task": ["pick the cube", "open the drawer"],
            "timestamp": torch.tensor([0.0, 1.0]),
            "index": torch.tensor([7, 8]),
            "language_persistent": [[], []],
            "language_events": [
                [{"style": "unmatched", "timestamp": 0.0}],
                [{"style": "unmatched", "timestamp": 1.0}],
            ],
        },
    )

    out = RenderTrainingMessagesStep(recipe)(transition)
    data = out[TransitionKey.COMPLEMENTARY_DATA]

    assert data["messages_rendered"] == [
        [{"role": "user", "content": "pick the cube"}],
        [{"role": "user", "content": "open the drawer"}],
    ]
    assert data["message_streams"] == [["low_level"], ["low_level"]]
    assert data["target_message_indices"] == [[], []]


def test_render_messages_step_rejects_mismatched_non_empty_language_batches():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant",
                content="${subtask}",
                stream="high_level",
                target=True,
                if_present="subtask",
            )
        ]
    )
    transition = create_transition(
        complementary_data={
            "timestamp": torch.tensor([0.0, 1.0, 2.0]),
            "language_persistent": [[], []],
            "language_events": [[{"style": "unmatched"}], [], []],
        }
    )

    with pytest.raises(ValueError, match="must have equal lengths"):
        RenderTrainingMessagesStep(recipe)(transition)


def test_render_messages_step_rejects_an_entirely_unrenderable_batch():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant",
                content="${subtask}",
                stream="high_level",
                target=True,
                if_present="subtask",
            )
        ]
    )
    transition = create_transition(
        complementary_data={
            "task": [None, None],
            "timestamp": torch.tensor([0.0, 1.0]),
            "language_persistent": [[], []],
            "language_events": [
                [{"style": "unmatched", "timestamp": 0.0}],
                [{"style": "unmatched", "timestamp": 1.0}],
            ],
        }
    )

    with pytest.raises(ValueError, match="produced no renderable samples"):
        RenderTrainingMessagesStep(recipe)(transition)


def test_select_batch_indices_slices_numpy_action():
    action = np.arange(6).reshape(3, 2)
    transition = create_transition(action=action)

    selected = _select_batch_indices(transition, [2, 0], batch_size=3)

    np.testing.assert_array_equal(selected[TransitionKey.ACTION], action[[2, 0]])


def test_select_batch_indices_slices_robot_action_dict():
    transition = create_transition(
        action={
            "joints": np.arange(6).reshape(3, 2),
            "gripper": torch.tensor([[0.0], [1.0], [2.0]]),
        }
    )

    selected = _select_batch_indices(transition, [2, 0], batch_size=3)

    np.testing.assert_array_equal(selected[TransitionKey.ACTION]["joints"], np.array([[4, 5], [0, 1]]))
    assert torch.equal(selected[TransitionKey.ACTION]["gripper"], torch.tensor([[2.0], [0.0]]))


@pytest.mark.parametrize("dtype,index", [(torch.bool, 2), (torch.uint8, 256), (torch.bfloat16, 257)])
def test_select_batch_indices_preserves_indices_for_tensor_dtypes(dtype: torch.dtype, index: int) -> None:
    values = torch.zeros(index + 1, 1, dtype=dtype)
    values[index] = 1
    transition = create_transition(complementary_data={"values": values})

    selected = _select_batch_indices(transition, [index, 0], batch_size=len(values))

    torch.testing.assert_close(
        selected[TransitionKey.COMPLEMENTARY_DATA]["values"],
        torch.tensor([[1], [0]], dtype=dtype),
    )


def test_select_batch_indices_rejects_misaligned_list():
    transition = create_transition(complementary_data={"task": ["one", "two"]})

    with pytest.raises(ValueError, match="expected 3 values, got 2"):
        _select_batch_indices(transition, [2, 0], batch_size=3)


def test_fallback_low_level_render_rejects_partially_missing_task_batch():
    with pytest.raises(ValueError, match=r"missing task at indices \[1\]"):
        _fallback_low_level_render(["pick cube", None, "place cube"])


def test_training_renderer_skips_runtime_queries():
    transition = create_transition(complementary_data={"query_kind": "vqa", "query_text": "what?"})
    assert RenderTrainingMessagesStep()(transition) is transition


def test_training_filter_keeps_messages_observations_and_actions_aligned():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant", content="${subtask}", stream="high_level", target=True, if_present="subtask"
            )
        ]
    )
    transition = create_transition(
        observation={"observation.state": torch.tensor([[10.0], [20.0]])},
        action=torch.tensor([[1.0], [2.0]]),
        complementary_data={
            "language_persistent": [
                [],
                [{"role": "assistant", "content": "keep me", "style": "subtask", "timestamp": 0.0}],
            ],
            "timestamp": torch.tensor([0.0, 0.0]),
            "task": [None, None],
        },
    )
    output = RenderTrainingMessagesStep(recipe)(transition)
    torch.testing.assert_close(output[TransitionKey.OBSERVATION]["observation.state"], torch.tensor([[20.0]]))
    torch.testing.assert_close(output[TransitionKey.ACTION], torch.tensor([[2.0]]))
    assert output[TransitionKey.COMPLEMENTARY_DATA]["messages_rendered"] == [
        [{"role": "assistant", "content": "keep me"}]
    ]
    assert output[TransitionKey.COMPLEMENTARY_DATA]["target_message_indices"] == [[0]]
    assert transition[TransitionKey.ACTION].shape[0] == 2


def test_training_filter_keeps_reward_done_and_truncated_aligned() -> None:
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant", content="${subtask}", stream="high_level", target=True, if_present="subtask"
            )
        ]
    )
    transition = create_transition(
        observation={"observation.state": torch.tensor([[10.0], [20.0]])},
        action=torch.tensor([[1.0], [2.0]]),
        reward=torch.tensor([10.0, 20.0]),
        done=torch.tensor([False, True]),
        truncated=torch.tensor([False, False]),
        complementary_data={
            "language_persistent": [
                [],
                [{"role": "assistant", "content": "keep me", "style": "subtask", "timestamp": 0.0}],
            ],
            "timestamp": torch.tensor([0.0, 0.0]),
            "task": [None, None],
        },
    )

    output = RenderTrainingMessagesStep(recipe)(transition)

    torch.testing.assert_close(output[TransitionKey.OBSERVATION]["observation.state"], torch.tensor([[20.0]]))
    torch.testing.assert_close(output[TransitionKey.ACTION], torch.tensor([[2.0]]))
    torch.testing.assert_close(output[TransitionKey.REWARD], torch.tensor([20.0]))
    torch.testing.assert_close(output[TransitionKey.DONE], torch.tensor([True]))
    torch.testing.assert_close(output[TransitionKey.TRUNCATED], torch.tensor([False]))
    assert output[TransitionKey.COMPLEMENTARY_DATA]["messages_rendered"] == [
        [{"role": "assistant", "content": "keep me"}]
    ]


def test_training_filter_keeps_boolean_padding_masks_aligned() -> None:
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(
                role="assistant", content="${subtask}", stream="high_level", target=True, if_present="subtask"
            )
        ]
    )
    padding = torch.tensor([[False, True], [True, True], [False, False]])
    transition = create_transition(
        action=torch.tensor([[1.0], [2.0], [3.0]]),
        complementary_data={
            "pad.time.action": padding,
            "language_persistent": [
                [],
                [],
                [{"role": "assistant", "content": "keep me", "style": "subtask", "timestamp": 0.0}],
            ],
            "timestamp": torch.zeros(3),
            "task": [None, None, None],
        },
    )

    output = RenderTrainingMessagesStep(recipe)(transition)

    torch.testing.assert_close(output[TransitionKey.ACTION], torch.tensor([[3.0]]))
    torch.testing.assert_close(output[TransitionKey.COMPLEMENTARY_DATA]["pad.time.action"], padding[2:3])
    assert output[TransitionKey.COMPLEMENTARY_DATA]["messages_rendered"] == [
        [{"role": "assistant", "content": "keep me"}]
    ]
    assert transition[TransitionKey.COMPLEMENTARY_DATA]["pad.time.action"] is padding


def _task_aug_transition(index: int, rephrasings: list[str]) -> dict:
    return create_transition(
        complementary_data={
            "task": "canonical task",
            "timestamp": 0.0,
            "index": index,
            "language_persistent": [
                {"role": "user", "content": text, "style": "task_aug", "timestamp": 0.0}
                for text in rephrasings
            ]
            + [{"role": "assistant", "content": "reach carefully", "style": "subtask", "timestamp": 0.0}],
            "language_events": [],
        }
    )


def test_training_render_rotates_task_rephrasings_instead_of_pinning_the_dataset_task():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="low_level", target=True),
        ]
    )
    rephrasings = ["tidy the table", "clear the table", "put the table in order"]
    step = RenderTrainingMessagesStep(recipe)

    seen = {
        step(_task_aug_transition(index, rephrasings))[TransitionKey.COMPLEMENTARY_DATA]["messages_rendered"][
            0
        ]["content"]
        for index in range(48)
    }
    canonical = step(_task_aug_transition(0, []))[TransitionKey.COMPLEMENTARY_DATA]["messages_rendered"][0]

    assert seen == set(rephrasings)
    assert canonical["content"] == "canonical task"


def test_batched_training_render_uses_rephrasings_per_sample_and_the_task_otherwise():
    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="low_level", target=True),
        ]
    )
    subtask = {"role": "assistant", "content": "reach carefully", "style": "subtask", "timestamp": 0.0}
    rephrasing = {"role": "user", "content": "clear the table", "style": "task_aug", "timestamp": 0.0}
    transition = create_transition(
        action=torch.zeros(2, 2),
        complementary_data={
            "task": ["tidy the table", "open the drawer"],
            "timestamp": torch.tensor([0.0, 0.0]),
            "index": torch.tensor([3, 4]),
            "language_persistent": [[rephrasing, subtask], [subtask]],
            "language_events": [[], []],
        },
    )

    data = RenderTrainingMessagesStep(recipe)(transition)[TransitionKey.COMPLEMENTARY_DATA]

    assert [messages[0]["content"] for messages in data["messages_rendered"]] == [
        "clear the table",
        "open the drawer",
    ]
