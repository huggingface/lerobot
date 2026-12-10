"""Human channel ownership and held joints in autonomous rollout."""

from unittest.mock import Mock

import pytest

pytest.importorskip("datasets")
pytestmark = pytest.mark.dataset

from lerobot.processor import make_default_processors  # noqa: E402
from lerobot.rollout.action_composition import ActionComposition  # noqa: E402


def test_human_channels_are_live_and_only_selected_channels_override() -> None:
    teleop = Mock(action_features={"joint.pos": float, "x.vel": float})
    teleop.get_action.side_effect = [{"joint.pos": 3.0, "x.vel": 9.0}, {"joint.pos": 7.0, "x.vel": 8.0}]
    compose = ActionComposition(
        {"joint.pos": float, "x.vel": float},
        ["x.vel"],
        teleop,
        make_default_processors()[0],
        ["joint.pos"],
    )
    assert compose({"x.vel": 0.1}, {}) == {"x.vel": 0.1, "joint.pos": 3.0}
    assert compose({"x.vel": 0.2}, {}) == {"x.vel": 0.2, "joint.pos": 7.0}


def test_uncommanded_joints_latch_and_reset() -> None:
    compose = ActionComposition(
        {"joint.pos": float, "x.vel": float},
        ["x.vel"],
        None,
        make_default_processors()[0],
        [],
    )
    assert compose({"x.vel": 0.1}, {"joint.pos": 3.0})["joint.pos"] == 3.0
    assert compose({"x.vel": 0.2}, {"joint.pos": 2.0})["joint.pos"] == 3.0
    compose.reset()
    assert compose({"x.vel": 0.0}, {"joint.pos": 2.0})["joint.pos"] == 2.0


@pytest.mark.parametrize(
    "human_keys,teleop,match",
    [
        (["typo.pos"], None, "Unknown"),
        (["joint.pos"], None, "require a teleoperator"),
        (["joint.pos"], Mock(action_features={}), "does not provide"),
    ],
)
def test_rejects_invalid_human_ownership(human_keys, teleop, match) -> None:
    with pytest.raises(ValueError, match=match):
        ActionComposition({"joint.pos": float}, [], teleop, make_default_processors()[0], human_keys)


def test_rejects_unowned_velocity_channels() -> None:
    with pytest.raises(ValueError, match="non-position action"):
        ActionComposition({"x.vel": float}, [], None, make_default_processors()[0], [])


def test_missing_human_command_does_not_fall_back_to_stale_action() -> None:
    teleop = Mock(action_features={"joint.pos": float})
    teleop.get_action.return_value = {}
    compose = ActionComposition({"joint.pos": float}, [], teleop, make_default_processors()[0], ["joint.pos"])
    with pytest.raises(KeyError):
        compose({}, {"joint.pos": 3.0})
