#!/usr/bin/env python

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
import inspect
import json
from copy import deepcopy
from pathlib import Path

import einops
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from packaging import version
from safetensors.torch import load_file

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets import make_dataset
from lerobot.envs.factory import make_env, make_env_config
from lerobot.envs.utils import close_envs, prepare_canonical_observation
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.factory import (
    get_policy_class,
    make_policy,
    make_policy_config,
    make_pre_post_processors,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTHead
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.import_utils import is_package_available
from lerobot.utils.random_utils import seeded_context
from lerobot.utils.utils import cycle
from tests.artifacts.policies.save_policy_to_safetensors import get_policy_stats
from tests.utils import DEVICE, require_cpu, require_env, require_x86_64_kernel

pytestmark = pytest.mark.dataset

# Policies that require optional heavy dependencies to instantiate
_POLICY_REQUIRED_PACKAGES: dict[str, tuple[str, ...]] = {
    "diffusion": ("diffusers",),
}

_ALL_POLICIES = ["act", "diffusion", "tdmpc", "vqbet"]
AVAILABLE_POLICIES = [
    p for p in _ALL_POLICIES if all(is_package_available(pkg) for pkg in _POLICY_REQUIRED_PACKAGES.get(p, ()))
]


@pytest.fixture
def dummy_dataset_metadata(lerobot_dataset_metadata_factory, info_factory, tmp_path):
    # Create only one camera input which is squared to fit all current policy constraints
    # e.g. vqbet and tdmpc works with one camera only, and tdmpc requires it to be squared
    camera_features = {
        f"{OBS_IMAGES}.laptop": {
            "shape": (84, 84, 3),
            "names": ["height", "width", "channels"],
            "info": None,
        },
    }
    motor_features = {
        ACTION: {
            "dtype": "float32",
            "shape": (6,),
            "names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        },
        OBS_STATE: {
            "dtype": "float32",
            "shape": (6,),
            "names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        },
    }
    info = info_factory(
        total_episodes=1,
        total_frames=1,
        total_tasks=1,
        camera_features=camera_features,
        motor_features=motor_features,
    )
    ds_meta = lerobot_dataset_metadata_factory(root=tmp_path / "init", info=info)
    return ds_meta


@pytest.mark.parametrize("policy_name", AVAILABLE_POLICIES)
def test_get_policy_and_config_classes(policy_name: str):
    """Check that the correct policy and config classes are returned."""
    policy_cls = get_policy_class(policy_name)
    policy_cfg = make_policy_config(policy_name)
    assert policy_cls.name == policy_name
    assert issubclass(
        policy_cfg.__class__, inspect.signature(policy_cls.__init__).parameters["config"].annotation
    )


@pytest.mark.parametrize(
    "ds_repo_id,env_name,env_kwargs,policy_name,policy_kwargs",
    [
        # Diffusion denoises 100 times per action by default; 10 runs the same sampling loop.
        ("lerobot/pusht", "pusht", {}, "diffusion", {"num_inference_steps": 10}),
        ("lerobot/pusht", "pusht", {}, "vqbet", {}),
        ("lerobot/pusht", "pusht", {}, "act", {}),
        ("lerobot/aloha_sim_insertion_human", "aloha", {"task": "AlohaInsertion-v0"}, "act", {}),
        (
            "lerobot/aloha_sim_insertion_scripted",
            "aloha",
            {"task": "AlohaInsertion-v0"},
            "act",
            {},
        ),
        (
            "lerobot/aloha_sim_insertion_human",
            "aloha",
            {"task": "AlohaInsertion-v0"},
            "diffusion",
            {"num_inference_steps": 10},
        ),
        (
            "lerobot/aloha_sim_transfer_cube_human",
            "aloha",
            {"task": "AlohaTransferCube-v0"},
            "act",
            {},
        ),
        (
            "lerobot/aloha_sim_transfer_cube_scripted",
            "aloha",
            {"task": "AlohaTransferCube-v0"},
            "act",
            {},
        ),
    ],
)
@require_env
def test_policy(ds_repo_id, env_name, env_kwargs, policy_name, policy_kwargs):
    """
    Tests:
        - Making the policy object.
        - Checking that the policy follows the correct protocol and subclasses nn.Module
            and PyTorchModelHubMixin.
        - Updating the policy.
        - Using the policy to select actions at inference time.
        - Test the action can be applied to the policy

    Note: We test various combinations of policy and dataset. The combinations are by no means exhaustive,
          and for now we add tests as we see fit.
    """
    if policy_name == "vqbet" and DEVICE == "mps":
        pytest.skip("VQBet does not support MPS backend")
    if policy_name == "act" and "aloha" in ds_repo_id and DEVICE == "mps":
        pytest.skip("ACT with aloha has batch mutation issues on MPS")

    train_cfg = TrainPipelineConfig(
        # TODO(rcadene, aliberts): remove dataset download
        dataset=DatasetConfig(repo_id=ds_repo_id, episodes=[0]),
        policy=make_policy_config(policy_name, push_to_hub=False, **policy_kwargs),
        env=make_env_config(env_name, **env_kwargs),
    )
    train_cfg.policy.device = DEVICE
    train_cfg.validate()

    # Check that we can make the policy object.
    dataset = make_dataset(train_cfg)
    preprocessor, _ = make_pre_post_processors(train_cfg.policy, None)
    policy = make_policy(train_cfg.policy, ds_meta=dataset.meta)
    assert isinstance(policy, PreTrainedPolicy)

    # Check that we run select_actions and get the appropriate output.
    envs = make_env(train_cfg.env, n_envs=2)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=0,
        batch_size=2,
        shuffle=True,
        pin_memory=DEVICE != "cpu",
        drop_last=True,
    )
    dl_iter = cycle(dataloader)

    batch = next(dl_iter)

    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            if batch[key].dtype == torch.uint8:
                batch[key] = batch[key].to(dtype=torch.float32) / 255.0
            batch[key] = batch[key].to(DEVICE, non_blocking=True)

    # Test updating the policy (and test that it does not mutate the batch)
    batch_ = deepcopy(batch)
    policy.forward(batch)
    assert set(batch) == set(batch_), "Batch keys are not the same after a forward pass."
    assert all(
        torch.equal(batch[k], batch_[k]) if isinstance(batch[k], torch.Tensor) else batch[k] == batch_[k]
        for k in batch
    ), "Batch values are not the same after a forward pass."

    # reset the policy and environment
    policy.reset()
    # For testing purposes, we only need a single environment instance.
    # So here we unwrap the first suite_name and first task_id to grab
    # the actual env object (SyncVectorEnv) that exposes `.reset()`.
    suite_name = next(iter(envs))
    task_id = next(iter(envs[suite_name]))
    env = envs[suite_name][task_id]
    observation, _ = env.reset(seed=train_cfg.seed)

    # apply transform to normalize the observations
    observation = prepare_canonical_observation(observation)

    # send observation to device/gpu
    observation = {key: observation[key].to(DEVICE, non_blocking=True) for key in observation}

    # get the next action for the environment (also check that the observation batch is not modified)
    observation_ = deepcopy(observation)
    with torch.inference_mode():
        action = policy.select_action(observation).cpu().numpy()
    assert set(observation) == set(observation_), (
        "Observation batch keys are not the same after a forward pass."
    )
    assert all(torch.equal(observation[k], observation_[k]) for k in observation), (
        "Observation batch values are not the same after a forward pass."
    )

    # Test step through policy
    env.step(action)

    close_envs(envs)


# TODO(rcadene, aliberts): This test is quite end-to-end. Move this test in test_optimizer?
def test_act_backbone_lr():
    """
    Test that the ACT policy can be instantiated with a different learning rate for the backbone.
    """

    cfg = TrainPipelineConfig(
        # TODO(rcadene, aliberts): remove dataset download
        dataset=DatasetConfig(repo_id="lerobot/aloha_sim_insertion_scripted", episodes=[0]),
        policy=make_policy_config("act", optimizer_lr=0.01, optimizer_lr_backbone=0.001, push_to_hub=False),
    )
    cfg.policy.device = DEVICE
    cfg.validate()  # Needed for auto-setting some parameters

    assert cfg.policy.optimizer_lr == 0.01
    assert cfg.policy.optimizer_lr_backbone == 0.001

    dataset = make_dataset(cfg)
    preprocessor, _ = make_pre_post_processors(cfg.policy, None)
    policy = make_policy(cfg.policy, ds_meta=dataset.meta)
    optimizer, _ = make_optimizer_and_scheduler(cfg, policy)
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == cfg.policy.optimizer_lr
    assert optimizer.param_groups[1]["lr"] == cfg.policy.optimizer_lr_backbone
    assert len(optimizer.param_groups[0]["params"]) == 133
    assert len(optimizer.param_groups[1]["params"]) == 20


@pytest.mark.parametrize("policy_name", ["act", "groot", "pi0", "pi05", "pi0_fast", "smolvla"])
@pytest.mark.parametrize("fused", [None, True, False])
def test_optimizer_preset_forwards_fused(policy_name: str, fused: bool | None):
    cfg = make_policy_config(policy_name, optimizer_fused=fused, push_to_hub=False)
    assert cfg.get_optimizer_preset().fused is fused


@pytest.mark.parametrize("policy_name", AVAILABLE_POLICIES)
def test_policy_defaults(dummy_dataset_metadata, policy_name: str):
    """Check that the policy can be instantiated with defaults."""
    policy_cls = get_policy_class(policy_name)
    policy_cfg = make_policy_config(policy_name)
    features = dataset_to_policy_features(dummy_dataset_metadata.features)
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {
        key: ft for key, ft in features.items() if key not in policy_cfg.output_features
    }
    policy_cls(policy_cfg)


@pytest.mark.parametrize("policy_name", AVAILABLE_POLICIES)
def test_save_and_load_pretrained(dummy_dataset_metadata, tmp_path, policy_name: str):
    policy_cls = get_policy_class(policy_name)
    policy_cfg = make_policy_config(policy_name)
    features = dataset_to_policy_features(dummy_dataset_metadata.features)
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {
        key: ft for key, ft in features.items() if key not in policy_cfg.output_features
    }
    policy = policy_cls(policy_cfg)
    policy.to(policy_cfg.device)
    save_dir = tmp_path / f"test_save_and_load_pretrained_{policy_cls.__name__}"
    policy.save_pretrained(save_dir)
    loaded_policy = policy_cls.from_pretrained(save_dir, config=policy_cfg)
    torch.testing.assert_close(list(policy.parameters()), list(loaded_policy.parameters()), rtol=0, atol=0)


def test_save_pretrained_single_file_artifact(dummy_dataset_metadata, tmp_path):
    """The distributable checkpoint is one unsharded safetensors file.

    The former `state_dict=` variant of this test died with the #3810 save override: the
    kwarg would now be silently swallowed by HubMixin's **push_to_hub_kwargs.
    """
    policy_cls = get_policy_class("act")
    policy_cfg = make_policy_config("act")
    features = dataset_to_policy_features(dummy_dataset_metadata.features)
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {
        key: ft for key, ft in features.items() if key not in policy_cfg.output_features
    }
    policy = policy_cls(policy_cfg)
    policy.to(policy_cfg.device)

    save_dir = tmp_path / "single_file_artifact"
    policy.save_pretrained(save_dir)

    # A single, unsharded safetensors file (no sharded set + index).
    assert (save_dir / SAFETENSORS_SINGLE_FILE).is_file()
    assert not (save_dir / f"{SAFETENSORS_SINGLE_FILE}.index.json").exists()

    loaded_policy = policy_cls.from_pretrained(save_dir, config=policy_cfg)
    torch.testing.assert_close(list(policy.parameters()), list(loaded_policy.parameters()), rtol=0, atol=0)


def test_save_pretrained_sharded_artifact(dummy_dataset_metadata, tmp_path, monkeypatch):
    """A policy over `_max_shard_size` is written as transformers-style shards and loads back."""
    policy_cls = get_policy_class("act")
    policy_cfg = make_policy_config("act")
    features = dataset_to_policy_features(dummy_dataset_metadata.features)
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {
        key: ft for key, ft in features.items() if key not in policy_cfg.output_features
    }
    policy = policy_cls(policy_cfg)
    policy.to(policy_cfg.device)
    monkeypatch.setattr(policy_cls, "_max_shard_size", "20MB")

    save_dir = tmp_path / "sharded_artifact"
    policy.save_pretrained(save_dir)

    index = save_dir / f"{SAFETENSORS_SINGLE_FILE}.index.json"
    shards = sorted(save_dir.glob("model-*-of-*.safetensors"))
    assert index.is_file() and len(shards) >= 2
    assert not (save_dir / SAFETENSORS_SINGLE_FILE).exists()
    assert sorted(set(json.loads(index.read_text())["weight_map"].values())) == [s.name for s in shards]

    loaded_policy = policy_cls.from_pretrained(save_dir, config=policy_cfg, strict=True)
    torch.testing.assert_close(list(policy.parameters()), list(loaded_policy.parameters()), rtol=0, atol=0)
    for (name, p), (_, q) in zip(
        policy.state_dict().items(), loaded_policy.state_dict().items(), strict=True
    ):
        assert torch.equal(p, q), name


def test_resolve_weight_files_from_hub_falls_back_to_shards(tmp_path, monkeypatch):
    """Without `model.safetensors` on the Hub, the index is fetched and then every shard it lists."""
    from huggingface_hub.errors import EntryNotFoundError

    import lerobot.policies.pretrained as pretrained_module

    repo = tmp_path / "hub_repo"
    repo.mkdir()
    weight_map = {
        "a.weight": "model-00001-of-00002.safetensors",
        "b.weight": "model-00002-of-00002.safetensors",
    }
    (repo / f"{SAFETENSORS_SINGLE_FILE}.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for name in set(weight_map.values()):
        (repo / name).write_bytes(b"")
    downloaded: list[str] = []

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        downloaded.append(filename)
        if not (repo / filename).is_file():
            raise EntryNotFoundError(f"{filename} not found")
        return str(repo / filename)

    monkeypatch.setattr(pretrained_module, "hf_hub_download", fake_hf_hub_download)
    files = PreTrainedPolicy._resolve_weight_files("org/repo", revision=None)
    assert [f.name for f in files] == sorted(set(weight_map.values()))
    assert downloaded[:2] == [SAFETENSORS_SINGLE_FILE, f"{SAFETENSORS_SINGLE_FILE}.index.json"]

    (repo / f"{SAFETENSORS_SINGLE_FILE}.index.json").unlink()
    with pytest.raises(FileNotFoundError, match="Neither"):
        PreTrainedPolicy._resolve_weight_files("org/repo", revision=None)


def test_resolve_weight_files_propagates_hub_http_errors(monkeypatch):
    """A 401, a gated repo, or another Hub failure propagates as that error."""
    import httpx
    from huggingface_hub.errors import HfHubHTTPError

    import lerobot.policies.pretrained as pretrained_module

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        request = httpx.Request("GET", "https://huggingface.co")
        raise HfHubHTTPError("unauthorized", response=httpx.Response(401, request=request))

    monkeypatch.setattr(pretrained_module, "hf_hub_download", fake_hf_hub_download)
    with pytest.raises(HfHubHTTPError):
        PreTrainedPolicy._resolve_weight_files("org/repo", revision=None)


def _sharded_act(dummy_dataset_metadata, tmp_path, monkeypatch, name="hooked_shards"):
    """Save a small ACT policy as several shards; return (policy class, config, policy, save dir, shard names)."""
    policy_cls = get_policy_class("act")
    policy_cfg = make_policy_config("act")
    features = dataset_to_policy_features(dummy_dataset_metadata.features)
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {
        key: ft for key, ft in features.items() if key not in policy_cfg.output_features
    }
    policy = policy_cls(policy_cfg)
    policy.to(policy_cfg.device)
    monkeypatch.setattr(policy_cls, "_max_shard_size", "20MB")
    save_dir = tmp_path / name
    policy.save_pretrained(save_dir)
    shards = sorted(p.name for p in save_dir.glob("model-*-of-*.safetensors"))
    assert len(shards) >= 2
    return policy_cls, policy_cfg, policy, save_dir, shards


def test_sharded_load_gives_the_policy_hook_the_whole_checkpoint_once(
    dummy_dataset_metadata, tmp_path, monkeypatch
):
    """The checkpoint hook sees every shard once, with the caller's strictness."""

    policy_cls, policy_cfg, policy, save_dir, _shards = _sharded_act(
        dummy_dataset_metadata, tmp_path, monkeypatch
    )
    seen: list[tuple[set[str], bool]] = []

    class HookedPolicy(policy_cls):
        @classmethod
        def _load_checkpoint(cls, model, checkpoint, map_location, strict):
            seen.append((checkpoint.keys(), strict))
            assert len(checkpoint.files) > 1
            assert all(file.parent == save_dir for file in checkpoint.files)
            return super()._load_checkpoint(model, checkpoint, map_location, strict)

    loaded = HookedPolicy.from_pretrained(save_dir, config=policy_cfg, strict=True)
    assert len(seen) == 1 and seen[0][1] is True and seen[0][0] == set(policy.state_dict())
    torch.testing.assert_close(list(policy.parameters()), list(loaded.parameters()), rtol=0, atol=0)


def test_sharded_load_keeps_the_hook_strictness_for_shape_mismatches(
    dummy_dataset_metadata, tmp_path, monkeypatch
):
    """A shape-aware hook (FastWAM) sees the mismatched tensor of a shard: skipped with strict=False, an error with strict=True."""
    from safetensors.torch import load_file, save_file

    policy_cls, policy_cfg, policy, save_dir, shards = _sharded_act(
        dummy_dataset_metadata, tmp_path, monkeypatch
    )
    # Give one tensor of the first shard another shape (another embodiment's head).
    first = save_dir / shards[0]
    tensors = load_file(str(first))
    key = next(k for k, v in tensors.items() if v.ndim >= 1 and v.numel() > 1)
    tensors[key] = torch.zeros(tuple(s + 1 for s in tensors[key].shape), dtype=tensors[key].dtype)
    save_file(tensors, str(first), metadata={"format": "pt"})
    skipped: list[str] = []

    class ShapeAwarePolicy(policy_cls):
        @classmethod
        def _load_checkpoint(cls, model, checkpoint, map_location, strict):
            expected = model.state_dict()
            state = {}
            for name, tensor in checkpoint.tensors():
                if name in expected and tuple(expected[name].shape) != tuple(tensor.shape):
                    if strict:
                        raise RuntimeError(f"shape mismatch in {name}")
                    skipped.append(name)
                    continue
                state[name] = tensor
            model.load_state_dict(state, strict=False)
            return model

    loaded = ShapeAwarePolicy.from_pretrained(save_dir, config=policy_cfg, strict=False)
    assert skipped == [key]
    fresh = dict(ShapeAwarePolicy(policy_cfg).state_dict())
    assert loaded.state_dict()[key].shape == fresh[key].shape  # left at its initialized shape
    other = next(k for k in tensors if k != key)
    torch.testing.assert_close(loaded.state_dict()[other].cpu(), tensors[other], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ShapeAwarePolicy.from_pretrained(save_dir, config=policy_cfg, strict=True)


def test_sharded_load_satisfies_a_hook_that_checks_completeness(
    dummy_dataset_metadata, tmp_path, monkeypatch
):
    """A hook that requires every weight in the file it reads (Flux3) works on a sharded checkpoint."""

    policy_cls, policy_cfg, policy, save_dir, _shards = _sharded_act(
        dummy_dataset_metadata, tmp_path, monkeypatch
    )

    class CompletePolicy(policy_cls):
        @classmethod
        def _load_checkpoint(cls, model, checkpoint, map_location, strict):
            missing = set(model.state_dict()) - checkpoint.keys()
            if missing:
                raise RuntimeError(f"incomplete checkpoint: {sorted(missing)[:3]}")
            return super()._load_checkpoint(model, checkpoint, map_location, strict)

    loaded = CompletePolicy.from_pretrained(save_dir, config=policy_cfg, strict=False)
    torch.testing.assert_close(list(policy.parameters()), list(loaded.parameters()), rtol=0, atol=0)


def test_sharded_load_without_a_hook_streams_the_shards(dummy_dataset_metadata, tmp_path, monkeypatch):
    """The default loader reads the shards one by one and checks the keys over the union."""
    policy_cls, policy_cfg, policy, save_dir, shards = _sharded_act(
        dummy_dataset_metadata, tmp_path, monkeypatch
    )
    loaded = policy_cls.from_pretrained(save_dir, config=policy_cfg, strict=True)
    torch.testing.assert_close(list(policy.parameters()), list(loaded.parameters()), rtol=0, atol=0)
    # A key missing from every shard is an error under strict=True and a log line otherwise.
    (save_dir / shards[-1]).unlink()
    index = json.loads((save_dir / "model.safetensors.index.json").read_text())
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if v != shards[-1]}
    (save_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(RuntimeError, match="missing keys"):
        policy_cls.from_pretrained(save_dir, config=policy_cfg, strict=True)
    policy_cls.from_pretrained(save_dir, config=policy_cfg, strict=False)


@pytest.mark.parametrize("multikey", [True, False])
def test_multikey_construction(multikey: bool):
    """
    Asserts that multiple keys with type State/Action are correctly processed by the policy constructor,
    preventing erroneous creation of the policy object.
    """
    input_features = {
        OBS_STATE: PolicyFeature(
            type=FeatureType.STATE,
            shape=(10,),
        ),
    }
    output_features = {
        ACTION: PolicyFeature(
            type=FeatureType.ACTION,
            shape=(5,),
        ),
    }

    if multikey:
        """Simulates the complete state/action is constructed from more granular multiple
        keys, of the same type as the overall state/action"""
        input_features = {}
        input_features[f"{OBS_STATE}.subset1"] = PolicyFeature(type=FeatureType.STATE, shape=(5,))
        input_features[f"{OBS_STATE}.subset2"] = PolicyFeature(type=FeatureType.STATE, shape=(5,))
        input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(10,))

        output_features = {}
        output_features["action.first_three_motors"] = PolicyFeature(type=FeatureType.ACTION, shape=(3,))
        output_features["action.last_two_motors"] = PolicyFeature(type=FeatureType.ACTION, shape=(2,))
        output_features[ACTION] = PolicyFeature(
            type=FeatureType.ACTION,
            shape=(5,),
        )

    config = ACTConfig(input_features=input_features, output_features=output_features)

    state_condition = config.robot_state_feature == input_features[OBS_STATE]
    action_condition = config.action_feature == output_features[ACTION]

    assert state_condition, (
        f"Discrepancy detected. Robot state feature is {config.robot_state_feature} but policy expects {input_features[OBS_STATE]}"
    )
    assert action_condition, (
        f"Discrepancy detected. Action feature is {config.action_feature} but policy expects {output_features[ACTION]}"
    )


@pytest.mark.parametrize(
    "ds_repo_id, policy_name, policy_kwargs, file_name_extra",
    [
        # TODO(alexander-soare): `policy.use_mpc=false` was previously the default in the config yaml but it
        # was changed to true. For some reason, tests would pass locally, but not in CI. So here we override
        # to test with `policy.use_mpc=false`.
        # TODO(rcadene): the diffusion model was normalizing the image in mean=0.5 std=0.5 which is a hack supposed to
        # to normalize the image at all. In our current codebase we dont normalize at all. But there is still a minor difference
        # that fails the test. However, by testing to normalize the image with 0.5 0.5 in the current codebase, the test pass.
        # Thus, we deactivate this test for now.
        pytest.param(
            "lerobot/pusht",
            "diffusion",
            {
                "n_action_steps": 8,
                "num_inference_steps": 10,
                "down_dims": [128, 256, 512],
            },
            "",
            marks=pytest.mark.skipif(not is_package_available("diffusers"), reason="diffusers not installed"),
        ),
        ("lerobot/aloha_sim_insertion_human", "act", {"n_action_steps": 10}, ""),
    ],
)
# As artifacts have been generated on an x86_64 kernel, this test won't
# pass if it's run on another platform due to floating point errors
@require_x86_64_kernel
@require_cpu
def test_backward_compatibility(ds_repo_id: str, policy_name: str, policy_kwargs: dict, file_name_extra: str):
    """
    NOTE: If this test does not pass, and you have intentionally changed something in the policy:
        1. Inspect the differences in policy outputs and make sure you can account for them. Your PR should
           include a report on what changed and how that affected the outputs.
        2. Go to the `if __name__ == "__main__"` block of `tests/scripts/save_policy_to_safetensors.py` and
           add the policies you want to update the test artifacts for.
        3. Run `python tests/scripts/save_policy_to_safetensors.py`. The test artifact
           should be updated.
        4. Check that this test now passes.
        5. Remember to restore `tests/scripts/save_policy_to_safetensors.py` to its original state.
        6. Remember to stage and commit the resulting changes to `tests/artifacts`.

    NOTE: If the test does not pass, and you don't change the policy, it is likely that the test artifact
    is out of date. For example, some PyTorch versions have different randomness, see this PR:
    https://github.com/huggingface/lerobot/pull/1127.
    NOTE: If the test don't pass and you don't change the policy, and note the dependencies version,
    and you changed your processor, you might have to update the test artifact.

    """

    # NOTE: ACT policy has different randomness, after PyTorch 2.7.0
    if policy_name == "act" and version.parse(torch.__version__) < version.parse("2.7.0"):
        pytest.skip(f"Skipping act policy test with PyTorch {torch.__version__}. Requires PyTorch >= 2.7.0")

    ds_name = ds_repo_id.split("/")[-1]
    artifact_dir = Path("tests/artifacts/policies") / f"{ds_name}_{policy_name}_{file_name_extra}"
    saved_output_dict = load_file(artifact_dir / "output_dict.safetensors")
    saved_grad_stats = load_file(artifact_dir / "grad_stats.safetensors")
    saved_param_stats = load_file(artifact_dir / "param_stats.safetensors")
    saved_actions = load_file(artifact_dir / "actions.safetensors")

    output_dict, grad_stats, param_stats, actions = get_policy_stats(ds_repo_id, policy_name, policy_kwargs)

    for key in saved_output_dict:
        torch.testing.assert_close(output_dict[key], saved_output_dict[key])
    for key in saved_grad_stats:
        torch.testing.assert_close(grad_stats[key], saved_grad_stats[key])
    for key in saved_param_stats:
        torch.testing.assert_close(param_stats[key], saved_param_stats[key])
    for key in saved_actions:
        rtol, atol = (2e-3, 5e-6) if policy_name == "diffusion" else (None, None)  # HACK
        torch.testing.assert_close(actions[key], saved_actions[key], rtol=rtol, atol=atol)


def test_act_ignores_padded_actions():
    """Padded actions reach neither the VAE encoder (its attention mask) nor the loss."""
    chunk_size, action_dim = 10, 2
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_vae_encoder_layers=2,
        latent_dim=8,
        device="cpu",
    )
    policy = ACTPolicy(config)
    policy.train()
    action_is_pad = torch.zeros(2, chunk_size, dtype=torch.bool)
    action_is_pad[:, 6:] = True
    batch = {
        OBS_STATE: torch.randn(2, 4),
        OBS_ENV_STATE: torch.randn(2, 4),
        ACTION: torch.randn(2, chunk_size, action_dim),
        "pad.time.action": action_is_pad,
    }

    def loss_of(actions):
        torch.manual_seed(0)  # same dropout and latent noise for every call
        return policy.forward({**batch, ACTION: actions})

    loss, loss_dict = loss_of(batch[ACTION])
    padded_changed = batch[ACTION].clone()
    padded_changed[action_is_pad] = 1e3
    padded_loss, padded_loss_dict = loss_of(padded_changed)
    torch.testing.assert_close(padded_loss, loss)
    assert padded_loss_dict == loss_dict

    valid_changed = batch[ACTION].clone()
    valid_changed[:, 0] += 1.0
    valid_loss, valid_loss_dict = loss_of(valid_changed)
    assert valid_loss_dict["kld_loss"] != loss_dict["kld_loss"]
    assert valid_loss_dict["l1_loss"] != loss_dict["l1_loss"]


def test_act_inference_in_bfloat16():
    """The zero latent used at inference follows the weights' dtype, so a cast model predicts chunks."""
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=10,
        n_action_steps=10,
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=8,
        device="cpu",
    )
    policy = ACTPolicy(config).eval()
    batch = {OBS_STATE: torch.randn(2, 4), OBS_ENV_STATE: torch.randn(2, 4)}
    expected = policy.predict_action_chunk(batch)

    policy.to(torch.bfloat16)
    actions = policy.predict_action_chunk({k: v.to(torch.bfloat16) for k, v in batch.items()})
    assert actions.dtype == torch.bfloat16
    torch.testing.assert_close(actions.float(), expected, atol=0.1, rtol=0.1)


def test_act_temporal_ensembler():
    """Check that the online method in ACTTemporalEnsembler matches a simple offline calculation."""
    temporal_ensemble_coeff = 0.01
    chunk_size = 100
    episode_length = 101
    ensembler = ACTTemporalEnsembler(temporal_ensemble_coeff, chunk_size)
    # An batch of arbitrary sequences of 1D actions we wish to compute the average over. We'll keep the
    # "action space" in [-1, 1]. Apart from that, there is no real reason for the numbers chosen.
    with seeded_context(0):
        # Dimension is (batch, episode_length, chunk_size, action_dim(=1))
        # Stepping through the episode_length dim is like running inference at each rollout step and getting
        # a different action chunk.
        batch_seq = torch.stack(
            [
                torch.rand(episode_length, chunk_size) * 0.05 - 0.6,
                torch.rand(episode_length, chunk_size) * 0.02 - 0.01,
                torch.rand(episode_length, chunk_size) * 0.2 + 0.3,
            ],
            dim=0,
        ).unsqueeze(-1)  # unsqueeze for action dim
    batch_size = batch_seq.shape[0]
    # Exponential weighting (normalized). Unsqueeze once to match the position of the `episode_length`
    # dimension of `batch_seq`.
    weights = torch.exp(-temporal_ensemble_coeff * torch.arange(chunk_size)).unsqueeze(-1)

    # Simulate stepping through a rollout and computing a batch of actions with model on each step.
    for i in range(episode_length):
        # Mock a batch of actions.
        actions = torch.zeros(size=(batch_size, chunk_size, 1)) + batch_seq[:, i]
        online_avg = ensembler.update(actions)
        # Simple offline calculation: avg = Σ(aᵢ*wᵢ) / Σ(wᵢ).
        # Note: The complicated bit here is the slicing. Think about the (episode_length, chunk_size) grid.
        # What we want to do is take diagonal slices across it starting from the left.
        #  eg: chunk_size=4, episode_length=6
        #  ┌───────┐
        #  │0 1 2 3│
        #  │1 2 3 4│
        #  │2 3 4 5│
        #  │3 4 5 6│
        #  │4 5 6 7│
        #  │5 6 7 8│
        #  └───────┘
        chunk_indices = torch.arange(min(i, chunk_size - 1), -1, -1)
        episode_step_indices = torch.arange(i + 1)[-len(chunk_indices) :]
        seq_slice = batch_seq[:, episode_step_indices, chunk_indices]
        offline_avg = (
            einops.reduce(seq_slice * weights[: i + 1], "b s 1 -> b 1", "sum") / weights[: i + 1].sum()
        )
        # Sanity check. The average should be between the extrema.
        assert torch.all(einops.reduce(seq_slice, "b s 1 -> b 1", "min") <= offline_avg)
        assert torch.all(offline_avg <= einops.reduce(seq_slice, "b s 1 -> b 1", "max"))
        # Selected atol=1e-4 keeping in mind actions in [-1, 1] and excepting 0.01% error.
        torch.testing.assert_close(online_avg, offline_avg, rtol=1e-4, atol=1e-4)


def test_vqbet_discretize_keeps_buffers_on_device():
    """Regression test: VQBeTHead.discretize() must not move registered buffers off the model device.

    Previously, `self.vqvae_model.discretized = torch.tensor(True)` replaced the
    registered buffer with a new CPU tensor, causing DDP to crash with:
        RuntimeError: No backend type associated with device type cpu
    The fix uses `.fill_(True)` to update in-place, preserving device placement.
    """
    config = VQBeTConfig()
    config.input_features = {
        OBS_IMAGES: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    }
    config.output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
    }
    # Tiny sizes for fast CPU/GPU execution.
    config.n_vqvae_training_steps = 3
    config.vqvae_n_embed = 8
    config.vqvae_embedding_dim = 32
    config.vqvae_enc_hidden_dim = 32
    config.action_chunk_size = 2
    config.crop_shape = (84, 84)

    head = VQBeTHead(config).to(DEVICE)
    vqvae = head.vqvae_model

    dummy_actions = torch.randn(4, config.action_chunk_size, config.action_feature.shape[0], device=DEVICE)
    n_steps = config.n_vqvae_training_steps
    for _ in range(n_steps):
        head.discretize(n_steps, dummy_actions)

    assert vqvae.discretized.device.type == torch.device(DEVICE).type, (
        "vqvae_model.discretized was moved off the model device after discretize(). "
        "Use .fill_(True) instead of = torch.tensor(True) to keep the buffer on device."
    )
    assert vqvae.vq_layer.freeze_codebook.device.type == torch.device(DEVICE).type, (
        "vq_layer.freeze_codebook was moved off the model device after discretize(). "
        "Use .fill_(True) instead of = torch.tensor(True) to keep the buffer on device."
    )


def test_act_validate_features_state_only():
    """Verify that ACTConfig accepts state-only input configurations (#4921)."""
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
    )
    # Must not raise ValueError
    config.validate_features()


def test_act_validate_features_missing_all_raises():
    """Verify that ACTConfig raises ValueError when none of visual, env state, or robot state are provided."""
    config = ACTConfig(
        input_features={},
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
    )
    with pytest.raises(
        ValueError,
        match="You must provide at least one image, environment state, or robot state among the inputs.",
    ):
        config.validate_features()


def test_act_policy_state_only_forward_and_select_action():
    """Verify that ACTPolicy forward pass and select_action run on state-only batches without KeyError (#4921)."""
    from lerobot.policies.act.modeling_act import ACTPolicy

    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
        dim_model=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=10,
        n_action_steps=10,
    )
    policy = ACTPolicy(config).to(DEVICE)
    batch_size = 2
    batch = {
        OBS_STATE: torch.randn(batch_size, 6, device=DEVICE),
        ACTION: torch.randn(batch_size, 10, 2, device=DEVICE),
        "action_is_pad": torch.zeros(batch_size, 10, dtype=torch.bool, device=DEVICE),
    }

    # Training forward pass
    loss, _ = policy.forward(batch)
    assert loss is not None and torch.isfinite(loss)

    # Evaluation select_action
    policy.eval()
    policy.reset()
    action = policy.select_action(batch)
    assert action.shape == (batch_size, 2)


@pytest.mark.parametrize("use_vae", [False, True])
def test_act_state_only_observation_deployment_and_gradients(use_vae):
    from lerobot.policies.act.modeling_act import ACTPolicy

    torch.manual_seed(0)
    config = ACTConfig(
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        dim_model=32,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        chunk_size=3,
        n_action_steps=2,
        dropout=0.0,
        use_vae=use_vae,
        device="cpu",
    )
    policy = ACTPolicy(config)
    state = torch.randn(2, 6)
    loss, _ = policy(
        {OBS_STATE: state, ACTION: torch.randn(2, 3, 2), "action_is_pad": torch.zeros(2, 3, dtype=torch.bool)}
    )
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(torch.count_nonzero(g) for g in grads)
    policy.eval()
    policy.reset()
    # Deployment has observations only: no ground-truth action or padding mask.
    with torch.no_grad():
        chunk = policy.predict_action_chunk({OBS_STATE: state})
        outputs = [policy.select_action({OBS_STATE: state}) for _ in range(5)]
    assert chunk.shape == (2, 3, 2)
    for i, output in enumerate(outputs):
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, chunk[:, i % 2])
    policy.reset()
    torch.testing.assert_close(policy.select_action({OBS_STATE: state}), chunk[:, 0])
