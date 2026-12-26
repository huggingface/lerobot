import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from threading import Event

import pytest
import torch
import torchvision
from safetensors import SafetensorError
from safetensors.torch import save_file

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act import modeling_act
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.common.checkpoint import building_on_meta
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.utils import DEVICE


@pytest.fixture
def act_checkpoint():
    device = torch.device(DEVICE)
    if device.type not in ("cpu", "cuda"):
        device = torch.device("cpu")
    config = ACTConfig(
        device=str(device),
        pretrained_backbone_weights=None,
        dim_model=16,
        n_heads=4,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        chunk_size=4,
        n_action_steps=1,
        temporal_ensemble_coeff=0.01,
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            "observation.images.camera": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(8,))},
    )
    original = ACTPolicy(config).eval()
    return config, original


def assert_same_state(actual, expected):
    for actual_tensors, expected_tensors in (
        (dict(actual.named_parameters()), dict(expected.named_parameters())),
        (dict(actual.named_buffers()), dict(expected.named_buffers())),
    ):
        assert actual_tensors.keys() == expected_tensors.keys()
        for name, tensor in actual_tensors.items():
            assert not tensor.is_meta
            assert tensor.requires_grad == expected_tensors[name].requires_grad
            torch.testing.assert_close(tensor, expected_tensors[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("sharded", [False, True])
def test_complete_checkpoint_restores_backbone_and_ensemble(act_checkpoint, tmp_path, monkeypatch, sharded):
    config, original = act_checkpoint
    state = original.state_dict()
    if sharded:
        shards = [{}, {}]
        weight_map = {}
        for index, (name, tensor) in enumerate(state.items()):
            shard = index % 2
            shards[shard][name] = tensor
            weight_map[name] = f"weights-{shard}.safetensors"
        for shard, tensors in enumerate(shards):
            save_file(tensors, tmp_path / f"weights-{shard}.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        # Legacy ACT files include normalization statistics that moved into processors.
        state["normalize_inputs.buffer_observation_state.mean"] = torch.zeros(8)
        save_file(state, tmp_path / "model.safetensors")

    backbone_weights = torchvision.models.resnet18(weights=None).state_dict() if sharded else None
    backbone_loads = []
    position_embedding = modeling_act.create_sinusoidal_pos_embedding

    def build_positions(*args):
        assert sharded, "Complete ACT checkpoints already contain the VAE positional embedding"
        return position_embedding(*args)

    monkeypatch.setattr(modeling_act, "create_sinusoidal_pos_embedding", build_positions)

    def load_backbone(*args, **kwargs):
        assert sharded, "Complete single-file ACT checkpoint loaded ImageNet weights"
        backbone_loads.append(building_on_meta())
        return backbone_weights

    monkeypatch.setattr(torchvision.models.ResNet18_Weights, "get_state_dict", load_backbone)
    config = replace(config, pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
    kwargs = {"strict": True} if sharded else {}
    actual = ACTPolicy.from_pretrained(tmp_path, config=config, local_files_only=True, **kwargs)
    # Sharded checkpoints retain their original loader and streaming semantics.
    assert backbone_loads == ([False] if sharded else [])
    original.to(config.device)
    assert_same_state(actual, original)
    assert not actual.training
    assert actual.config.pretrained_backbone_weights == config.pretrained_backbone_weights
    if not sharded:
        with pytest.raises(RuntimeError, match="normalize_inputs"):
            ACTPolicy.from_pretrained(tmp_path, config=config, local_files_only=True, strict=True)
    for value in (0.0, 0.1):
        batch = {
            key: torch.full((1, *feature.shape), value, device=config.device)
            for key, feature in config.input_features.items()
        }
        torch.testing.assert_close(actual.select_action(batch), original.select_action(batch), rtol=0, atol=0)


@pytest.mark.parametrize("missing", ["model.action_head.bias", "model.vae_encoder_pos_enc"])
def test_partial_checkpoint_keeps_pretrained_backbone(act_checkpoint, tmp_path, monkeypatch, missing):
    config, original = act_checkpoint
    state = original.state_dict()
    state.pop(missing)
    save_file(state, tmp_path / "model.safetensors")

    imagenet = torchvision.models.resnet18(weights=None).state_dict()
    builds = []

    def fake_pretrained_weights(*args, **kwargs):
        builds.append(building_on_meta())
        return imagenet

    class RegularACT(ACTPolicy):
        pass

    monkeypatch.setattr(torchvision.models.ResNet18_Weights, "get_state_dict", fake_pretrained_weights)
    config = replace(config, pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
    torch.manual_seed(101)
    expected = RegularACT.from_pretrained(tmp_path, config=config, local_files_only=True)
    torch.manual_seed(101)
    resolve = ACTPolicy._resolve_weight_files
    calls = []

    def resolve_once(*args, **kwargs):
        calls.append(args)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(ACTPolicy, "_resolve_weight_files", staticmethod(resolve_once))
    actual = ACTPolicy.from_pretrained(tmp_path, config=config, local_files_only=True)
    assert len(calls) == 1
    assert builds == [False, False]
    assert_same_state(actual, expected)


def test_legacy_batchnorm_counter_preserves_load_warning(act_checkpoint, tmp_path, caplog):
    config, original = act_checkpoint
    state = original.state_dict()
    counter = "model.backbone.bn1.num_batches_tracked"
    legacy_normalizer = "normalize_inputs.buffer_observation_state.mean"
    state[counter] = torch.zeros((), dtype=torch.long)
    state[legacy_normalizer] = torch.zeros(8)
    save_file(state, tmp_path / "model.safetensors")

    actual = ACTPolicy.from_pretrained(tmp_path, config=config, local_files_only=True)
    original.to(config.device)
    assert_same_state(actual, original)
    assert counter not in caplog.text
    assert legacy_normalizer in caplog.text


@pytest.mark.parametrize("real_buffer", [False, True])
def test_meta_restore_declines_shared_tensors(act_checkpoint, tmp_path, real_buffer):
    config, _ = act_checkpoint

    class AliasedACT(ACTPolicy):
        _supports_meta_load = True

        def __init__(self, config):
            super().__init__(config)
            if real_buffer:
                self.register_buffer("scale", torch.ones(1, device="cpu"))
                self.register_buffer("alias", self.scale)
            else:
                self.register_buffer("action_bias", self.model.action_head.bias)

    # Keep the normal loader on CPU so a device move cannot itself break the alias.
    config = replace(config, device="cpu")
    original = AliasedACT(config)
    save_file({k: v.clone() for k, v in original.state_dict().items()}, tmp_path / "model.safetensors")
    restored = AliasedACT.from_pretrained(tmp_path, config=config, local_files_only=True)
    if real_buffer:
        assert restored.scale is restored.alias
    else:
        assert restored.action_bias is restored.model.action_head.bias


@pytest.mark.parametrize(
    ("case", "error"),
    [("missing", FileNotFoundError), ("corrupt", SafetensorError), ("shape", RuntimeError)],
)
def test_invalid_checkpoint_fails_before_backbone_load(act_checkpoint, tmp_path, monkeypatch, case, error):
    config, original = act_checkpoint
    checkpoint = tmp_path / "model.safetensors"
    if case == "corrupt":
        checkpoint.write_bytes(b"broken safetensors")
    elif case == "shape":
        state = original.state_dict()
        state["model.action_head.bias"] = state["model.action_head.bias"][:-1]
        save_file(state, checkpoint)

    def unexpected_backbone_load(*args, **kwargs):
        pytest.fail("Invalid ACT checkpoint loaded ImageNet weights")

    monkeypatch.setattr(torchvision.models.ResNet18_Weights, "get_state_dict", unexpected_backbone_load)
    config = replace(config, pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
    with pytest.raises(error):
        ACTPolicy.from_pretrained(tmp_path, config=config, local_files_only=True)


def test_parallel_restore_and_regular_construction_are_isolated(act_checkpoint, tmp_path, monkeypatch):
    config, original = act_checkpoint
    save_file(original.state_dict(), tmp_path / "model.safetensors")
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "model.safetensors").write_bytes(b"broken safetensors")

    constructor = ACTPolicy.__init__
    first_entered, second_entered = Event(), Event()
    release_first, release_second = Event(), Event()

    def build(self, *args, entered=None, release=None, **kwargs):
        if entered is not None:
            assert building_on_meta()
            entered.set()
            assert release.wait(timeout=30)
        constructor(self, *args, **kwargs)
        assert next(self.parameters()).is_meta == building_on_meta()

    def restore(path, entered, release):
        return ACTPolicy.from_pretrained(
            path, config=deepcopy(config), local_files_only=True, entered=entered, release=release
        )

    def initialized_values():
        values = torch.full((8,), -1.0)
        torch.nn.init.uniform_(values, 0, 1)
        return values

    monkeypatch.setattr(ACTPolicy, "__init__", build)
    hooks = torch.nn.modules.module._global_parameter_registration_hooks
    before = dict(hooks)
    with ThreadPoolExecutor(2) as pool:
        # A enters, B enters, A exits, B exits. Global patches can leave a no-op installed.
        try:
            good = pool.submit(restore, tmp_path, first_entered, release_first)
            assert first_entered.wait(timeout=30)
            bad = pool.submit(restore, corrupt, second_entered, release_second)
            assert second_entered.wait(timeout=30)
            regular = ACTPolicy(deepcopy(config))
            during = initialized_values()
            release_first.set()
            assert_same_state(good.result(), original.to(config.device))
        finally:
            release_first.set()
            release_second.set()
        with pytest.raises(SafetensorError):
            bad.result()
    assert (initialized_values() >= 0).all()
    assert (during >= 0).all()
    assert not any(tensor.is_meta for tensor in regular.parameters())
    assert dict(hooks) == before
    assert not building_on_meta()


def test_checkpoint_keyword_reaches_constructor(act_checkpoint, tmp_path):
    config, original = act_checkpoint
    save_file(original.state_dict(), tmp_path / "model.safetensors")

    class CustomACT(ACTPolicy):
        _supports_meta_load = True

        def __init__(self, config, *, checkpoint):
            assert checkpoint == "custom"
            super().__init__(config)

    restored = CustomACT.from_pretrained(tmp_path, config=config, checkpoint="custom", local_files_only=True)
    assert_same_state(restored, original.to(config.device))


@pytest.mark.parametrize("initial_device", [None, "cpu"])
def test_ordinary_restore_uses_device_resolved_by_constructor(act_checkpoint, tmp_path, initial_device):
    class DeviceSelectingPolicy(ACTPolicy):
        def __init__(self, config, **kwargs):
            assert not building_on_meta()
            super().__init__(config, **kwargs)
            config.device = "meta"

        @classmethod
        def _load_as_safetensor(cls, model, model_file, map_location, strict):
            assert map_location == "meta"
            return model

    config, _ = act_checkpoint
    config.device = initial_device
    (tmp_path / "model.safetensors").touch()
    loaded = DeviceSelectingPolicy.from_pretrained(tmp_path, config=config, local_files_only=True)
    assert next(loaded.parameters()).is_meta
