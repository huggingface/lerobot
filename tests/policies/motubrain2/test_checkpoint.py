import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.policies.motubrain2 import checkpoint
from lerobot.policies.motubrain2.configuration_motubrain2 import Motubrain2Config
from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
from lerobot.policies.pretrained import PreTrainedPolicy


def test_old_optimizer_positions_match_both_training_entry_points(tiny_bundle):
    policy = Motubrain2Policy.from_pretrained(tiny_bundle)
    named = dict(policy.named_parameters())
    expected_order = [
        "dit.blocks.0.streams.0.qkv.weight",
        "dit.blocks.0.streams.2.projection.weight",
        "dit.blocks.0.streams.0.modulation.1.weight",
        "dit.blocks.0.streams.2.modulation.1.bias",
        "dit.blocks.0.streams.0.up.weight",
        "dit.video_output.scale.1.weight",
        "dit.action_output.scale.1.weight",
        "dit.video_output.output.weight",
        "dit.action_output.output.weight",
    ]
    assert [name for name in named if name in expected_order] == expected_order
    assert list(map(id, policy.get_optim_params())) == list(map(id, policy.parameters()))


def test_load_legacy_dit_and_save_motubrain2_weights(tmp_path):
    source = tmp_path / "legacy"
    source.mkdir()
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_file({"a_embed.0.weight": weight}, source / "model.safetensors")
    policy = Motubrain2Policy.__new__(Motubrain2Policy)
    PreTrainedPolicy.__init__(policy, Motubrain2Config(device="cpu"))
    policy._asset_dir = None
    with torch.device("meta"):
        policy.dit = torch.nn.Module()
        policy.dit.action_input = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))

    policy._load_weights(source)
    output = tmp_path / "current"
    policy.save_pretrained(output)
    saved = load_file(output / "model.safetensors")
    assert set(saved) == {"action_input.0.weight"}
    assert torch.equal(saved["action_input.0.weight"], weight)


def test_finetuned_bundle_uses_current_weights(tmp_path):
    bundle = tmp_path / "initial"
    bundle.mkdir()
    (bundle / "config.yaml").write_text("model: {action_dim: 1}")
    (bundle / "libero_sampler.json").write_text('"euler"')
    policy = Motubrain2Policy.__new__(Motubrain2Policy)
    PreTrainedPolicy.__init__(policy, Motubrain2Config(device="cpu", native_bundle=str(bundle)))
    policy._bundle = bundle
    policy._asset_dir = None
    policy.dit = torch.nn.Linear(2, 1)
    save_file(policy.dit.state_dict(), bundle / "model.safetensors")
    with torch.no_grad():
        policy.dit.weight.add_(1)

    output = tmp_path / "trained"
    policy.save_pretrained(output)
    saved = load_file(output / "model.safetensors")
    assert set(saved) == {"weight", "bias"}
    torch.testing.assert_close(saved["weight"], policy.dit.weight)
    assert not torch.equal(saved["weight"], load_file(bundle / "model.safetensors")["weight"])
    assert json.loads((output / "config.json").read_text())["native_bundle"] is None
    assert policy.config.native_bundle == str(bundle)

    # In-place save must also replace the original checkpoint with trained weights.
    policy.save_pretrained(bundle)
    torch.testing.assert_close(load_file(bundle / "model.safetensors")["weight"], policy.dit.weight)


def test_dcp_config_includes_encoder_assets(tmp_path):
    source = tmp_path / "source"
    assets = source / "assets"
    assets.mkdir(parents=True)
    (assets / "encoder").write_text("encoder fixture")
    (source / "config.yaml").write_text("model: {}")
    (source / "inference.py").write_text("# trusted recipe")
    cfg = Motubrain2Config(device="cpu", native_bundle=str(source))
    cfg._asset_dir = assets

    ordinary = tmp_path / "config-only"
    cfg.save_pretrained(ordinary)
    assert {path.name for path in ordinary.iterdir()} == {"config.json"}
    dcp = tmp_path / "sharded"
    (dcp / "pytorch_model_fsdp_0").mkdir(parents=True)
    cfg.save_pretrained(dcp)
    assert (dcp / "assets" / "encoder").read_text() == "encoder fixture"
    assert not (dcp / "inference.py").exists()
    assert not (dcp / "config.yaml").exists()
    assert not (dcp / "model.safetensors").exists()
    assert json.loads((dcp / "config.json").read_text())["native_bundle"] is None
    assert "_runtime_native_bundle" not in (dcp / "config.json").read_text()


def test_non_main_rank_enters_gather_without_writing(tmp_path, monkeypatch):
    policy = Motubrain2Policy.__new__(Motubrain2Policy)
    gathered = []
    monkeypatch.setattr(checkpoint, "full_model_state_dict", lambda model: gathered.append(model) or {})
    monkeypatch.setattr(checkpoint, "is_main_process", lambda: False)
    checkpoint.save_policy_bundle(policy, tmp_path)
    assert gathered == [policy]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["action_input.0.weight", "a_embed.0.weight"])
def test_convert_dcp_cli_writes_motubrain2_keys(tmp_path, key):
    pytest.importorskip("accelerate")
    import torch.distributed.checkpoint as dcp

    from lerobot.scripts.lerobot_convert_dcp import ConvertDcpConfig, convert_checkpoint

    cfg = Motubrain2Config(device="cpu")
    cfg.save_pretrained(tmp_path)
    sharded = tmp_path / "pytorch_model_fsdp_0"
    weight = torch.arange(6).reshape(2, 3)
    dcp.save({"model": {f"dit.{key}": weight}}, checkpoint_id=sharded)
    output = convert_checkpoint(ConvertDcpConfig(checkpoint_dir=tmp_path, delete_dcp=True))
    saved = load_file(output)
    assert set(saved) == {"action_input.0.weight"}
    torch.testing.assert_close(saved["action_input.0.weight"], weight)
    assert not sharded.exists()
