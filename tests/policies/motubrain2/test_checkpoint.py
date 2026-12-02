import json

import torch
from safetensors.torch import load_file, save_file

from lerobot.policies.motubrain2.configuration_motubrain2 import Motubrain2Config
from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
from lerobot.policies.pretrained import PreTrainedPolicy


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


def test_resaved_bundle_uses_current_weights(tmp_path):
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

    output = tmp_path / "exported"
    policy.save_pretrained(output)
    saved = load_file(output / "model.safetensors")
    assert set(saved) == {"weight", "bias"}
    torch.testing.assert_close(saved["weight"], policy.dit.weight)
    assert not torch.equal(saved["weight"], load_file(bundle / "model.safetensors")["weight"])
    assert json.loads((output / "config.json").read_text())["native_bundle"] is None
    assert policy.config.native_bundle == str(bundle)

    # In-place save must also replace the original checkpoint with the current weights.
    policy.save_pretrained(bundle)
    torch.testing.assert_close(load_file(bundle / "model.safetensors")["weight"], policy.dit.weight)
