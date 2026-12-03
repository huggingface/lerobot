"""Check the LeRobot entry points for Praxis inference optimizations."""

import pytest
import torch

from lerobot.policies.praxis.praxis_core.quantization import loading

from .tiny_model import fake_observation, make_tiny_policy


@pytest.mark.parametrize(
    ("capability", "package", "backend"),
    [
        ((10, 0), "flashinfer", "flashinfer_sm100_contiguous_nvfp4"),
        ((10, 3), "flashinfer", "flashinfer_sm100_contiguous_nvfp4"),
        ((11, 0), "quack", "quack_sm110_grouped_nvfp4"),
        ((12, 0), "flashinfer", "flashinfer_sm120_grouped_nvfp4"),
    ],
)
def test_routed_nvfp4_backend_selection(monkeypatch, capability, package, backend) -> None:
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    assert loading.backend_for_device(device) == backend
    monkeypatch.setattr(loading.importlib.util, "find_spec", lambda name: name != package or None)
    with pytest.raises(ImportError, match=package):
        loading.check_nvfp4_device(device)


@pytest.mark.parametrize("return_prediction", [False, True])
def test_encoder_context_cache_preserves_actions(return_prediction: bool) -> None:
    policy = make_tiny_policy(seed=17, return_prediction=return_prediction)
    obs = fake_observation(0)
    reference = policy.predict_action_chunk(obs)
    policy.reset()
    policy.config.cache_encoder_context = False
    assert torch.equal(reference, policy.predict_action_chunk(obs))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_action_graph_replay_and_lifetime() -> None:
    policy = make_tiny_policy(seed=17, cfg_video_scale=1.0, num_steps=1).to("cuda")
    policy.vae.scale = policy.vae.scale.cuda()
    obs = fake_observation(0)
    reference = policy.predict_action_chunk(obs)
    policy.config.action_cuda_graphs = True
    policy.reset()
    assert torch.equal(policy.predict_action_chunk(obs), reference)
    policy.reset()
    assert torch.equal(policy.predict_action_chunk(obs), reference)
    stats = policy._graph_pools[0].stats()["action_expert"]
    assert stats["captures"] == stats["validated"] == 1
    assert stats["replays"] >= 2
    policy.train()
    assert not policy._graph_pools
