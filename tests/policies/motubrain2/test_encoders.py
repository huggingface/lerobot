"""Encoder and weight-format regressions with local miniature checkpoints."""

import pytest
import torch

from lerobot.policies.motubrain2.convert_vae import _diffusers_key
from lerobot.policies.motubrain2.encoders import Motubrain2Encoders, _WanChannelNorm
from lerobot.policies.motubrain2.geometry import DA3Backbone


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("conv1.weight", "quant_conv.weight"),
        (
            "decoder.upsamples.2.upsamples.3.resample.1.weight",
            "decoder.up_blocks.2.upsampler.resample.1.weight",
        ),
        (
            "encoder.downsamples.3.downsamples.1.residual.3.gamma",
            "encoder.down_blocks.3.resnets.1.norm2.gamma",
        ),
        ("encoder.middle.2.residual.6.bias", "encoder.mid_block.resnets.1.conv2.bias"),
        ("decoder.middle.1.to_qkv.weight", "decoder.mid_block.attentions.0.to_qkv.weight"),
    ],
)
def test_wan_key_mapping(source, expected):
    assert _diffusers_key(source) == expected


def test_wan_channel_normalization_keeps_reference_autocast_precision():
    pytest.importorskip("diffusers")
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    source = WanRMS_norm(7, images=False)
    x = torch.linspace(-1, 1, 84).reshape(1, 7, 2, 2, 3).bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = torch.nn.functional.normalize(x, dim=1) * (7**0.5) * source.gamma
        torch.testing.assert_close(_WanChannelNorm(source)(x), expected, atol=0, rtol=0)


def test_encoders_from_local_bundle(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(18)
    vae_config = {
        "base_dim": 4,
        "decoder_base_dim": 8,
        "z_dim": 48,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 1,
        "temperal_downsample": [False, True, True],
        "latents_mean": [0.25] * 48,
        "latents_std": [0.5] * 48,
        "is_residual": True,
        "in_channels": 12,
        "out_channels": 12,
        "patch_size": 2,
        "scale_factor_temporal": 4,
        "scale_factor_spatial": 16,
    }
    vae = diffusers.AutoencoderKLWan(**vae_config).eval()
    vae.save_pretrained(tmp_path / "wan2.2" / "vae")

    text_dir = tmp_path / "t5_gemma_model_9b"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "pick": 1, "cup": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    hf.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(text_dir)
    module = {
        "vocab_size": 8,
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
    }
    config = hf.T5GemmaConfig(encoder=module, decoder=module | {"is_decoder": True}, vocab_size=8)
    config._attn_implementation = "eager"
    reference = hf.T5GemmaForConditionalGeneration(config).eval()
    reference.save_pretrained(text_dir)

    encoders = Motubrain2Encoders.from_assets(tmp_path, dtype=torch.float32)
    video = torch.rand(2, 3, 5, 32, 48) * 2 - 1
    encoded = encoders.encode_video(video)
    assert encoded.shape == (2, 48, 2, 2, 3)
    with torch.no_grad():
        expected = torch.cat([vae.encode(x[None]).latent_dist.mode() for x in video])
        torch.testing.assert_close(encoded, (expected - 0.25) * 2)
        embeddings = encoders.encode_text(["pick", "pick cup"])
        for result, ids in zip(embeddings, ([1], [1, 2]), strict=True):
            expected_text = reference.model.encoder(input_ids=torch.tensor([ids])).last_hidden_state[0]
            torch.testing.assert_close(result, expected_text)
            assert not result.requires_grad
    reduced = Motubrain2Encoders.from_assets(tmp_path, dtype=torch.bfloat16)
    reference_bf16 = hf.T5GemmaModel.from_pretrained(
        text_dir, dtype=torch.bfloat16, attn_implementation="eager"
    )
    with torch.no_grad():
        expected_text = reference_bf16.encoder(input_ids=torch.tensor([[1, 2]])).last_hidden_state[0]
        torch.testing.assert_close(reduced.encode_text(["pick cup"])[0], expected_text, atol=0, rtol=0)
    for name, buffer in reference_bf16.encoder.rotary_emb.named_buffers():
        assert reduced.text.encoder.rotary_emb.get_buffer(name).dtype == buffer.dtype
    assert encoders.encode_geometry([]) == {}
    with pytest.raises(ValueError, match="1\\+4k"):
        encoders.encode_video(video[:, :, :-1])


@pytest.mark.parametrize("views", (1, 2, 3))
def test_da3_geometry_matches_public_backbone(views):
    """An optional comparison against the published DA3 source on the same weights and normalized pixels."""
    da3 = pytest.importorskip("depth_anything_3.model.dinov2.vision_transformer")
    torch.manual_seed(31)
    ref = da3.DinoVisionTransformer(
        img_size=518,
        patch_size=14,
        embed_dim=64,
        depth=4,
        num_heads=2,
        alt_start=2,
        qknorm_start=2,
        rope_start=2,
        cat_token=False,
    ).eval()
    model = DA3Backbone((4,), dim=64, heads=2, depth=4, alt_start=2, qknorm_start=2, rope_start=2)
    state = {
        key.replace("patch_embed.proj.", "patch_embed.")
        .replace(".ls1.gamma", ".attention_gain")
        .replace(".ls2.gamma", ".mlp_gain"): value
        for key, value in ref.state_dict().items()
    }
    model.load_state_dict(state)
    images = torch.randn(2, views, 3, 28, 42)
    with torch.no_grad():
        result = model.eval()(images)[4]
        outputs, _ = ref.get_intermediate_layers(images, [3])
    torch.testing.assert_close(result, outputs[0][0].flatten(1, 2), rtol=1e-5, atol=2e-6)


def test_da3_geometry_batch_and_camera_order():
    torch.manual_seed(31)
    geometry = DA3Backbone((4,), dim=32, heads=2, depth=4, alt_start=2, qknorm_start=2, rope_start=2)
    geometry.cls_token.data.normal_()
    geometry.camera_token.data.normal_()
    encoders = Motubrain2Encoders(
        torch.nn.Identity(), None, torch.nn.Identity(), geometry, (28, 42), 1, "cpu", torch.float32
    )
    frames = [torch.rand(2, 3, 28 + i, 42) * 2 - 1 for i in range(3)]
    output = encoders.encode_geometry(frames)[4]
    assert output.shape == (2, 18, 32)
    singles = [encoders.encode_geometry([frame[i : i + 1] for frame in frames])[4] for i in range(2)]
    torch.testing.assert_close(output, torch.cat(singles), atol=2e-6, rtol=1e-5)
    reversed_views = encoders.encode_geometry(list(reversed(frames)))[4]
    torch.testing.assert_close(
        output.reshape(2, 3, 6, 32).flip(1), reversed_views.reshape(2, 3, 6, 32), atol=2e-6, rtol=1e-5
    )


def test_encoder_offload_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="encoder_offload requires a CUDA policy device"):
        Motubrain2Encoders.from_assets(tmp_path, device="cpu", encoder_offload=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA encoder offload")
def test_encoder_offload_releases_weights_even_if_the_forward_raises():
    from lerobot.policies.motubrain2.offload import with_cpu_weights

    block = torch.nn.Linear(3, 2).requires_grad_(False)
    block.register_buffer("bias_offset", torch.tensor(1.0))

    def forward(x):
        assert block.weight.is_cuda and block.bias_offset.is_cuda
        return block(x) + block.bias_offset

    run = with_cpu_weights(forward, lambda: torch.device("cuda"), block)
    pinned_weight, pinned_offset = block.weight, block.bias_offset
    expected = block(torch.ones(3)) + pinned_offset
    assert pinned_weight.is_pinned() and pinned_offset.is_pinned()
    with pytest.raises(RuntimeError):
        run(torch.ones(4, device="cuda"))
    assert block.weight is pinned_weight and block.bias_offset is pinned_offset
    torch.testing.assert_close(run(torch.ones(3, device="cuda")).cpu(), expected)
    assert block.weight is pinned_weight and block.bias_offset is pinned_offset
