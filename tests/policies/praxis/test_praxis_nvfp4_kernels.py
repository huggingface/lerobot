"""Exercise the native grouped matrix multiply, including idle expert groups."""

import pytest
import torch

from lerobot.policies.praxis.praxis_core.quantization.nvfp4 import pack_routed_experts


def _scaled_fp4(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU emulation of E2M1 values multiplied by their E4M3 block scales."""
    from torchao.prototype.mx_formats.kernels import f32_to_f4_unpacked

    global_scale = values.abs().amax().clamp_min(1e-12).float() * (1 / 2688)
    blocks = values.float().reshape(-1, values.shape[-1] // 16, 16)
    scales = (blocks.abs().amax(-1) * (1 / 6) / global_scale).clamp(2**-6, 448)
    scales = scales.to(torch.float8_e4m3fn).float()
    normalized = (blocks * ((1 / global_scale) / scales)[..., None]).clamp(-6, 6)
    codes = f32_to_f4_unpacked(normalized)
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    decoded = magnitudes[(codes & 7).long()] * torch.where((codes & 8) != 0, -1, 1)
    return (decoded * scales[..., None]).reshape_as(values), global_scale


def _fp4_linear(rows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    data, data_scale = _scaled_fp4(rows)
    weights, weight_scale = _scaled_fp4(weights.T.contiguous())
    output = (data @ weights.T).to(torch.bfloat16).float()
    return (output * (data_scale * weight_scale).to(torch.bfloat16).float()).to(torch.bfloat16)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120 CUDA",
)
def test_sm120_nvfp4_grouped_gemms() -> None:
    pytest.importorskip("flashinfer")
    pytest.importorskip("torchao")

    # Exercise different values and signs across experts, empty groups, and
    # a final partial dispatch chunk.
    gate_up = torch.full((4, 128, 256), 1 / 128, dtype=torch.bfloat16)
    gate_up[1, :, 128:] *= 2
    down = torch.full((4, 128, 128), 1 / 128, dtype=torch.bfloat16)
    down[1] *= -0.5
    bank = pack_routed_experts(gate_up, down).cuda()
    x = torch.linspace(0.125, 0.5, 21, dtype=torch.bfloat16)[:, None].repeat(1, 128)
    top_idx = torch.tensor([[0, 1], [1, 0], [1, 1]]).repeat(7, 1)
    gate = torch.tensor([[0.75, 0.25]], dtype=torch.bfloat16).repeat(21, 1)

    result = bank.routed_forward(x.cuda(), top_idx.cuda(), gate.cuda(), scaling=2.5, chunk_size=8)
    reference = torch.empty_like(x)
    for start in range(0, len(x), 8):
        chunk = slice(start, start + 8)
        routed = torch.zeros_like(x[chunk], dtype=torch.float32).unsqueeze(1).repeat(1, 2, 1)
        for expert in range(len(gate_up)):
            rows, slots = torch.where(top_idx[chunk] == expert)
            if rows.numel() == 0:
                continue
            g, u = _fp4_linear(x[chunk][rows], gate_up[expert]).float().chunk(2, dim=1)
            hidden = (g * g.sigmoid() * u).to(torch.bfloat16)
            routed[rows, slots] = _fp4_linear(hidden, down[expert]).float()
        reference[chunk] = (routed * (gate[chunk].float() * 2.5)[..., None]).sum(1).to(torch.bfloat16)
    torch.testing.assert_close(result.cpu(), reference, atol=0.0002, rtol=0.01)
