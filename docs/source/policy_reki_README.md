## REKI: Registering Knowledge in VLAs

REKI is a 2.2B-parameter Vision-Language-Action (VLA) model from Kyutai that pairs a
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) vision-language backbone with a 0.2B
flow-matching Diffusion Transformer (DiT) action expert equipped with **register memory**: 32
learnable register tokens per frame whose keys and values persist across consecutive action chunks,
carrying multi-second episode history at inference without re-encoding past video frames through the
VLM.

- **Paper:** [REKI: Registering Knowledge in VLAs](https://arxiv.org/abs/2610.22178)
- **Original repository:** https://github.com/kyutai-labs/reki
- **Released weights:** [`lerobot/reki-2b`](https://huggingface.co/lerobot/reki-2b) (pretrained base),
  [`lerobot/reki-2b-libero`](https://huggingface.co/lerobot/reki-2b-libero),
  [`lerobot/reki-2b-robotwin-clean`](https://huggingface.co/lerobot/reki-2b-robotwin-clean),
  [`lerobot/reki-2b-robotwin-cleanrand`](https://huggingface.co/lerobot/reki-2b-robotwin-cleanrand),
  [`lerobot/reki-2b-robocasa365`](https://huggingface.co/lerobot/reki-2b-robocasa365) (converted from [`kyutai/reki-2b*`](https://huggingface.co/kyutai))

See the [REKI documentation](https://huggingface.co/docs/lerobot/reki) (`docs/source/reki.mdx`) for installation, fine-tuning with `lerobot-train`, and
evaluation/deployment with `lerobot-eval` and `lerobot-rollout`.

## Citation

```bibtex
@inproceedings{marrie2027reki,
  title     = {{REKI}: Registering Knowledge in {VLAs}},
  author    = {Marrie, Juliette and Pacaud, Paul and Ramanana Rahary, Adrien and Chen, Shizhe and B{\"o}hle, Moritz},
  booktitle = {Proceedings of the International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
