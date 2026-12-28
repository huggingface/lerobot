# Ora

Ora is Amazon FAR's 9B-parameter vision-language-action model, a fine-tune of Qwen3.5-9B with 4,096 action tokens
decoded by a learned FSQ action codec. It runs an episode as one multi-turn conversation and decides at each step
whether to reason in text or to act; routine action steps are evicted from the full-attention cache so the context
stays bounded. See the [Ora guide](https://huggingface.co/docs/lerobot/ora) for inference, codec training and
fine-tuning.

Upstream: [project page](https://ora-omni.github.io), [code](https://github.com/amazon-far/Ora) and
[weights](https://huggingface.co/Amazon-FAR/Ora-BF16), all Apache-2.0.
