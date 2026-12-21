## Praxis-1

Praxis-1 is Runway's open-weight World Action Model for robots: a video pre-trained,
chunk-causal video diffusion backbone (a 27B-parameter mixture-of-experts transformer,
about 3B active per token) with an action expert that denoises 24 Cartesian commands at
15 Hz alongside the next 1.6 s of video of the two rig cameras. The released checkpoint
`praxis-1-droid` (224 x 416 camera tiles with an antialiased
resize; 2 Euler steps, flow shift 12.5, video guidance 4.0) drives a single-arm DROID rig (Franka
arm, exterior and wrist camera). `praxis-1-yam` drives two YAM arms with a top camera and two wrist
cameras. `praxis-1-so101` drives an SO-100 / SO-101 follower arm in joint space with one or two
cameras. `praxis-1-base` is the start of a fine-tune for a new single-arm rig.

## Project

Announcement: https://runway.com/news/praxis-1-is-now-available

Weights: https://huggingface.co/collections/runwayml/praxis-1 (`praxis-1-droid-lerobot` and the other converted checkpoints)

Code: https://github.com/runwayml/praxis-1-oss

## Simulation benchmark

The previous LeRobot implementation completed 54 of 56 episodes on Runway's
DROID guard suite with the released DROID checkpoint. That score predates the
migration to Transformers and Diffusers. See `docs/source/praxis.mdx` for the
original measurements and evaluation commands. The EnvHub Space
[`runwayml/praxis-sim`](https://huggingface.co/spaces/runwayml/praxis-sim) runs the suite.

## Fine-tuning

`lerobot-train` fine-tunes the checkpoint with the praxis objective, in full (FSDP, 4 or more
80 GB GPUs) or with LoRA adapters through PEFT (4 GPUs); `lerobot-eval` loads an adapter on top of
the base, and a merge tool folds it into a plain checkpoint. See the Training section of
`docs/source/praxis.mdx`.
