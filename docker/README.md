# Docker

This directory contains Dockerfiles for running LeRobot in containerized environments. Both images are published to the Hugging Face container registry as [`cr.hf.co/lerobot/lerobot-images`](https://huggingface.co/containers/lerobot/lerobot-images), with the full environment pre-baked — no dependency setup required.

## Pre-built Images

```bash
# CPU-only image (based on Dockerfile.user)
docker pull cr.hf.co/lerobot/lerobot-images:latest-cpu

# GPU image with CUDA support (based on Dockerfile.internal)
docker pull cr.hf.co/lerobot/lerobot-images:latest-gpu
```

Both are built from `main` every night.

## Quick Start

The fastest way to start training is to pull the GPU image and run `lerobot-train` directly. This is the same environment used for all of our CI, so it is a well-tested, batteries-included setup.

```bash
docker run -it --rm --gpus all --shm-size 16gb cr.hf.co/lerobot/lerobot-images:latest-gpu

# inside the container:
lerobot-train --policy.type=act --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human
```

## Dockerfiles

### `Dockerfile.user` (CPU)

A lightweight image based on `python:3.12-slim`. Includes all Python dependencies and system libraries but does not include CUDA — there is no GPU support. Useful for exploring the codebase, running scripts, or working with robots, but not practical for training.

### `Dockerfile.internal` (GPU)

A CUDA-enabled image based on `nvidia/cuda`. This is the image for training — mostly used for internal interactions with the GPU cluster. Its PyTorch is a CUDA 13 build, so the host needs an NVIDIA driver of 580.65 or newer; remote training jobs (`--job.target`) use this image by default.

### `Dockerfile.rocm` (AMD GPU)

An image for AMD Instinct accelerators, based on a ROCm PyTorch image (`rocm/primus` by default, override with `--build-arg BASE_IMAGE=...`). The base image owns the PyTorch install: LeRobot's `torch`, `torchvision` and `numpy` bounds may differ from what a ROCm image ships, and a normal install takes torch from PyPI, whose Linux wheels are CUDA builds, so installing normally would swap in CUDA wheels and leave the GPUs unusable. Those packages are therefore pinned with `uv pip install --override`, the same approach the `robomme_native` stage of `Dockerfile.sim` uses for its own irreconcilable pins, and the rest of the dependency tree resolves from `pyproject.toml` as usual.

The default base image is compiled for `gfx942`/`gfx950` (MI300X / MI308X / MI325X / MI350X). Other architectures need a base image built for them.

### `Dockerfile.xpu` (Intel GPU / XPU)

An image for Intel client and datacenter GPUs (including Intel Arc and integrated Xe/Xe2/Xe3 architectures), based on `ubuntu:24.04` with Intel's userspace Level Zero and OpenCL compute runtime installed. PyTorch (`torch`, `torchvision`, `torchaudio`) is installed first from the official PyTorch XPU wheel index (`https://download.pytorch.org/whl/xpu`) and pinned via `UV_OVERRIDE` and `PIP_CONSTRAINT` before resolving LeRobot's dependencies from `pyproject.toml`, preventing dependency resolution from replacing the XPU wheels with default CUDA or CPU builds.

The host machine must have a compatible Linux kernel (`i915` or `xe` kernel driver) and user-space Level Zero / OpenCL runtimes installed. When training or evaluating inside the container, pass `--policy.device=xpu`.

### `Dockerfile.jetson` (NVIDIA Jetson, community-maintained)

Builds `torch`/`torchcodec`/`torchvision` from source with CUDA support for NVIDIA Jetson Orin (JetPack 6.2, CUDA 12.6) — no prebuilt cp312 wheel exists for this platform yet. **Not** part of the nightly image pipeline above: maintained by [@ravediamond](https://github.com/ravediamond), manually kept in sync with [`ravediamond/lerobot-jetson`](https://github.com/ravediamond/lerobot-jetson) (the source of truth), where a prebuilt image is also published (`ghcr.io/ravediamond/lerobot-jetson`). See [#819](https://github.com/huggingface/lerobot/issues/819) for background.

```bash
docker build -f docker/Dockerfile.jetson -t lerobot-jetson .
docker run -it --rm --runtime nvidia lerobot-jetson
```

### `Dockerfile.sim` and `Dockerfile.policy` (simulation benchmarks)

`Dockerfile.sim --build-arg SIM=<name>` builds one simulator behind `lerobot-env-server`, which needs no torch (only simulators that use it, like RoboTwin and RoboMME, ship their own). `Dockerfile.policy` builds the policy side, which runs `lerobot-eval --env.server.endpoint=...` against it. `lerobot-env-server --config_path=docker/sim/configs/<name>.yaml --docker=true` builds and starts a simulator image (see [Simulation: local or served](https://huggingface.co/docs/lerobot/simulation)).

## Usage

### Running a pre-built image

```bash
# CPU
docker run -it --rm cr.hf.co/lerobot/lerobot-images:latest-cpu

# GPU
docker run -it --rm --gpus all --shm-size 16gb cr.hf.co/lerobot/lerobot-images:latest-gpu
```

### Building locally

From the repo root:

```bash
# CPU
docker build -f docker/Dockerfile.user -t lerobot-user .
docker run -it --rm lerobot-user

# GPU
docker build -f docker/Dockerfile.internal -t lerobot-internal .
docker run -it --rm --gpus all --shm-size 16gb lerobot-internal

# AMD GPU (ROCm)
docker build -f docker/Dockerfile.rocm -t lerobot-rocm .
# ROCm exposes GPUs through `/dev/kfd` and `/dev/dri` rather than `--gpus`, and the container needs the `video` and `render` groups.
docker run -it --rm --ipc=host --shm-size 16gb --device=/dev/kfd --device=/dev/dri --group-add video --group-add render lerobot-rocm

# Intel GPU (XPU)
docker build -f docker/Dockerfile.xpu -t lerobot-xpu .
# Intel XPU exposes GPUs through `/dev/dri`. Pass the host's numeric `render` group ID so the container can access `/dev/dri/renderD*` nodes.
docker run -it --rm --ipc=host --shm-size 16gb --device=/dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) lerobot-xpu
```

### Multi-GPU training

To select specific GPUs, set `CUDA_VISIBLE_DEVICES` when launching the container (for AMD GPUs, `HIP_VISIBLE_DEVICES` is recommended; for Intel GPUs, use `ZE_AFFINITY_MASK`):

```bash
# Use 4 GPUs
docker run -it --rm --gpus all --shm-size 16gb \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.hf.co/lerobot/lerobot-images:latest-gpu
```

### USB device access (e.g. robots, cameras)

```bash
docker run -it --device=/dev/ -v /dev/:/dev/ --rm cr.hf.co/lerobot/lerobot-images:latest-cpu
```
