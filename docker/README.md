# Docker

This directory contains Dockerfiles for running LeRobot in containerized environments. Both images are **built nightly from `main`** and published to Docker Hub with the full environment pre-baked — no dependency setup required.

## Pre-built Images

```bash
# CPU-only image (based on Dockerfile.user)
docker pull huggingface/lerobot-cpu:latest

# GPU image with CUDA support (based on Dockerfile.internal)
docker pull huggingface/lerobot-gpu:latest
```

## Quick Start

The fastest way to start training is to pull the GPU image and run `lerobot-train` directly. This is the same environment used for all of our CI, so it is a well-tested, batteries-included setup.

```bash
docker run -it --rm --gpus all --shm-size 16gb huggingface/lerobot-gpu:latest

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

### `Dockerfile.jetson` (NVIDIA Jetson, community-maintained)

Builds `torch`/`torchcodec`/`torchvision` from source with CUDA support for NVIDIA Jetson Orin (JetPack 6.2, CUDA 12.6) — no prebuilt cp312 wheel exists for this platform yet. **Not** part of the nightly CI/Docker Hub pipeline above: maintained by [@ravediamond](https://github.com/ravediamond), manually kept in sync with [`ravediamond/lerobot-jetson`](https://github.com/ravediamond/lerobot-jetson) (the source of truth), where a prebuilt image is also published (`ghcr.io/ravediamond/lerobot-jetson`). See [#819](https://github.com/huggingface/lerobot/issues/819) for background.

```bash
docker build -f docker/Dockerfile.jetson -t lerobot-jetson .
docker run -it --rm --runtime nvidia lerobot-jetson
```

### `Dockerfile.sim` and `Dockerfile.policy` (simulation benchmarks)

`Dockerfile.sim --build-arg SIM=<name>` builds one simulator behind `lerobot-env-server`, which needs no torch (only simulators that use it, like RoboTwin and RoboMME, ship their own). `Dockerfile.policy` builds the policy side, which runs `lerobot-eval --env.server.endpoint=...` against it. `lerobot-env-server --config_path=docker/sim/configs/<name>.yaml --docker=true` builds and starts a simulator image (see [Simulation: local or served](https://huggingface.co/docs/lerobot/simulation)).

### HF registry cache pilot (MetaWorld)

Benchmark CI can optionally reuse a BuildKit registry cache for the shared policy image and the MetaWorld simulator. It still builds and tests the current checkout. The existing GitHub Actions cache for the simulator base stage remains enabled. Without registry configuration, builds behave as before.

The pilot requires an existing [HF Container Repo](https://huggingface.co/docs/hub/containers), for example `cr.hf.co/lerobot/ci-build-cache`. Enable Container Repos in the owner's personal or organization Account settings before creating the repository. Set the `HF_REGISTRY_TOKEN` CI secret to a token that can pull from that repository and push when publishing caches. When that secret is absent, registry authentication falls back to `LEROBOT_HF_USER`; its existing dataset access does not imply container push access. The workflow discovers the username using the Hub API. A successful registry login alone does not establish permission to push to the cache repository; a push denied with `insufficient_scope` requires checking the token's permissions and its account's access to that repository.

To compare two runs on the same branch:

```bash
gh workflow run benchmark_tests.yml --repo huggingface/lerobot --ref <branch> \
  -f benchmark=metaworld \
  -f cache_repository=cr.hf.co/lerobot/ci-build-cache
```

The first run exports caches; repeat the command to import them on a new builder. Compare the simulator and policy build durations, cache import/export time, and `CACHED` steps in the Docker build records. A successful export and a warm import are required to establish HF registry compatibility; OCI image support alone does not establish support for BuildKit cache manifests. A first run with no cache can log a missing-cache warning and still build successfully. Export errors fail the run so an unsupported registry or missing write access is visible.

After the pilot, setting the repository variable `HF_CI_CACHE_REPOSITORY` enables caching in regular benchmark CI:

- Pushes to `main` and manual runs on `main` publish `policy-main` and `sim-metaworld-main` tags.
- PR runs only read those main caches; fork PRs remain excluded by the existing workflow guard.
- Manual runs on other branches read main plus their branch's experiment cache and only publish to `*-experiment-<branch-hash>` tags.
- Other simulators do not export caches: some include assets that LeRobot does not redistribute.

The cache exports intermediate build layers with `mode=max`; it does not persist the contents of `RUN --mount=type=cache` mounts, such as uv's download cache. Dockerfile layer ordering still determines which dependency installs can be skipped. This pilot uses standard BuildKit registry transfers; it does not measure `hf container`'s Xet-specific transfer optimizations. Keep tags on caches you want to retain, since the registry garbage-collects untagged images.

## Usage

### Running a pre-built image

```bash
# CPU
docker run -it --rm huggingface/lerobot-cpu:latest

# GPU
docker run -it --rm --gpus all --shm-size 16gb huggingface/lerobot-gpu:latest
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
```

### Multi-GPU training

To select specific GPUs, set `CUDA_VISIBLE_DEVICES` when launching the container (for AMD GPUs, `HIP_VISIBLE_DEVICES` is recommended):

```bash
# Use 4 GPUs
docker run -it --rm --gpus all --shm-size 16gb \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  huggingface/lerobot-gpu:latest
```

### USB device access (e.g. robots, cameras)

```bash
docker run -it --device=/dev/ -v /dev/:/dev/ --rm huggingface/lerobot-cpu:latest
```
