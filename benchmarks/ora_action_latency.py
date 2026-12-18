"""Time the public Ora action-chunk path on a saved ABC observation, offline on one CUDA device."""

import argparse
import hashlib
import json
import time
from collections import Counter
from importlib import metadata, util
from inspect import getclosurevars
from io import BytesIO
from pathlib import Path

import msgpack
import numpy as np
import torch
from PIL import Image
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from lerobot.policies.ora import OraConfig, OraPolicy
from lerobot.policies.ora.processor_ora import make_ora_pre_post_processors_from_pretrained


def kernel_dispatch() -> dict[str, str]:
    if util.find_spec("causal_conv1d") is not None:
        raise RuntimeError("This benchmark requires an environment without causal-conv1d")
    result = {}
    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        binding = getclosurevars(getattr(qwen, name)).nonlocals
        module = binding["implementation"].__module__
        expect_fla = "gated_delta_rule" in name
        if binding["is_new_implementation"] != expect_fla or not module.startswith(
            "fla." if expect_fla else qwen.__name__
        ):
            raise RuntimeError(f"Unexpected kernel dispatch: {name} -> {module}")
        result[name] = module
    return result


def load_observation(path: Path) -> tuple[str, np.ndarray, list[np.ndarray]]:
    data = msgpack.unpackb(path.read_bytes(), raw=False)
    state = data["state"]
    images = []
    for payload, shape in zip(data["images"], data["shapes"], strict=True):
        with Image.open(BytesIO(payload), formats=("JPEG",)) as image:
            if image.mode != "RGB" or [image.height, image.width, 3] != list(shape):
                raise ValueError(f"Camera frame must match {shape}")
            images.append(np.array(image))
    return (
        data["prompt"],
        np.frombuffer(state["data"], dtype=state["dtype"]).reshape(state["shape"]).copy(),
        images,
    )


def observation_batch(prompt, state, images, camera_keys):
    batch = {"task": prompt, "observation.state": torch.from_numpy(state.copy())}
    for key, image in zip(camera_keys, images, strict=True):
        batch[key] = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)
    return batch


def load_policy(checkpoint: Path, scope: str, replay: bool):
    path = str(checkpoint.resolve())
    config = OraConfig.from_pretrained(path, local_files_only=True)
    config.pretrained_path, config.device = path, "cuda"
    config.action_compile, config.action_cuda_graph = scope, replay
    config.max_text_tokens = 2048
    config.text_temperature, config.text_top_k = 0.0, 10
    config.action_temperature, config.action_top_k = 0.05, 25
    pre, _ = make_ora_pre_post_processors_from_pretrained(
        config, path, preprocessor_overrides={"device_processor": {"device": "cuda"}}
    )
    policy = OraPolicy.from_pretrained(path, config=config, local_files_only=True, strict=True)
    if next(policy.vlm.parameters()).dtype != torch.bfloat16:
        raise ValueError("Expected the BF16 Ora checkpoint")
    return policy, pre


@torch.inference_mode()
def run(args, guard=lambda: None, loaded=None):
    guard()
    prompt, state, images = load_observation(args.observation)
    policy, pre = (
        loaded if loaded is not None else load_policy(args.checkpoint, args.compile, args.cuda_graph)
    )
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "fla": metadata.version("flash-linear-attention"),
        "kernels": kernel_dispatch(),
        "compile": args.compile,
        "cuda_graph": args.cuda_graph,
        "observation_sha256": hashlib.sha256(args.observation.read_bytes()).hexdigest(),
    }
    print(json.dumps(meta), flush=True)
    with args.output.open("x", buffering=1) as out:
        print(json.dumps({"metadata": meta}), file=out)
        for episode in range(4):
            guard()
            pre.reset()
            policy.reset()
            torch.manual_seed(1000)
            for chunk in range(1, (5 if episode == 0 else 12) + 1):
                guard()
                runtime = getattr(policy, "_action_runtime", None)
                before = runtime.stats.copy() if runtime else Counter()
                torch.cuda.synchronize()
                start = time.perf_counter()
                batch = pre(observation_batch(prompt, state, images, policy.config.image_features))
                actions = policy.predict_action_chunk(batch).cpu().numpy()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                session = policy._sessions[0]
                if (
                    session.done
                    or actions.shape != (1, 5, 20)
                    or not np.isfinite(actions).all()
                    or len(session.last_codes) != 5
                ):
                    raise RuntimeError("Expected a new, finite five-token action chunk")
                runtime = getattr(policy, "_action_runtime", None)
                stats = runtime.stats - before if runtime else {}
                row = {
                    "episode": episode,
                    "chunk": chunk,
                    "ms": elapsed,
                    "stats": stats,
                    "reasoning": bool(policy._new_reasoning),
                    "tokens": session.last_codes,
                    "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                }
                print(json.dumps(row), file=out)
                if chunk in (1, 2, 3, 12):
                    print(f"episode {episode}, chunk {chunk}: {elapsed:.1f} ms, {stats}", flush=True)
    return policy, pre


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--observation",
        type=Path,
        required=True,
        help="ABC MessagePack capture with prompt, state and JPEG images",
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for per-chunk timings")
    parser.add_argument("--compile", choices=("none", "mlp", "decoder"), default="none")
    parser.add_argument("--cuda-graph", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
