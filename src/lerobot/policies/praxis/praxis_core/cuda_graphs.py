# Adapted from runwayml/praxis-1-oss at commit e89c1bc, original path praxis/cuda_graphs.py.
"""CUDA Graphs for frozen text, action-expert and NVFP4 MoE inference.

CPU preparation stays eager. Each graph owns stable inputs and outputs; callers
receive independent copies so replay cannot change clean history or saved taps.
Memory pools are shared only under serialized execution on one CUDA stream.
The window-joint action expert uses private pools and events across streams.
"""

from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass
from functools import wraps
from threading import Lock

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


def _map(value, tensor_fn):
    if isinstance(value, Tensor):
        return tensor_fn(value)
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(**{f.name: _map(getattr(value, f.name), tensor_fn) for f in fields(value)})
    if isinstance(value, dict):
        return {k: _map(v, tensor_fn) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_map(v, tensor_fn) for v in value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"CUDA Graph boundary cannot hold {type(value).__name__}")


def _signature(value):
    if isinstance(value, Tensor):
        if not value.is_cuda:
            raise ValueError("CUDA Graph inputs must be CUDA tensors")
        return (
            "tensor",
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
        )
    if isinstance(value, dict):
        return ("dict", tuple((k, _signature(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return (type(value), tuple(_signature(v) for v in value))
    if value is None or isinstance(value, str | int | float | bool):
        return (type(value), value)
    raise TypeError(f"CUDA Graph input cannot hold {type(value).__name__}")


def _tensors(value):
    result = []
    _map(value, lambda x: result.append(x))
    return result


class CudaGraphPool:
    """One pipeline's serialized graph cache.

    Inference only. Module weights must stay frozen and on the same device.
    A new shape is captured lazily until :meth:`freeze` prohibits new captures.
    This makes unexpected capture during timed serving a clear error.
    Once a stage holds ``max_graphs`` shapes, new shapes run eagerly. The first
    such call logs a warning, and :meth:`stats` counts them as ``eager``.
    """

    def __init__(self, device, *, warmup=3, max_graphs=8, validate=True, allow_streams=False):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CUDA Graphs require a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if warmup < 1 or max_graphs < 1:
            raise ValueError("warmup and max_graphs must be positive")
        with torch.cuda.device(self.device):
            self.pool = torch.cuda.graph_pool_handle()
            self.capture_stream = torch.cuda.Stream()
        self.warmup = warmup
        self.max_graphs = max_graphs
        self.validate = validate
        self.allow_streams = allow_streams
        self._completion = None
        self.frozen = False
        self._lock = Lock()
        self._execution_stream = None
        self._stages = {}
        self._originals = []

    def wrap(self, owner, attr, name):
        original = getattr(owner, attr)
        cache = {}
        stats = {"captures": 0, "replays": 0, "validated": 0, "eager": 0}
        self._stages[name] = stats

        @wraps(original)
        def call(*args, **kwargs):
            if torch.is_grad_enabled():
                raise RuntimeError("CUDA Graph inference requires no_grad/inference_mode")
            if not self._lock.acquire(blocking=False):
                raise RuntimeError("CUDA Graph pipeline does not support concurrent calls")
            try:
                with torch.cuda.device(self.device):
                    stream = torch.cuda.current_stream()
                    if self._execution_stream is None:
                        self._execution_stream = stream.cuda_stream
                    if not self.allow_streams and stream.cuda_stream != self._execution_stream:
                        raise RuntimeError("CUDA Graph pipeline must run on one CUDA stream")
                    if self._completion is not None:
                        stream.wait_event(self._completion)
                    inputs = (args, kwargs)
                    if any(x.is_cuda and x.device != self.device for x in _tensors(inputs)):
                        raise ValueError("CUDA Graph inputs must use the pipeline's CUDA device")
                    key = (
                        _signature(inputs),
                        torch.is_inference_mode_enabled(),
                        torch.is_autocast_enabled("cuda"),
                        torch.get_autocast_dtype("cuda"),
                    )
                    if key not in cache:
                        if self.frozen:
                            raise RuntimeError(f"Unwarmed CUDA Graph shape in {name}")
                        if len(cache) >= self.max_graphs:
                            if not stats["eager"]:
                                logger.warning(
                                    "%s holds %d CUDA Graph shapes; new shapes run eagerly",
                                    name,
                                    self.max_graphs,
                                )
                            stats["eager"] += 1
                            return original(*args, **kwargs)
                        logger.info("Capturing %s specialization %d", name, len(cache) + 1)
                        static = _map(inputs, lambda x: x.detach().clone())
                        reference = original(*args, **kwargs) if self.validate else None
                        self.capture_stream.wait_stream(stream)
                        with torch.cuda.stream(self.capture_stream):
                            for _ in range(self.warmup):
                                warm_output = original(*static[0], **static[1])
                            del warm_output
                        stream.wait_stream(self.capture_stream)
                        torch.cuda.synchronize(self.device)
                        # Uncaptured warmup can leave unused allocations in
                        # the default allocator cache. Return those unused
                        # blocks before allocating from the graph-private pool.
                        torch.cuda.empty_cache()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            graph,
                            pool=None if self.allow_streams else self.pool,
                            stream=self.capture_stream,
                        ):
                            output = original(*static[0], **static[1])
                        # Keep the graph's static tensor tree alive for its lifetime.
                        stats["captures"] += 1
                        if self.validate:
                            graph.replay()
                            actual, expected = _tensors(output), _tensors(reference)
                            if len(actual) != len(expected) or any(
                                a.shape != b.shape
                                or a.dtype != b.dtype
                                or not torch.equal(
                                    a.contiguous().reshape(-1).view(torch.uint8),
                                    b.contiguous().reshape(-1).view(torch.uint8),
                                )
                                for a, b in zip(actual, expected, strict=True)
                            ):
                                raise RuntimeError(f"CUDA Graph changed output bits in {name}")
                            stats["validated"] += 1
                        del reference
                        cache[key] = (graph, static, output)
                        logger.info("Captured %s specialization %d", name, len(cache))
                    graph, static, output = cache[key]
                    incoming = iter(_tensors(inputs))
                    _map(static, lambda target: target.copy_(next(incoming)))
                    graph.replay()
                    stats["replays"] += 1
                    result = _map(output, lambda x: x.clone())
                    if self.allow_streams:
                        # Another policy call can use a new side stream. Keep
                        # static inputs and outputs alive until their copies
                        # finish before that stream reuses the same graph.
                        if self._completion is None:
                            self._completion = torch.cuda.Event()
                        self._completion.record(stream)
                    return result
            finally:
                self._lock.release()

        setattr(owner, attr, call)
        self._originals.append((owner, attr, original))

    def close(self) -> None:
        """Detach wrappers before the owner is moved or trained."""
        with self._lock:
            if self._completion is not None:
                self._completion.synchronize()
            else:
                torch.cuda.synchronize(self.device)
            for owner, attr, original in self._originals:
                setattr(owner, attr, original)
            self._originals.clear()

    def freeze(self):
        """Reject new shapes after the application's warmup phase."""
        self.frozen = True

    def stats(self):
        return {name: dict(values) for name, values in self._stages.items()}
