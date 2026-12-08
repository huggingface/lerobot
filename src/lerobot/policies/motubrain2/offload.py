"""Run frozen encoders on CUDA with pinned CPU weights between calls."""

from functools import wraps
from threading import Lock

import torch


def with_cpu_weights(forward, get_device, *modules):
    """Upload a group for one forward, then restore its immutable host tensors."""
    slots = []
    for root in modules:
        for module in root.modules():
            tensors = list(module.named_parameters(recurse=False))
            tensors.extend(module.named_buffers(recurse=False))
            for name, tensor in tensors:
                host = tensor.detach().cpu().pin_memory()
                if isinstance(tensor, torch.nn.Parameter):
                    host = torch.nn.Parameter(host, requires_grad=False)
                setattr(module, name, host)
                slots.append((module, name, host))

    lock = Lock()

    @wraps(forward)
    def run(*args, **kwargs):
        with lock:
            try:
                device = get_device()
                for module, name, host in slots:
                    weight = host.to(device, non_blocking=True)
                    if isinstance(host, torch.nn.Parameter):
                        weight = torch.nn.Parameter(weight, requires_grad=False)
                    setattr(module, name, weight)
                return forward(*args, **kwargs)
            finally:
                for module, name, host in slots:
                    setattr(module, name, host)

    return run
