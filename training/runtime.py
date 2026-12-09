"""Hardware detection, reproducible seeding and safe batch sizing."""

from __future__ import annotations

import os
import random

import torch


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def select_device(requested: str = "auto") -> torch.device:
    requested = (requested or "auto").lower()
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if requested in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but not available")
    if requested not in {"auto", "cpu"}:
        raise ValueError(f"unknown device {requested!r}")
    return torch.device("cpu")


def gpu_memory_bytes(device: torch.device | None = None) -> int:
    if not torch.cuda.is_available():
        return 0
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    try:
        return int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        return 0


def auto_batch_size(
    device: torch.device,
    image_size: int = 224,
    requested: int = 0,
) -> int:
    """Choose a conservative batch size for the detected hardware."""
    if requested and requested > 0:
        return requested
    if device.type != "cuda":
        return 16
    memory_gb = gpu_memory_bytes(device) / (1024**3)
    if memory_gb < 3.5:
        base = 8
    elif memory_gb < 5.5:
        base = 16
    elif memory_gb < 9:
        base = 32
    else:
        base = 64
    if image_size > 320:
        base = max(4, base // 2)
    return base


def auto_grad_accum(device: torch.device, batch_size: int) -> int:
    """Use accumulation on very small GPUs so effective batches stay reasonable."""
    if device.type != "cuda":
        return 1
    memory_gb = gpu_memory_bytes(device) / (1024**3)
    if memory_gb < 3.5 and batch_size < 16:
        return max(1, 16 // max(1, batch_size))
    return 1


def supports_amp(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available()


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(index)
        memory = gpu_memory_bytes(device) / (1024**3)
        return f"cuda:{index} ({name}, {memory:.1f} GiB)"
    return device.type
