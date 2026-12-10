"""Hardware-aware training runtime utilities: seeding, device selection, and low-VRAM sizing."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RuntimeProfile:
    device: str
    use_amp: bool
    recommended_batch_size: int
    recommended_grad_accum: int
    vram_mb: int | None


def seed_everything(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_training_runtime(requested_device: str = "auto", requested_batch_size: int = 0) -> RuntimeProfile:
    """Inspect hardware and choose device, AMP, batch size, and gradient accumulation."""
    mode = (requested_device or "auto").strip().lower()
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device {requested_device!r}")

    cuda_ok = torch.cuda.is_available() and mode != "cpu"
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_mb = int(props.total_memory // (1024 * 1024))
        if requested_batch_size > 0:
            batch = requested_batch_size
            accum = 1
        elif vram_mb <= 4500:
            # Low-VRAM GPU (e.g., 4 GB RTX 2050): keep small batch + grad accum = 2
            batch = 16
            accum = 2
        elif vram_mb <= 8500:
            batch = 32
            accum = 1
        else:
            batch = 64
            accum = 1
        return RuntimeProfile(
            device="cuda",
            use_amp=True,
            recommended_batch_size=batch,
            recommended_grad_accum=accum,
            vram_mb=vram_mb,
        )

    batch = requested_batch_size if requested_batch_size > 0 else 16
    return RuntimeProfile(
        device="cpu",
        use_amp=False,
        recommended_batch_size=batch,
        recommended_grad_accum=1,
        vram_mb=None,
    )
