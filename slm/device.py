"""Pick the device, precision and whether to torch.compile, so the same code runs on CUDA, MPS or CPU."""

from __future__ import annotations

import os
import shutil
from contextlib import AbstractContextManager, nullcontext

import torch

_DEVICES = {"cuda", "mps", "cpu"}


def resolve_device(preference: str = "auto") -> torch.device:
    """`SLM_DEVICE` env var wins over the config; "auto" picks cuda -> mps -> cpu."""
    pref = os.environ.get("SLM_DEVICE") or preference
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref not in _DEVICES:
        raise ValueError(f"device must be auto|cuda|mps|cpu, got {pref!r}")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if pref == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(pref)


def resolve_dtype(preference: str, device: torch.device) -> torch.dtype | None:
    """Autocast dtype, or None for plain fp32. bf16 only on CUDA (MPS bf16 support is patchy)."""
    if preference == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if preference == "fp32":
        return None
    if preference == "bf16":
        return torch.bfloat16
    raise ValueError(f"dtype must be auto|fp32|bf16, got {preference!r}")


def resolve_compile(preference: str | bool, device: torch.device) -> bool:
    if isinstance(preference, bool):
        return preference
    if preference == "auto":
        # torch.compile builds GPU kernels with Triton, which needs a C compiler at runtime.
        # Slim images have none, so skip compile there instead of crashing mid-job.
        return device.type == "cuda" and has_c_compiler()
    raise ValueError(f"compile must be auto|true|false, got {preference!r}")


def has_c_compiler() -> bool:
    return bool(os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))


def autocast(device: torch.device, dtype: torch.dtype | None) -> AbstractContextManager:
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)
