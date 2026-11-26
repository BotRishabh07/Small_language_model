"""Checkpoint save/load. A checkpoint is self-contained: weights, model config and tokenizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from slm.config import ModelConfig
from slm.model import GPT


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Write atomically (temp file + rename) so an interrupted job never leaves a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=True: refuse arbitrary pickled objects (safe loading).
    return torch.load(Path(path), map_location=map_location, weights_only=True)


def model_from_checkpoint(ckpt: dict[str, Any]) -> GPT:
    model = GPT(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model
