"""Load a checkpoint once and answer questions. Shared by the RunPod serve worker and the local API."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from slm.checkpoint import load_checkpoint, model_from_checkpoint
from slm.device import autocast, resolve_device, resolve_dtype
from slm.model import GPT
from slm.tokenizer import Tokenizer

MAX_QUESTION_CHARS = 500
MAX_NEW_TOKENS = 200
TEMPERATURE_RANGE = (0.1, 1.5)
TOP_P_RANGE = (0.1, 1.0)
DEFAULT_MAX_NEW_TOKENS = 120
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
REPETITION_PENALTY = 1.1
_FIELDS = ("question", "max_new_tokens", "temperature", "top_p")


class InputError(ValueError):
    """The request is invalid. The message is safe to return to the caller."""


@dataclass(frozen=True)
class Request:
    question: str
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P


def _number(payload: dict, key: str, default: float, lo: float, hi: float) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"'{key}' must be a number")
    if not lo <= value <= hi:
        raise InputError(f"'{key}' must be between {lo} and {hi}")
    return float(value)


def validate_request(payload: Any) -> Request:
    """Validate untrusted input. Never echoes user-supplied values back in error messages."""
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    if set(payload) - set(_FIELDS):
        raise InputError(f"unknown field(s); allowed fields are: {', '.join(_FIELDS)}")

    question = payload.get("question")
    if not isinstance(question, str):
        raise InputError("'question' must be a string")
    question = question.strip()
    if not question:
        raise InputError("'question' must not be empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise InputError(f"'question' must be at most {MAX_QUESTION_CHARS} characters")

    max_new = payload.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
    if isinstance(max_new, bool) or not isinstance(max_new, int):
        raise InputError("'max_new_tokens' must be an integer")
    if not 1 <= max_new <= MAX_NEW_TOKENS:
        raise InputError(f"'max_new_tokens' must be between 1 and {MAX_NEW_TOKENS}")

    return Request(
        question=question,
        max_new_tokens=max_new,
        temperature=_number(payload, "temperature", DEFAULT_TEMPERATURE, *TEMPERATURE_RANGE),
        top_p=_number(payload, "top_p", DEFAULT_TOP_P, *TOP_P_RANGE),
    )


class Engine:
    def __init__(
        self,
        model: GPT,
        tokenizer: Tokenizer,
        device: torch.device,
        dtype: torch.dtype | None = None,
        step: int | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.step = step
        self._lock = threading.Lock()  # one generation at a time per process

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto") -> "Engine":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        ckpt = load_checkpoint(path, map_location="cpu")
        dev = resolve_device(device)
        return cls(
            model_from_checkpoint(ckpt),
            Tokenizer.from_str(ckpt["tokenizer_json"]),
            dev,
            resolve_dtype("auto", dev),
            step=int(ckpt.get("step", 0)),
        )

    def answer(self, req: Request, seed: int | None = None) -> dict[str, Any]:
        prompt_ids, _ = self.tokenizer.encode_chat(req.question)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        with self._lock, torch.inference_mode(), autocast(self.device, self.dtype):
            new_ids = self.model.generate(
                prompt_ids,
                req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                repetition_penalty=REPETITION_PENALTY,
                stop_ids=(self.tokenizer.end_id,),
                generator=generator,
            )
        return {
            "answer": self.tokenizer.decode(new_ids).strip(),
            "tokens": len(new_ids),
            "device": self.device.type,
        }
