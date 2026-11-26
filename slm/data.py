"""Training data containers.

- Pretraining: one long uint16 token file per split, sampled as random windows.
- Q&A tuning (SFT): JSONL of {"input_ids": [...], "n_prompt": k}; loss only on answer tokens.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch

from slm.model import IGNORE_INDEX

TOKEN_DTYPE = np.uint16
_MAX_TOKEN_ID = np.iinfo(TOKEN_DTYPE).max


class TokenWriter:
    """Append token ids to a .bin file (uint16)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")
        self.count = 0

    def write(self, ids: Sequence[int]) -> None:
        if not len(ids):
            return
        arr = np.asarray(ids, dtype=np.int64)
        if arr.min() < 0 or arr.max() > _MAX_TOKEN_ID:
            raise ValueError("token id out of uint16 range")
        arr.astype(TOKEN_DTYPE).tofile(self._f)
        self.count += int(arr.size)

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "TokenWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class TokenStream:
    """Memory-mapped token file; batches are random windows of context_length + 1 tokens."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=TOKEN_DTYPE, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, context_length: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        last_start = len(self.data) - context_length - 1
        if last_start < 0:
            raise ValueError(f"{self.path} has {len(self.data)} tokens; need > {context_length}")
        starts = rng.integers(0, last_start + 1, size=batch_size)
        x = np.stack([self.data[s : s + context_length] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + context_length] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


# ---- SFT ----------------------------------------------------------------------------

def write_sft_jsonl(path: str | Path, examples: Iterable[tuple[list[int], int]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for ids, n_prompt in examples:
            f.write(json.dumps({"input_ids": ids, "n_prompt": n_prompt}) + "\n")
            n += 1
    return n


def read_sft_jsonl(path: str | Path) -> list[tuple[list[int], int]]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows.append((row["input_ids"], int(row["n_prompt"])))
    return rows


def make_sft_example(
    ids: list[int], n_prompt: int, context_length: int
) -> tuple[list[int], list[int]] | None:
    """Shift into (input, target) and mask targets that belong to the prompt.

    Target position i predicts token i+1, so it is an answer token when i + 1 >= n_prompt.
    Returns None if no answer token fits in the context.
    """
    tokens = ids[: context_length + 1]
    if n_prompt >= len(tokens):
        return None
    x = tokens[:-1]
    y = [IGNORE_INDEX if i < n_prompt - 1 else t for i, t in enumerate(tokens[1:])]
    return x, y


def collate_sft(
    examples: Sequence[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to the longest example: inputs with pad_id, targets with IGNORE_INDEX."""
    T = max(len(x) for x, _ in examples)
    X = torch.full((len(examples), T), pad_id, dtype=torch.long)
    Y = torch.full((len(examples), T), IGNORE_INDEX, dtype=torch.long)
    for row, (x, y) in enumerate(examples):
        X[row, : len(x)] = torch.tensor(x, dtype=torch.long)
        Y[row, : len(y)] = torch.tensor(y, dtype=torch.long)
    return X, Y


class SFTDataset:
    def __init__(self, records: Iterable[tuple[list[int], int]], context_length: int) -> None:
        self.examples = [
            ex for ids, n in records if (ex := make_sft_example(ids, n, context_length)) is not None
        ]

    @classmethod
    def from_jsonl(cls, path: str | Path, context_length: int) -> "SFTDataset":
        return cls(read_sft_jsonl(path), context_length)

    def __len__(self) -> int:
        return len(self.examples)

    def batch(self, indices: Sequence[int], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return collate_sft([self.examples[i] for i in indices], pad_id)
