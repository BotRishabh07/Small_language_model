"""Shared fixtures. Everything runs on CPU with tiny random models and synthetic text — no downloads."""

from __future__ import annotations

import random

import pytest

from slm.config import ModelConfig
from slm.tokenizer import Tokenizer

_SUBJECTS = ["the cat", "a dog", "the bird", "my friend", "the sun", "a little fish", "the tree"]
_VERBS = ["likes", "sees", "finds", "helps", "watches", "follows"]
_OBJECTS = ["the water", "a red ball", "the blue sky", "a big tree", "the small house", "the green park"]
_ENDINGS = ["today.", "every day.", "because it is happy.", "in the morning.", "with joy."]

QA_PAIRS = [
    ("Why is the sky blue?", "The sky is blue because light from the sun bounces in the air."),
    ("What do cats like?", "Cats like to sleep, play and drink water."),
    ("Where do birds live?", "Birds live in trees and build nests."),
    ("What is the sun?", "The sun is a big star that gives us light."),
    ("Why do dogs bark?", "Dogs bark to talk and to say hello."),
    ("What is a tree?", "A tree is a big plant with leaves and branches."),
]


def synthetic_corpus(n: int = 600, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        sentences = [
            f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} {rng.choice(_ENDINGS)}"
            for _ in range(rng.randint(2, 5))
        ]
        docs.append(" ".join(s.capitalize() for s in sentences))
    return docs + [f"{q} {a}" for q, a in QA_PAIRS]


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    monkeypatch.setenv("SLM_DEVICE", "cpu")


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    return Tokenizer.train(synthetic_corpus(), vocab_size=400)


@pytest.fixture
def small_config(tokenizer) -> ModelConfig:
    return ModelConfig(
        vocab_size=tokenizer.vocab_size, n_layer=2, n_head=2, d_model=32, mlp_hidden=64, context_length=32
    )
