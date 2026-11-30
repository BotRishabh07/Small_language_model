"""Configuration: a YAML file becomes typed dataclasses, plus the on-disk layout (Paths)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}$")


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    mlp_hidden: int = 1024
    context_length: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2:
            raise ValueError("head dimension (d_model / n_head) must be even for RoPE")
        if self.vocab_size > 65536:
            raise ValueError("vocab_size must fit in uint16 token files (<= 65536)")


PRETRAIN_SOURCES = ("cosmopedia", "fineweb_edu", "tinystories", "simple_wikipedia")
SFT_SOURCES = ("everyday", "dolly", "smoltalk")


@dataclass
class DataConfig:
    # Sub-folder for this dataset version (data/<dataset>/..., tokenizer/<dataset>/...).
    # Empty keeps the original layout (data/raw, data/tokens, tokenizer/), used by `tiny`.
    dataset: str = ""
    # Source -> target token count (null = take everything). When unset, the legacy mix is used:
    # TinyStories, plus Simple Wikipedia if use_wikipedia.
    pretrain_mix: dict[str, int | None] | None = None
    chars_per_token: float = 4.0  # converts token targets to character budgets before the tokenizer exists
    rowgroup_fraction: float = 0.125  # share of each parquet shard's row groups to read (spreads the sample)
    min_int_score: int = 3  # FineWeb-Edu: keep pages with educational score >= this (3 = all of dedup)
    use_wikipedia: bool = True
    tinystories_max_docs: int | None = None
    wikipedia_max_docs: int | None = None
    min_wikipedia_chars: int = 200
    val_fraction: float = 0.005
    tokenizer_sample_docs: int = 200_000
    tokenizer_sample_chars: int = 0  # > 0: sample this many characters, in proportion to each source
    sft_categories: list[str] = field(default_factory=lambda: ["open_qa", "general_qa"])
    max_question_words: int = 40
    max_answer_words: int = 100
    sft_val_fraction: float = 0.05
    sft_source: str = "everyday"  # everyday | dolly | smoltalk (smol-smoltalk + everyday)

    def __post_init__(self) -> None:
        if self.dataset and not _NAME_RE.match(self.dataset):
            raise ValueError(f"data.dataset must match {_NAME_RE.pattern}")
        if self.sft_source not in SFT_SOURCES:
            raise ValueError(f"data.sft_source must be one of {SFT_SOURCES}")
        if self.pretrain_mix is not None:
            if not isinstance(self.pretrain_mix, dict) or not self.pretrain_mix:
                raise ValueError("data.pretrain_mix must be a non-empty mapping of source -> tokens")
            bad = set(self.pretrain_mix) - set(PRETRAIN_SOURCES)
            if bad:
                raise ValueError(f"unknown pretrain source(s) {sorted(bad)}; choose from {PRETRAIN_SOURCES}")
            for name, tokens in self.pretrain_mix.items():
                if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0):
                    raise ValueError(f"data.pretrain_mix.{name} must be a positive integer or null")
        if not 0 < self.rowgroup_fraction <= 1:
            raise ValueError("data.rowgroup_fraction must be in (0, 1]")
        if self.chars_per_token <= 0:
            raise ValueError("data.chars_per_token must be positive")

    def mix(self) -> dict[str, int | None]:
        """The pretraining sources to download and their token targets."""
        if self.pretrain_mix is not None:
            return dict(self.pretrain_mix)
        legacy: dict[str, int | None] = {"tinystories": None}
        if self.use_wikipedia:
            legacy["simple_wikipedia"] = None
        return legacy


@dataclass
class PretrainConfig:
    batch_size: int = 32
    grad_accum: int = 4
    max_steps: int = 5000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 20
    ckpt_interval: int = 500


@dataclass
class SFTConfig:
    batch_size: int = 32
    grad_accum: int = 1  # split each batch into this many micro-batches (same effective batch, less memory)
    epochs: int = 3
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 30
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 50
    ckpt_interval: int = 100


@dataclass
class EvalConfig:
    max_new_tokens: int = 120
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    seed: int = 0
    val_batches: int = 50


@dataclass
class RuntimeConfig:
    device: str = "auto"
    dtype: str = "auto"
    compile: str | bool = "auto"
    seed: int = 1337


@dataclass
class Config:
    name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    evaluate: EvalConfig = field(default_factory=EvalConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


_SECTIONS = {
    "model": ModelConfig,
    "data": DataConfig,
    "pretrain": PretrainConfig,
    "sft": SFTConfig,
    "evaluate": EvalConfig,
    "runtime": RuntimeConfig,
}


def load_config(path: str | Path) -> Config:
    """Load a YAML config. Unknown sections or keys are errors, so typos don't pass silently."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    unknown = set(raw) - set(_SECTIONS) - {"name"}
    if unknown:
        raise ValueError(f"{path}: unknown section(s) {sorted(unknown)}")

    name = str(raw.get("name", path.stem))
    if not _NAME_RE.match(name):
        raise ValueError(f"{path}: name must match {_NAME_RE.pattern}")

    kwargs: dict = {"name": name}
    for key, cls in _SECTIONS.items():
        section = raw.get(key) or {}
        allowed = {f.name for f in fields(cls)}
        bad = set(section) - allowed
        if bad:
            raise ValueError(f"{path}: unknown key(s) in '{key}': {sorted(bad)}")
        kwargs[key] = cls(**section)
    return Config(**kwargs)


@dataclass(frozen=True)
class Paths:
    """Where data, the tokenizer, checkpoints and eval reports live.

    Locally the root is the project folder; in the RunPod image it is the network
    volume (/runpod-volume). Override with SLM_DATA_ROOT.
    """

    root: Path
    dataset: str = ""  # data version sub-folder; "" = original layout

    @classmethod
    def from_env(cls, default: str | Path | None = None) -> "Paths":
        root = os.environ.get("SLM_DATA_ROOT") or default or PROJECT_ROOT
        return cls(Path(root))

    def for_config(self, cfg: "Config") -> "Paths":
        """The same root, pointed at the data version this config trains on."""
        return Paths(self.root, cfg.data.dataset)

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / self.dataset if self.dataset else self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def tokens_dir(self) -> Path:
        return self.data_dir / "tokens"

    @property
    def sft_dir(self) -> Path:
        return self.data_dir / "sft"

    @property
    def tokenizer_file(self) -> Path:
        base = self.root / "tokenizer"
        return (base / self.dataset if self.dataset else base) / "tokenizer.json"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval_results"

    def checkpoint_dir(self, config_name: str, stage: str) -> Path:
        if not _NAME_RE.match(config_name) or not _NAME_RE.match(stage):
            raise ValueError("invalid config or stage name")
        return self.root / "checkpoints" / config_name / stage

    def checkpoint_file(self, config_name: str, stage: str) -> Path:
        return self.checkpoint_dir(config_name, stage) / "latest.pt"
