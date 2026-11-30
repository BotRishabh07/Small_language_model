"""Pretraining text sources and the statistics recorded while downloading them.

Every source yields (text, info) pairs, where `info` holds a few labels used only for the
data report (e.g. Cosmopedia's audience, FineWeb-Edu's quality score and site domain).

The two large corpora are read straight from Hugging Face parquet shards: shards are visited
in a seeded random order and only a random fraction of each shard's row groups is read, so
the sample is spread across the whole dataset without downloading all of it.
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import islice
from typing import Any
from urllib.parse import urlparse

from slm.config import DataConfig

Log = Callable[[str], None]
Doc = tuple[str, dict[str, Any]]

SMOLLM_CORPUS = "HuggingFaceTB/smollm-corpus"
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
LENGTH_BUCKETS = (0, 500, 1000, 2000, 4000, 8000, 16000)  # characters


def _load_dataset(*args: Any, **kwargs: Any):
    from datasets import load_dataset  # imported lazily: only downloading needs it

    return load_dataset(*args, **kwargs)


def retry(fn: Callable[[], Any], what: str, log: Log, attempts: int = 6) -> Any:
    """Call fn, retrying with backoff on network-style failures (5s, 10s, 20s, ...)."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:  # hub, fsspec and arrow raise many different types for a dropped connection
            if attempt == attempts - 1:
                raise
            wait = 5 * 2**attempt
            log(f"  {what} failed ({type(e).__name__}: {str(e)[:120]}); retrying in {wait}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def clean_text(text: str) -> str:
    return _MULTI_NEWLINE_RE.sub("\n\n", text).strip()


# ---- statistics -----------------------------------------------------------------------

class SourceStats:
    """Counts kept while a source is downloaded; serialised into the data report."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.seen = 0  # documents read, before filtering
        self.docs = 0
        self.chars = 0
        self.labels: dict[str, Counter] = {}
        self.length_hist: Counter = Counter()

    def add(self, text: str, info: dict[str, Any]) -> None:
        self.docs += 1
        self.chars += len(text)
        self.length_hist[_bucket(len(text))] += 1
        for key, value in info.items():
            self.labels.setdefault(key, Counter())[str(value)] += 1

    def to_dict(self, top: int = 25) -> dict[str, Any]:
        return {
            "source": self.name,
            "seen": self.seen,
            "docs": self.docs,
            "chars": self.chars,
            "length_hist_chars": {b: self.length_hist.get(b, 0) for b in _bucket_names()},
            "labels": {k: dict(c.most_common(top)) for k, c in self.labels.items()},
            "distinct": {k: len(c) for k, c in self.labels.items()},
        }


def _bucket_names() -> list[str]:
    edges = LENGTH_BUCKETS
    return [f"{a}-{b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]


def _bucket(n: int) -> str:
    for a, b in zip(LENGTH_BUCKETS, LENGTH_BUCKETS[1:]):
        if a <= n < b:
            return f"{a}-{b}"
    return f"{LENGTH_BUCKETS[-1]}+"


# ---- parquet shard sampling -----------------------------------------------------------

def iter_parquet_rows(
    repo: str, subdir: str, columns: list[str], fraction: float, seed: int, log: Log
) -> Iterator[dict[str, Any]]:
    """Rows from a random fraction of row groups in every shard, shards in seeded random order."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(retry(lambda: fs.glob(f"datasets/{repo}/{subdir}/*.parquet"), "listing shards", log))
    if not files:
        raise FileNotFoundError(f"no parquet shards found under {repo}/{subdir}")
    rng = random.Random(seed)
    rng.shuffle(files)
    for n_file, path in enumerate(files, 1):
        short = path.rsplit("/", 1)[-1]
        n_groups = retry(lambda: pq.ParquetFile(fs.open(path, "rb")).metadata.num_row_groups, f"opening {short}", log)
        chosen = sorted(rng.sample(range(n_groups), max(1, round(n_groups * fraction))))
        log(f"  shard {n_file}/{len(files)} {short}: reading {len(chosen)}/{n_groups} row groups")
        for group in chosen:
            def read(group: int = group):
                with fs.open(path, "rb") as f:  # fresh handle per attempt, so a dropped connection recovers
                    return pq.ParquetFile(f).read_row_group(group, columns=columns).to_pylist()

            yield from retry(read, f"{short} row group {group}", log)


# ---- sources ----------------------------------------------------------------------------

def iter_cosmopedia(cfg: DataConfig, seed: int, stats: SourceStats, log: Log) -> Iterator[Doc]:
    cols = ["text", "audience", "format", "seed_data"]
    for row in iter_parquet_rows(SMOLLM_CORPUS, "cosmopedia-v2", cols, cfg.rowgroup_fraction, seed, log):
        stats.seen += 1
        text = clean_text(row.get("text") or "")
        if text:
            yield text, {"audience": row.get("audience"), "format": row.get("format"), "seed_data": row.get("seed_data")}


def _domain(url: str | None) -> str:
    host = (urlparse(url or "").hostname or "").lower()
    return host.removeprefix("www.") or "?"


def iter_fineweb_edu(cfg: DataConfig, seed: int, stats: SourceStats, log: Log) -> Iterator[Doc]:
    # In smollm-corpus the score and URL live inside the `metadata` struct (not top-level columns).
    cols = ["text", "metadata"]
    for row in iter_parquet_rows(SMOLLM_CORPUS, "fineweb-edu-dedup", cols, cfg.rowgroup_fraction, seed, log):
        stats.seen += 1
        meta = row.get("metadata") or {}
        score = meta.get("int_score")
        stats.labels.setdefault("int_score_seen", Counter())[str(score)] += 1
        if score is None or score < cfg.min_int_score:
            continue
        text = clean_text(row.get("text") or "")
        if not text:
            continue
        domain = _domain(meta.get("url"))
        yield text, {"int_score": score, "domain": domain, "tld": domain.rsplit(".", 1)[-1]}


def iter_tinystories(cfg: DataConfig, seed: int, stats: SourceStats, log: Log) -> Iterator[Doc]:
    ds = _load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for row in islice(ds, cfg.tinystories_max_docs):
        stats.seen += 1
        text = (row.get("text") or "").strip()
        if text:
            yield text, {}


def iter_simple_wikipedia(cfg: DataConfig, seed: int, stats: SourceStats, log: Log) -> Iterator[Doc]:
    ds = _load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    kept = 0
    for row in ds:
        if cfg.wikipedia_max_docs is not None and kept >= cfg.wikipedia_max_docs:
            break
        stats.seen += 1
        text = clean_text(row.get("text") or "")
        if len(text) >= cfg.min_wikipedia_chars:
            kept += 1
            yield text, {}


SOURCES: dict[str, Callable[[DataConfig, int, SourceStats, Log], Iterator[Doc]]] = {
    "cosmopedia": iter_cosmopedia,
    "fineweb_edu": iter_fineweb_edu,
    "tinystories": iter_tinystories,
    "simple_wikipedia": iter_simple_wikipedia,
}
