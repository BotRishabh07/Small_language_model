"""Data preparation: download + filter -> train tokenizer -> tokenize.

Steps can be run separately (see STEPS). Output layout is defined by slm.config.Paths.
Only public datasets are used; never put client or production data in here.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from slm.config import Config, DataConfig, Paths
from slm.data import TokenWriter, write_sft_jsonl
from slm.tokenizer import Tokenizer

STEPS = ("download", "tokenizer", "tokenize")
Log = Callable[[str], None]

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


# ---- helpers ------------------------------------------------------------------------

def _load_dataset(*args: Any, **kwargs: Any):
    from datasets import load_dataset  # imported lazily: only the download step needs it

    return load_dataset(*args, **kwargs)


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    return n


def _batched(items: Iterable, size: int) -> Iterator[list]:
    it = iter(items)
    while batch := list(islice(it, size)):
        yield batch


def _reservoir_sample(items: Iterable, k: int, seed: int) -> list:
    rng = random.Random(seed)
    sample: list = []
    for i, item in enumerate(items):
        if i < k:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                sample[j] = item
    return sample


# ---- sources ------------------------------------------------------------------------

def iter_tinystories(max_docs: int | None) -> Iterator[str]:
    ds = _load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for row in islice(ds, max_docs):
        text = (row.get("text") or "").strip()
        if text:
            yield text


def clean_wiki(text: str) -> str:
    return _MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def iter_simple_wikipedia(max_docs: int | None, min_chars: int) -> Iterator[str]:
    ds = _load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    kept = 0
    for row in ds:
        if max_docs is not None and kept >= max_docs:
            break
        text = clean_wiki(row.get("text") or "")
        if len(text) >= min_chars:
            kept += 1
            yield text


def filter_dolly(rows: Iterable[dict], cfg: DataConfig) -> list[dict]:
    """Keep short, self-contained Q&A pairs (no reference context, no URLs)."""
    out = []
    for r in rows:
        if r.get("category") not in cfg.sft_categories:
            continue
        if (r.get("context") or "").strip():
            continue
        q = " ".join((r.get("instruction") or "").split())
        a = " ".join((r.get("response") or "").split())
        if not q or not a:
            continue
        if len(q.split()) > cfg.max_question_words or len(a.split()) > cfg.max_answer_words:
            continue
        if _URL_RE.search(q) or _URL_RE.search(a):
            continue
        out.append({"question": q, "answer": a})
    return out


# Openers that mark a follow-up turn which only makes sense with the earlier conversation.
_FOLLOWUP_START_RE = re.compile(
    r"^(that|those|these|this|it|they|them|what about|how about|and|also|so|okay|ok|great|thanks|"
    r"thank you|sounds|cool|really|yes|no|sure|alright|nice|wow|got it|i see|then|but)\b",
    re.IGNORECASE,
)
# A question still pointing back at earlier turns ("good for that?", "does it work?").
_DANGLING_REF_RE = re.compile(r"\b(that|those|these|it|they|them|there|one)\b[^a-z]*\?$", re.IGNORECASE)
_GREETING_RE = re.compile(r"^(hi|hello|hey|good (morning|afternoon|evening))\b[\s!.,a-z]*$", re.IGNORECASE)


def _last_question(text: str) -> str:
    """Drop leading filler sentences ("That's cool. I also like X. What is Y?") -> keep from the last
    sentence that ends with '?'. Returns the text unchanged if it has no question mark."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    questions = [p for p in parts if p.endswith("?")]
    return questions[-1] if questions else text.strip()


def extract_everyday_pairs(conversations: Iterable[list[dict]], cfg: DataConfig) -> list[dict]:
    """Turn multi-turn chats into standalone single-turn Q&A pairs.

    Keeps greetings and first questions, and later questions only when they make sense alone.
    """
    out, seen = [], set()
    for messages in conversations:
        turns = [m for m in messages if m.get("role") in ("user", "assistant")]
        for i in range(len(turns) - 1):
            user, reply = turns[i], turns[i + 1]
            if user["role"] != "user" or reply["role"] != "assistant":
                continue
            raw_q = " ".join((user.get("content") or "").split())
            a = " ".join((reply.get("content") or "").split())
            if not raw_q or not a:
                continue
            is_greeting = bool(_GREETING_RE.match(raw_q))
            q = raw_q if is_greeting else _last_question(raw_q)
            if not is_greeting:
                if i > 1 and _FOLLOWUP_START_RE.match(q):
                    continue
                if i > 1 and _DANGLING_REF_RE.search(q):
                    continue
            if len(q.split()) > cfg.max_question_words or len(a.split()) > cfg.max_answer_words:
                continue
            if _URL_RE.search(q) or _URL_RE.search(a):
                continue
            key = q.lower().rstrip("?!. ")
            if key in seen:
                continue
            seen.add(key)
            out.append({"question": q, "answer": a})
    return out


def load_sft_pairs(cfg: DataConfig, log: Log = print) -> list[dict]:
    if cfg.sft_source == "dolly":
        log("downloading Dolly 15k ...")
        return filter_dolly(_load_dataset("databricks/databricks-dolly-15k", split="train"), cfg)
    if cfg.sft_source == "everyday":
        log("downloading everyday-conversations ...")
        ds = _load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
        convs = [row["messages"] for split in ds for row in ds[split]]
        return extract_everyday_pairs(convs, cfg)
    raise ValueError(f"unknown sft_source {cfg.sft_source!r}; use 'everyday' or 'dolly'")


# ---- steps --------------------------------------------------------------------------

def download(cfg: Config, paths: Paths, log: Log = print) -> dict:
    """Write data/raw/{pretrain_train,pretrain_val,sft}.jsonl."""
    raw = paths.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.runtime.seed)
    counts = {"train_docs": 0, "val_docs": 0}

    with open(raw / "pretrain_train.jsonl", "w") as f_train, open(raw / "pretrain_val.jsonl", "w") as f_val:

        def put(text: str) -> None:
            is_val = rng.random() < cfg.data.val_fraction
            (f_val if is_val else f_train).write(json.dumps({"text": text}) + "\n")
            counts["val_docs" if is_val else "train_docs"] += 1

        log("downloading TinyStories ...")
        for i, text in enumerate(iter_tinystories(cfg.data.tinystories_max_docs), 1):
            put(text)
            if i % 200_000 == 0:
                log(f"  {i:,} stories")
        if cfg.data.use_wikipedia:
            log("downloading Simple English Wikipedia ...")
            for text in iter_simple_wikipedia(cfg.data.wikipedia_max_docs, cfg.data.min_wikipedia_chars):
                put(text)

    counts["sft_pairs"] = _write_jsonl(raw / "sft.jsonl", load_sft_pairs(cfg.data, log))
    log(f"download done: {counts}")
    return counts


def train_tokenizer(cfg: Config, paths: Paths, log: Log = print) -> dict:
    raw = paths.raw_dir
    log(f"sampling {cfg.data.tokenizer_sample_docs:,} documents for the tokenizer ...")
    sample = _reservoir_sample(
        (row["text"] for row in _iter_jsonl(raw / "pretrain_train.jsonl")),
        cfg.data.tokenizer_sample_docs,
        cfg.runtime.seed,
    )
    qa_texts = [f"{r['question']} {r['answer']}" for r in _iter_jsonl(raw / "sft.jsonl")]
    log(f"training BPE tokenizer (vocab {cfg.model.vocab_size}) ...")
    tok = Tokenizer.train(iter(sample + qa_texts), vocab_size=cfg.model.vocab_size, show_progress=True)
    tok.save(paths.tokenizer_file)
    log(f"tokenizer saved: {paths.tokenizer_file} (vocab {tok.vocab_size})")
    return {"tokenizer": str(paths.tokenizer_file), "vocab_size": tok.vocab_size}


def tokenize(cfg: Config, paths: Paths, log: Log = print, batch_docs: int = 1000) -> dict:
    tok = Tokenizer.from_file(paths.tokenizer_file)
    raw = paths.raw_dir
    meta: dict[str, Any] = {"vocab_size": tok.vocab_size}

    for split in ("train", "val"):
        out = paths.tokens_dir / f"{split}.bin"
        log(f"tokenizing pretrain {split} -> {out} ...")
        with TokenWriter(out) as writer:
            texts = (row["text"] for row in _iter_jsonl(raw / f"pretrain_{split}.jsonl"))
            for batch in _batched(texts, batch_docs):
                flat: list[int] = []
                for ids in tok.encode_batch(batch):
                    flat.append(tok.bos_id)  # document boundary
                    flat.extend(ids)
                writer.write(flat)
        meta[f"pretrain_{split}_tokens"] = writer.count
        log(f"  {writer.count:,} tokens")

    rows = list(_iter_jsonl(raw / "sft.jsonl"))
    random.Random(cfg.runtime.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * cfg.data.sft_val_fraction)) if len(rows) > 1 else 0
    encoded = [tok.encode_chat(r["question"], r["answer"]) for r in rows]
    meta["sft_val_examples"] = write_sft_jsonl(paths.sft_dir / "val.jsonl", encoded[:n_val])
    meta["sft_train_examples"] = write_sft_jsonl(paths.sft_dir / "train.jsonl", encoded[n_val:])

    paths.tokens_dir.mkdir(parents=True, exist_ok=True)
    (paths.tokens_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"tokenize done: {meta}")
    return meta


def run_prepare(
    cfg: Config, paths: Paths, steps: Iterable[str] = STEPS, log: Log = print
) -> dict:
    steps = list(steps)
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown prepare step(s) {sorted(unknown)}; choose from {STEPS}")
    result: dict = {}
    if "download" in steps:
        result["download"] = download(cfg, paths, log)
    if "tokenizer" in steps:
        result["tokenizer"] = train_tokenizer(cfg, paths, log)
    if "tokenize" in steps:
        result["tokenize"] = tokenize(cfg, paths, log)
    return result
