"""Data preparation: download + filter -> train tokenizer -> tokenize -> data report.

Steps can be run separately (see STEPS). Output layout is defined by slm.config.Paths
(pointed at the config's data version with Paths.for_config).
Only public datasets are used; never put client or production data in here.

Pretraining text is written per source (raw/src_<name>.jsonl) with a `.done.json` marker
holding that source's statistics, so an interrupted download resumes at the unfinished source.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from slm.config import Config, DataConfig, Paths
from slm.data import TokenWriter, write_sft_jsonl
from slm.sources import SOURCES, SourceStats, _load_dataset, clean_text, retry
from slm.tokenizer import Tokenizer

STEPS = ("download", "tokenizer", "tokenize")
Log = Callable[[str], None]

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_SPACES_BEFORE_NEWLINE_RE = re.compile(r"[ \t]+\n")
SFT_FILE = "sft.jsonl"
STATS_FILE = "stats.json"


# ---- helpers ------------------------------------------------------------------------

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


def _quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    s = sorted(values)
    return {f"p{p}": s[min(len(s) - 1, len(s) * p // 100)] for p in (10, 50, 90, 99)}


def source_file(paths: Paths, name: str) -> Path:
    return paths.raw_dir / f"src_{name}.jsonl"


def _done_file(paths: Paths, name: str) -> Path:
    return paths.raw_dir / f"src_{name}.done.json"


# ---- SFT sources ----------------------------------------------------------------------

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


# smol-smoltalk subsets a small chat model can't use: code, long-document tasks, tool calls, maths proofs.
SMOLTALK_DROP_SOURCES = frozenset({
    "self-oss-instruct", "longalign", "smol-summarize-20k", "smol-summarize-5k", "smollm-rewrite-30k",
    "explore-instruct-rewrite", "apigen-80k", "metamathqa-50k", "numina-cot-100k",
})


def _clean_answer(text: str) -> str:
    """Keep line breaks (lists, paragraphs) but drop trailing spaces and runs of blank lines."""
    return clean_text(_SPACES_BEFORE_NEWLINE_RE.sub("\n", text.replace("\r\n", "\n")))


def extract_smoltalk_pairs(rows: Iterable[dict], cfg: DataConfig) -> list[dict]:
    """First user->assistant exchange of each conversation, filtered to short, code-free answers."""
    out, seen = [], set()
    for row in rows:
        source = row.get("source") or "?"
        if source in SMOLTALK_DROP_SOURCES:
            continue
        turns = [m for m in (row.get("messages") or []) if m.get("role") != "system"]
        if len(turns) < 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
            continue
        q = " ".join((turns[0].get("content") or "").split())
        a = _clean_answer(turns[1].get("content") or "")
        if not q or not a or "```" in a:
            continue
        if len(q.split()) > cfg.max_question_words or len(a.split()) > cfg.max_answer_words:
            continue
        if _URL_RE.search(q) or _URL_RE.search(a):
            continue
        key = q.lower().rstrip("?!. ")
        if key in seen:
            continue
        seen.add(key)
        out.append({"question": q, "answer": a, "source": source})
    return out


def _everyday_pairs(cfg: DataConfig) -> list[dict]:
    ds = _load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
    convs = [row["messages"] for split in ds for row in ds[split]]
    return extract_everyday_pairs(convs, cfg)


def load_sft_pairs(cfg: DataConfig, log: Log = print) -> list[dict]:
    if cfg.sft_source == "dolly":
        log("downloading Dolly 15k ...")
        return filter_dolly(_load_dataset("databricks/databricks-dolly-15k", split="train"), cfg)
    if cfg.sft_source == "everyday":
        log("downloading everyday-conversations ...")
        return _everyday_pairs(cfg)
    if cfg.sft_source == "smoltalk":
        log("downloading smol-smoltalk + everyday-conversations ...")
        pairs = extract_smoltalk_pairs(_load_dataset("HuggingFaceTB/smol-smoltalk", split="train"), cfg)
        seen = {p["question"].lower().rstrip("?!. ") for p in pairs}
        for p in _everyday_pairs(cfg):  # greetings and small talk
            if p["question"].lower().rstrip("?!. ") not in seen:
                pairs.append({**p, "source": "everyday-conversations"})
        return pairs
    raise ValueError(f"unknown sft_source {cfg.sft_source!r}")


def sft_stats(pairs: list[dict]) -> dict[str, Any]:
    return {
        "pairs": len(pairs),
        "by_source": dict(Counter(p.get("source", "-") for p in pairs).most_common()),
        "question_words": _quantiles([len(p["question"].split()) for p in pairs]),
        "answer_words": _quantiles([len(p["answer"].split()) for p in pairs]),
    }


# ---- steps --------------------------------------------------------------------------

def download_source(name: str, target_tokens: int | None, cfg: Config, paths: Paths, log: Log) -> dict:
    """Write raw/src_<name>.jsonl up to the source's character budget. Skips if already complete."""
    out, done = source_file(paths, name), _done_file(paths, name)
    if done.exists() and out.exists():
        stats = json.loads(done.read_text())
        if stats.get("target_tokens") == target_tokens:
            log(f"[{name}] already downloaded ({stats['docs']:,} docs, {stats['chars']:,} chars); skipping")
            return stats
    budget = None if target_tokens is None else int(target_tokens * cfg.data.chars_per_token)
    log(f"[{name}] downloading" + (f" ~{target_tokens:,} tokens (~{budget:,} chars)" if budget else " everything"))
    stats = SourceStats(name)
    docs = SOURCES[name](cfg.data, _stable_seed(cfg.runtime.seed, name), stats, log)
    out.parent.mkdir(parents=True, exist_ok=True)
    next_log = 0
    with open(out, "w") as f:
        for text, info in docs:
            f.write(json.dumps({"text": text}) + "\n")
            stats.add(text, info)
            if stats.chars >= next_log:
                pct = f" ({100 * stats.chars / budget:.0f}%)" if budget else ""
                log(f"[{name}] {stats.docs:,} docs, {stats.chars / 1e6:,.0f}M chars{pct}")
                next_log += 100_000_000
            if budget is not None and stats.chars >= budget:
                break
    if budget is not None and stats.chars < budget:
        log(f"[{name}] WARNING: source ran out at {stats.chars:,} of {budget:,} chars")
    result = {**stats.to_dict(), "target_tokens": target_tokens, "budget_chars": budget}
    done.write_text(json.dumps(result, indent=1))
    log(f"[{name}] done: {stats.docs:,} docs, {stats.chars:,} chars")
    return result


def _stable_seed(seed: int, name: str) -> int:
    return (seed * 1_000_003 + sum(ord(c) * 31**i for i, c in enumerate(name))) & 0xFFFFFFFF


def download(cfg: Config, paths: Paths, log: Log = print) -> dict:
    """Write raw/src_<source>.jsonl for each pretraining source, raw/sft.jsonl, and raw/stats.json."""
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    sources = {name: download_source(name, tokens, cfg, paths, log) for name, tokens in cfg.data.mix().items()}
    pairs = retry(lambda: load_sft_pairs(cfg.data, log), "SFT download", log, attempts=3)
    _write_jsonl(paths.raw_dir / SFT_FILE, pairs)
    stats = {"sources": sources, "sft": sft_stats(pairs)}
    (paths.raw_dir / STATS_FILE).write_text(json.dumps(stats, indent=1))
    log(f"download done: { {n: s['docs'] for n, s in sources.items()} } docs, {len(pairs):,} SFT pairs")
    return {"docs": {n: s["docs"] for n, s in sources.items()}, "sft_pairs": len(pairs)}


def _source_names(cfg: Config, paths: Paths) -> list[str]:
    names = list(cfg.data.mix())
    missing = [str(source_file(paths, n)) for n in names if not source_file(paths, n).exists()]
    if missing:
        raise FileNotFoundError("run the download step first; missing " + ", ".join(missing))
    return names


def _iter_texts(paths: Paths, names: list[str]) -> Iterator[str]:
    for name in names:
        for row in _iter_jsonl(source_file(paths, name)):
            yield row["text"]


def train_tokenizer(cfg: Config, paths: Paths, log: Log = print) -> dict:
    names = _source_names(cfg, paths)
    data = cfg.data
    if data.tokenizer_sample_chars > 0:
        # Sample in proportion to characters, so each source shapes the vocabulary as much as it
        # shapes training (doc counts would over-weight sources with short documents).
        total = sum(_source_chars(paths, n) for n in names)
        p = min(1.0, data.tokenizer_sample_chars / max(1, total))
        rng = random.Random(cfg.runtime.seed)
        log(f"sampling ~{data.tokenizer_sample_chars:,} of {total:,} chars ({p:.1%}) for the tokenizer ...")
        sample = [t for t in _iter_texts(paths, names) if rng.random() < p]
    else:
        log(f"sampling {data.tokenizer_sample_docs:,} documents for the tokenizer ...")
        sample = _reservoir_sample(_iter_texts(paths, names), data.tokenizer_sample_docs, cfg.runtime.seed)
    qa_texts = [f"{r['question']} {r['answer']}" for r in _iter_jsonl(paths.raw_dir / SFT_FILE)]
    log(f"training BPE tokenizer (vocab {cfg.model.vocab_size}) on {len(sample):,} docs + {len(qa_texts):,} Q&A ...")
    tok = Tokenizer.train(iter(sample + qa_texts), vocab_size=cfg.model.vocab_size, show_progress=True)
    tok.save(paths.tokenizer_file)
    log(f"tokenizer saved: {paths.tokenizer_file} (vocab {tok.vocab_size})")
    return {"tokenizer": str(paths.tokenizer_file), "vocab_size": tok.vocab_size}


def _source_chars(paths: Paths, name: str) -> int:
    done = _done_file(paths, name)
    if done.exists():
        return int(json.loads(done.read_text())["chars"])
    return sum(len(t) for t in _iter_texts(paths, [name]))


def tokenize(cfg: Config, paths: Paths, log: Log = print, batch_docs: int = 2000) -> dict:
    """Tokenize every source into train.bin / val.bin (doc-level split), plus the SFT files."""
    tok = Tokenizer.from_file(paths.tokenizer_file)
    names = _source_names(cfg, paths)
    meta: dict[str, Any] = {"vocab_size": tok.vocab_size, "sources": {}}
    paths.tokens_dir.mkdir(parents=True, exist_ok=True)

    with TokenWriter(paths.tokens_dir / "train.bin") as train_w, TokenWriter(paths.tokens_dir / "val.bin") as val_w:
        for name in names:
            rng = random.Random(_stable_seed(cfg.runtime.seed, "split-" + name))
            counts = {"train_tokens": 0, "val_tokens": 0, "docs": 0}
            doc_tokens: list[int] = []
            log(f"tokenizing {name} ...")
            texts = (row["text"] for row in _iter_jsonl(source_file(paths, name)))
            for batch in _batched(texts, batch_docs):
                for ids in tok.encode_batch(batch):
                    is_val = rng.random() < cfg.data.val_fraction
                    writer = val_w if is_val else train_w
                    writer.write([tok.bos_id] + ids)  # bos marks the document boundary
                    counts["val_tokens" if is_val else "train_tokens"] += len(ids) + 1
                    counts["docs"] += 1
                    doc_tokens.append(len(ids))
                if counts["docs"] % 200_000 < batch_docs:
                    log(f"  {name}: {counts['docs']:,} docs, {counts['train_tokens']:,} train tokens")
            counts["doc_tokens"] = _quantiles(doc_tokens)
            counts["chars_per_token"] = round(_source_chars(paths, name) / max(1, sum(doc_tokens)), 3)
            meta["sources"][name] = counts
            log(f"  {name}: {counts}")
        meta["pretrain_train_tokens"] = train_w.count
        meta["pretrain_val_tokens"] = val_w.count

    rows = list(_iter_jsonl(paths.raw_dir / SFT_FILE))
    random.Random(cfg.runtime.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * cfg.data.sft_val_fraction)) if len(rows) > 1 else 0
    encoded = [tok.encode_chat(r["question"], r["answer"]) for r in rows]
    meta["sft_val_examples"] = write_sft_jsonl(paths.sft_dir / "val.jsonl", encoded[:n_val])
    meta["sft_train_examples"] = write_sft_jsonl(paths.sft_dir / "train.jsonl", encoded[n_val:])
    meta["sft_tokens"] = _quantiles([len(ids) for ids, _ in encoded])
    over = sum(len(ids) > cfg.model.context_length for ids, _ in encoded)
    meta["sft_over_context"] = over

    (paths.tokens_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    report = write_report(cfg, paths)
    log(f"tokenize done: {meta['pretrain_train_tokens']:,} train tokens; report: {report}")
    return {k: v for k, v in meta.items() if k != "sources"}


# ---- report -----------------------------------------------------------------------------

def _pct_table(counter: dict[str, int], total: int, head: str, limit: int = 12) -> list[str]:
    rows = [f"| {head} | docs | share |", "|---|---:|---:|"]
    for key, n in list(counter.items())[:limit]:
        rows.append(f"| {key} | {n:,} | {100 * n / max(1, total):.1f}% |")
    return rows + [""]


def write_report(cfg: Config, paths: Paths) -> Path:
    """Markdown summary of what the model will be trained on (sources, tokens, labels, lengths)."""
    stats_path, meta_path = paths.raw_dir / STATS_FILE, paths.tokens_dir / "meta.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"sources": {}}
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sources": {}}
    for name in cfg.data.mix():  # stats.json is only written once every source is done; fall back to markers
        if name not in stats["sources"] and _done_file(paths, name).exists():
            stats["sources"][name] = json.loads(_done_file(paths, name).read_text())

    total_train = sum(s.get("train_tokens", 0) for s in meta["sources"].values())
    lines = [f"# Training data: {cfg.data.dataset or cfg.name}", "",
             "## Pretraining mix", "",
             "| source | docs | train tokens | share | val tokens | chars/token | median doc tokens |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, m in meta["sources"].items():
        lines.append(
            f"| {name} | {m['docs']:,} | {m['train_tokens']:,} | {100 * m['train_tokens'] / max(1, total_train):.1f}% "
            f"| {m['val_tokens']:,} | {m['chars_per_token']} | {m['doc_tokens'].get('p50', '-')} |")
    lines += [f"| **total** | | **{total_train:,}** | | | | |", ""]

    for name, s in stats["sources"].items():
        lines += [f"## {name}", "",
                  f"Read {s['seen']:,} documents, kept {s['docs']:,} ({s['chars']:,} characters).", ""]
        lines += _pct_table(s["length_hist_chars"], s["docs"], "length (chars)")
        for label, counter in s.get("labels", {}).items():
            total = s["seen"] if label.endswith("_seen") else s["docs"]
            title = f"{label} (top {min(12, len(counter))} of {s['distinct'][label]:,})"
            lines += _pct_table(counter, total, title)

    sft = stats.get("sft")
    if sft:
        lines += ["## SFT pairs", "", f"{sft['pairs']:,} pairs; "
                  f"{meta.get('sft_train_examples', '?')} train / {meta.get('sft_val_examples', '?')} val; "
                  f"{meta.get('sft_over_context', '?')} longer than the context window.", ""]
        lines += _pct_table(sft["by_source"], sft["pairs"], "source")
        lines += [f"Question words: {sft['question_words']}", "", f"Answer words: {sft['answer_words']}", "",
                  f"Tokens per pair: {meta.get('sft_tokens', {})}", ""]

    report = paths.data_dir / "report.md"
    report.write_text("\n".join(lines))
    return report


def run_prepare(
    cfg: Config, paths: Paths, steps: Iterable[str] = STEPS, log: Log = print
) -> dict:
    steps = list(steps)
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown prepare step(s) {sorted(unknown)}; choose from {STEPS}")
    paths = paths.for_config(cfg)
    result: dict = {}
    if "download" in steps:
        result["download"] = download(cfg, paths, log)
    if "tokenizer" in steps:
        result["tokenizer"] = train_tokenizer(cfg, paths, log)
    if "tokenize" in steps:
        result["tokenize"] = tokenize(cfg, paths, log)
    return result


def main() -> None:
    """`python -m slm.prepare --config configs/small.yaml [--steps ...]` (used inside the RunPod image)."""
    import argparse
    import time

    from slm.config import PROJECT_ROOT, load_config

    p = argparse.ArgumentParser(description="download, train the tokenizer and tokenize")
    p.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    args = p.parse_args()
    started = time.time()

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - started) / 60:5.1f}m] {msg}", flush=True)

    run_prepare(load_config(args.config), Paths.from_env(), steps=args.steps, log=log)


if __name__ == "__main__":
    main()
