"""Data preparation: config validation, data-version layout, SFT filtering, and an offline end-to-end run."""

import json

import numpy as np
import pytest

from slm import prepare, sources
from slm.config import PROJECT_ROOT, Config, DataConfig, ModelConfig, Paths, load_config
from slm.model import GPT
from tests.conftest import QA_PAIRS, synthetic_corpus


def test_small_config_is_about_100m_params():
    cfg = load_config(PROJECT_ROOT / "configs" / "small.yaml")
    assert 95e6 < GPT(cfg.model).num_parameters() < 105e6
    assert cfg.data.dataset == "v3"
    assert set(cfg.data.mix()) == {"cosmopedia", "fineweb_edu", "tinystories"}


def test_legacy_mix_when_unset():
    assert DataConfig(use_wikipedia=True).mix() == {"tinystories": None, "simple_wikipedia": None}
    assert DataConfig(use_wikipedia=False).mix() == {"tinystories": None}


@pytest.mark.parametrize("kwargs", [
    {"pretrain_mix": {"common_crawl_raw": 10}},
    {"pretrain_mix": {"cosmopedia": -5}},
    {"pretrain_mix": {}},
    {"dataset": "../escape"},
    {"sft_source": "nope"},
    {"rowgroup_fraction": 0},
])
def test_data_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        DataConfig(**kwargs)


def test_paths_for_data_version(tmp_path):
    legacy = Paths(tmp_path)
    assert legacy.tokens_dir == tmp_path / "data" / "tokens"
    assert legacy.tokenizer_file == tmp_path / "tokenizer" / "tokenizer.json"
    v3 = legacy.for_config(Config(name="x", data=DataConfig(dataset="v3")))
    assert v3.tokens_dir == tmp_path / "data" / "v3" / "tokens"
    assert v3.raw_dir == tmp_path / "data" / "v3" / "raw"
    assert v3.tokenizer_file == tmp_path / "tokenizer" / "v3" / "tokenizer.json"
    assert v3.checkpoint_file("small", "sft") == legacy.checkpoint_file("small", "sft")


def _chat(source, *turns):
    roles = ["user", "assistant"] * len(turns)
    return {"source": source, "messages": [{"role": r, "content": c} for r, c in zip(roles, turns)]}


def test_extract_smoltalk_pairs_filters():
    cfg = DataConfig(max_question_words=20, max_answer_words=30)
    rows = [
        _chat("smol-magpie-ultra-short", "What is rain?", "Rain is water.\n\n\n\n* falls  \n* from clouds"),
        _chat("smol-magpie-ultra-short", "what is rain", "Duplicate question."),
        _chat("self-oss-instruct", "Write a function", "def f(): pass"),       # dropped source
        _chat("openhermes-50k", "Show code", "```python\nprint(1)\n```"),       # code fence
        _chat("openhermes-50k", "Explain everything", "word " * 40),            # answer too long
        _chat("openhermes-50k", "Where?", "See https://example.com"),           # URL
        {"source": "openhermes-50k", "messages": [{"role": "system", "content": "be nice"},
                                                  {"role": "user", "content": "Why is ice cold?"},
                                                  {"role": "assistant", "content": "It has little heat."}]},
    ]
    pairs = prepare.extract_smoltalk_pairs(rows, cfg)
    assert pairs == [
        {"question": "What is rain?", "answer": "Rain is water.\n\n* falls\n* from clouds",
         "source": "smol-magpie-ultra-short"},
        {"question": "Why is ice cold?", "answer": "It has little heat.", "source": "openhermes-50k"},
    ]


@pytest.fixture
def fake_sources(monkeypatch):
    """Replace the network sources with synthetic ones and count how often each is read."""
    calls = {"a": 0, "b": 0}
    docs = synthetic_corpus(n=400)

    def make(name, labels):
        def iterate(cfg, seed, stats, log):
            calls[name] += 1
            for i, text in enumerate(docs):
                stats.seen += 1
                yield text, {"kind": labels[i % len(labels)]}
        return iterate

    monkeypatch.setitem(sources.SOURCES, "a", make("a", ["x", "y"]))
    monkeypatch.setitem(sources.SOURCES, "b", make("b", ["z"]))
    monkeypatch.setattr(prepare, "SOURCES", sources.SOURCES)
    monkeypatch.setattr("slm.config.PRETRAIN_SOURCES", ("a", "b"))
    pairs = [{"question": q, "answer": a, "source": "test"} for q, a in QA_PAIRS]
    monkeypatch.setattr(prepare, "load_sft_pairs", lambda cfg, log=print: pairs)
    return calls


def test_prepare_end_to_end_offline(tmp_path, fake_sources):
    cfg = Config(
        name="t",
        model=ModelConfig(vocab_size=400, n_layer=1, n_head=2, d_model=16, mlp_hidden=32, context_length=64),
        data=DataConfig(dataset="vt", pretrain_mix={"a": 2000, "b": None}, chars_per_token=4.0,
                        val_fraction=0.1, tokenizer_sample_chars=20_000, sft_val_fraction=0.2),
    )
    root = Paths(tmp_path)
    prepare.run_prepare(cfg, root, log=lambda m: None)
    paths = root.for_config(cfg)

    stats = json.loads((paths.raw_dir / "stats.json").read_text())
    a, b = stats["sources"]["a"], stats["sources"]["b"]
    n_docs = len(synthetic_corpus(n=400))
    assert 8000 <= a["chars"] < 8000 + 200 and a["docs"] < n_docs  # stopped at the 2000-token budget
    assert b["docs"] == n_docs  # null budget: everything
    assert a["labels"]["kind"] == {"x": (a["docs"] + 1) // 2, "y": a["docs"] // 2}

    meta = json.loads((paths.tokens_dir / "meta.json").read_text())
    train = np.memmap(paths.tokens_dir / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(paths.tokens_dir / "val.bin", dtype=np.uint16, mode="r")
    assert len(train) == meta["pretrain_train_tokens"] == sum(s["train_tokens"] for s in meta["sources"].values())
    assert len(val) == meta["pretrain_val_tokens"] > 0
    assert meta["sources"]["a"]["docs"] == a["docs"]
    assert meta["sft_train_examples"] + meta["sft_val_examples"] == len(QA_PAIRS)
    report = (paths.data_dir / "report.md").read_text()
    assert "| a |" in report and "kind" in report and "SFT pairs" in report

    # Re-running resumes: finished sources are not downloaded again.
    prepare.run_prepare(cfg, root, steps=["download"], log=lambda m: None)
    assert fake_sources == {"a": 1, "b": 1}


def test_fineweb_edu_reads_score_from_metadata(monkeypatch):
    """Rows shaped like smollm-corpus/fineweb-edu-dedup: score and url sit inside `metadata`."""
    rows = [
        {"text": "Photosynthesis turns light into sugar.", "metadata": {"int_score": 4, "url": "https://www.bio.edu/a"}},
        {"text": "Buy cheap shoes now.", "metadata": {"int_score": 2, "url": "https://shop.com/x"}},
        {"text": "Volcanoes form at plate edges.", "metadata": {"int_score": 5, "url": "http://geo.org.uk/v"}},
        {"text": "No score here.", "metadata": {}},
    ]
    monkeypatch.setattr(sources, "iter_parquet_rows", lambda *a, **k: iter(rows))
    stats = sources.SourceStats("fineweb_edu")
    docs = list(sources.iter_fineweb_edu(DataConfig(min_int_score=4), 0, stats, lambda m: None))
    assert [t for t, _ in docs] == ["Photosynthesis turns light into sugar.", "Volcanoes form at plate edges."]
    assert docs[0][1] == {"int_score": 4, "domain": "bio.edu", "tld": "edu"}
    assert stats.seen == 4 and stats.labels["int_score_seen"] == {"4": 1, "2": 1, "5": 1, "None": 1}
