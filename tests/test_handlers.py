"""RunPod handlers: input validation, plus a full pretrain -> sft -> evaluate -> serve run on CPU."""

import pytest

from slm.config import Paths
from slm.data import TokenWriter, write_sft_jsonl
from tests.conftest import QA_PAIRS, synthetic_corpus
from worker import serve_handler, train_handler


@pytest.mark.parametrize(
    "inp",
    [
        None,
        {},
        {"stage": "bogus"},
        {"stage": "pretrain", "config": "../../etc/passwd"},
        {"stage": "pretrain", "config": "huge"},
        {"stage": "pretrain", "extra": 1},
        {"stage": "pretrain", "max_steps": 0},
        {"stage": "pretrain", "max_steps": 10**9},
        {"stage": "pretrain", "max_steps": "5"},
        {"stage": "pretrain", "resume": "yes"},
    ],
)
def test_train_handler_rejects_bad_input(inp):
    assert "error" in train_handler.handler({"input": inp})


def test_train_handler_defaults():
    params = train_handler.parse_job_input({"stage": "sft"})
    assert params == {"stage": "sft", "config": "tiny", "resume": True, "max_steps": None}


def test_serve_handler_rejects_bad_input():
    assert "error" in serve_handler.handler({"input": {"question": ""}})
    assert "error" in serve_handler.handler({"input": "not an object"})


@pytest.fixture
def data_root(tmp_path, tokenizer, monkeypatch):
    """A volume-like directory with tokenizer, token files and SFT data — all synthetic."""
    paths = Paths(tmp_path)
    tokenizer.save(paths.tokenizer_file)
    docs = synthetic_corpus()
    for split, chunk in (("train", docs[:500]), ("val", docs[500:])):
        with TokenWriter(paths.tokens_dir / f"{split}.bin") as w:
            for ids in tokenizer.encode_batch(chunk):
                w.write([tokenizer.bos_id] + ids)
    examples = [tokenizer.encode_chat(q, a) for q, a in QA_PAIRS]
    write_sft_jsonl(paths.sft_dir / "train.jsonl", examples * 4)
    write_sft_jsonl(paths.sft_dir / "val.jsonl", examples[:2])
    monkeypatch.setenv("SLM_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / ".hf_cache"))
    return paths


def test_end_to_end_train_and_serve(data_root, monkeypatch):
    out = train_handler.handler({"input": {"stage": "pretrain", "config": "smoke", "max_steps": 3}})
    assert "error" not in out, out
    assert out["result"]["steps"] == 3
    assert data_root.checkpoint_file("smoke", "pretrain").is_file()

    # Resuming a finished run is a no-op, not an error.
    again = train_handler.handler({"input": {"stage": "pretrain", "config": "smoke", "max_steps": 3}})
    assert "error" not in again, again

    out = train_handler.handler({"input": {"stage": "sft", "config": "smoke", "max_steps": 2}})
    assert "error" not in out, out
    sft_ckpt = data_root.checkpoint_file("smoke", "sft")
    assert sft_ckpt.is_file()

    out = train_handler.handler({"input": {"stage": "evaluate", "config": "smoke"}})
    assert "error" not in out, out
    assert out["result"]["sft_val_loss"] is not None

    monkeypatch.setenv("SLM_CHECKPOINT", str(sft_ckpt))
    serve_handler.set_engine(None)
    try:
        res = serve_handler.handler({"input": {"question": "Why is the sky blue?", "max_new_tokens": 5}})
        assert "answer" in res and res["tokens"] <= 5
    finally:
        serve_handler.set_engine(None)
