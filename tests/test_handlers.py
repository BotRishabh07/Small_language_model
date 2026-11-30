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
        {"stage": "pretrain", "time_limit_minutes": 0},
        {"stage": "pretrain", "time_limit_minutes": 500},
        {"stage": "pretrain", "time_limit_minutes": "50"},
        {"stage": "pretrain", "config": "small", "time_limit_minutes": True},
    ],
)
def test_train_handler_rejects_bad_input(inp):
    assert "error" in train_handler.handler({"input": inp})


def test_train_handler_defaults():
    params = train_handler.parse_job_input({"stage": "sft"})
    assert params == {"stage": "sft", "config": "tiny", "resume": True, "max_steps": None, "time_limit_minutes": None}
    params = train_handler.parse_job_input({"stage": "pretrain", "config": "small", "time_limit_minutes": 50})
    assert params["config"] == "small" and params["time_limit_minutes"] == 50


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


def test_time_limited_segments_match_one_run(data_root):
    """Stopping on the time limit and resuming must give the same model as training straight through."""
    import torch

    from slm.checkpoint import load_checkpoint
    from slm.config import PROJECT_ROOT, load_config
    from slm.train import pretrain

    cfg = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    ckpt = data_root.checkpoint_file("smoke", "pretrain")

    straight = pretrain(cfg, data_root, resume=False, max_steps=4, log=lambda m: None)
    assert straight["stopped_early"] is False and straight["step"] == 4
    expected = load_checkpoint(ckpt, map_location="cpu")["model"]

    first = pretrain(cfg, data_root, resume=False, max_steps=4, time_limit_minutes=1e-9, log=lambda m: None)
    assert first["stopped_early"] is True and first["step"] == 1
    assert load_checkpoint(ckpt, map_location="cpu")["step"] == 1
    rest = pretrain(cfg, data_root, resume=True, max_steps=4, log=lambda m: None)
    assert rest["stopped_early"] is False and rest["step"] == 4

    resumed = load_checkpoint(ckpt, map_location="cpu")["model"]
    for name, tensor in expected.items():
        assert torch.allclose(tensor, resumed[name], atol=1e-6), name


def test_pretrain_logs_text_samples(data_root):
    from slm.config import PROJECT_ROOT, load_config
    from slm.train import SAMPLE_PROMPTS, pretrain

    lines: list[str] = []
    pretrain(load_config(PROJECT_ROOT / "configs" / "smoke.yaml"), data_root, max_steps=2, log=lines.append)
    samples = [line for line in lines if line.startswith("[sample]")]
    assert len(samples) == len(SAMPLE_PROMPTS)  # final step always evaluates, then samples
    assert all(any(prompt in line for prompt in SAMPLE_PROMPTS) for line in samples)


def test_sft_grad_accum_splits_batches_and_trains(data_root):
    """grad_accum > 1 runs the same number of optimizer steps on smaller micro-batches."""
    import dataclasses

    from slm.config import PROJECT_ROOT, load_config
    from slm.train import pretrain, sft

    cfg = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    pretrain(cfg, data_root, max_steps=2, log=lambda m: None)
    cfg = dataclasses.replace(cfg, sft=dataclasses.replace(cfg.sft, batch_size=4, grad_accum=2))
    out = sft(cfg, data_root, max_steps=2, log=lambda m: None)
    assert out["step"] == 2 and out["train_loss"] is not None and out["val_loss"] is not None
