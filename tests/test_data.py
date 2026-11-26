import numpy as np
import pytest

from slm.data import (
    SFTDataset,
    TokenStream,
    TokenWriter,
    collate_sft,
    make_sft_example,
    read_sft_jsonl,
    write_sft_jsonl,
)
from slm.model import IGNORE_INDEX
from slm.prepare import extract_everyday_pairs, filter_dolly
from slm.config import DataConfig


def test_sft_loss_mask_covers_prompt_only(tokenizer):
    ids, n_prompt = tokenizer.encode_chat("What do cats like?", "Cats like to sleep.")
    x, y = make_sft_example(ids, n_prompt, context_length=64)
    assert x == ids[:-1]
    for i, target in enumerate(y):
        if i < n_prompt - 1:
            assert target == IGNORE_INDEX  # predicting a prompt token: no loss
        else:
            assert target == ids[i + 1]  # predicting an answer token (or <|end|>)
    assert y[-1] == tokenizer.end_id


def test_sft_example_dropped_when_no_answer_fits(tokenizer):
    ids, n_prompt = tokenizer.encode_chat("What do cats like?", "Cats like to sleep.")
    assert make_sft_example(ids, n_prompt, context_length=n_prompt - 1) is None


def test_collate_pads_inputs_and_targets():
    X, Y = collate_sft([([1, 2, 3], [2, 3, 4]), ([5], [6])], pad_id=0)
    assert X.tolist() == [[1, 2, 3], [5, 0, 0]]
    assert Y.tolist() == [[2, 3, 4], [6, IGNORE_INDEX, IGNORE_INDEX]]


def test_sft_jsonl_roundtrip(tokenizer, tmp_path):
    records = [tokenizer.encode_chat("Why do dogs bark?", "To say hello.")]
    write_sft_jsonl(tmp_path / "train.jsonl", records)
    assert read_sft_jsonl(tmp_path / "train.jsonl") == records
    ds = SFTDataset.from_jsonl(tmp_path / "train.jsonl", context_length=64)
    X, Y = ds.batch([0], tokenizer.pad_id)
    assert X.shape == Y.shape


def test_token_stream_batches_are_shifted(tmp_path):
    with TokenWriter(tmp_path / "t.bin") as w:
        w.write(list(range(1000)))
    stream = TokenStream(tmp_path / "t.bin")
    x, y = stream.get_batch(4, 16, np.random.default_rng(0))
    assert x.shape == (4, 16)
    assert (y == x + 1).all()


def test_token_writer_rejects_out_of_range_ids(tmp_path):
    with TokenWriter(tmp_path / "t.bin") as w, pytest.raises(ValueError):
        w.write([70_000])


def test_filter_dolly():
    rows = [
        {"category": "open_qa", "instruction": "Why is grass green?", "context": "", "response": "Because of chlorophyll."},
        {"category": "open_qa", "instruction": "Q", "context": "some passage", "response": "A"},
        {"category": "summarization", "instruction": "Q", "context": "", "response": "A"},
        {"category": "general_qa", "instruction": "Link?", "context": "", "response": "See https://example.com"},
        {"category": "general_qa", "instruction": "Long?", "context": "", "response": "word " * 200},
    ]
    assert filter_dolly(rows, DataConfig()) == [
        {"question": "Why is grass green?", "answer": "Because of chlorophyll."}
    ]


def test_extract_everyday_pairs_keeps_standalone_questions():
    conv = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": "I like music. What is a good song to relax to?"},
        {"role": "assistant", "content": "Soft piano music is great for relaxing."},
        {"role": "user", "content": "That sounds good. What about for running?"},
        {"role": "assistant", "content": "Upbeat pop songs work well for running."},
        {"role": "user", "content": "Cool. Is it bad to run with it?"},
        {"role": "assistant", "content": "No, it is fine."},
        {"role": "user", "content": "How do birds fly?"},
        {"role": "assistant", "content": "Birds flap their wings to push air down and lift up."},
    ]
    pairs = extract_everyday_pairs([conv, conv], DataConfig())
    assert pairs == [
        {"question": "Hi", "answer": "Hello! How can I help you today?"},
        {"question": "What is a good song to relax to?", "answer": "Soft piano music is great for relaxing."},
        {"question": "How do birds fly?", "answer": "Birds flap their wings to push air down and lift up."},
    ]  # follow-ups dropped, filler sentence stripped, duplicate conversation deduped
