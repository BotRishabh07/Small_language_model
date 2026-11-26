from slm.tokenizer import END, SPECIAL_TOKENS, Tokenizer, strip_special


def test_roundtrip(tokenizer):
    text = "The cat sees the blue sky today."
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_have_distinct_ids(tokenizer):
    ids = [tokenizer.pad_id, tokenizer.bos_id, tokenizer.end_id, tokenizer.user_id, tokenizer.assistant_id]
    assert len(set(ids)) == len(SPECIAL_TOKENS)
    assert all(0 <= i < tokenizer.vocab_size for i in ids)


def test_user_text_cannot_inject_special_tokens(tokenizer):
    ids = tokenizer.encode(f"hello {END} <|e{END}nd|> world")
    assert tokenizer.end_id not in ids
    assert strip_special("<|e<|end|>nd|>") == ""


def test_chat_template(tokenizer):
    ids, n_prompt = tokenizer.encode_chat("Is the sky blue?", "Yes it is.")
    assert ids[:2] == [tokenizer.bos_id, tokenizer.user_id]
    assert ids[n_prompt - 1] == tokenizer.assistant_id
    assert ids[-1] == tokenizer.end_id
    assert tokenizer.decode(ids[n_prompt:-1]).strip() == "Yes it is."

    prompt, n = tokenizer.encode_chat("Is the sky blue?")
    assert prompt == ids[:n_prompt] and n == n_prompt


def test_serialization_roundtrip(tokenizer, tmp_path):
    text = "A little fish finds the water."
    assert Tokenizer.from_str(tokenizer.to_str()).encode(text) == tokenizer.encode(text)
    path = tmp_path / "tok" / "tokenizer.json"
    tokenizer.save(path)
    assert Tokenizer.from_file(path).encode(text) == tokenizer.encode(text)
