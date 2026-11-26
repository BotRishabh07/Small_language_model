from dataclasses import asdict

import pytest
import torch
from fastapi.testclient import TestClient

from slm.checkpoint import save_checkpoint
from slm.inference import MAX_QUESTION_CHARS, Engine, InputError, Request, validate_request
from slm.model import GPT


@pytest.fixture
def engine(small_config, tokenizer) -> Engine:
    torch.manual_seed(0)
    return Engine(GPT(small_config), tokenizer, torch.device("cpu"))


def test_validate_defaults():
    req = validate_request({"question": "  Why is the sky blue?  "})
    assert req == Request(question="Why is the sky blue?")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "just a string",
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 42},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": "hi", "extra": 1},
        {"question": "hi", "max_new_tokens": 0},
        {"question": "hi", "max_new_tokens": 201},
        {"question": "hi", "max_new_tokens": True},
        {"question": "hi", "max_new_tokens": 5.5},
        {"question": "hi", "temperature": 0.0},
        {"question": "hi", "temperature": 3},
        {"question": "hi", "temperature": "hot"},
        {"question": "hi", "top_p": 0.0},
    ],
)
def test_validate_rejects_bad_input(payload):
    with pytest.raises(InputError):
        validate_request(payload)


def test_error_messages_do_not_echo_input():
    with pytest.raises(InputError) as exc:
        validate_request({"question": "hi", "SECRET_FIELD_NAME": 1})
    assert "SECRET_FIELD_NAME" not in str(exc.value)


def test_engine_answers(engine):
    out = engine.answer(Request("Why is the sky blue?", max_new_tokens=5), seed=1)
    assert set(out) == {"answer", "tokens", "device"}
    assert out["tokens"] <= 5 and out["device"] == "cpu"
    assert engine.answer(Request("Why is the sky blue?", max_new_tokens=5), seed=1) == out


def test_engine_from_checkpoint(engine, small_config, tokenizer, tmp_path):
    path = tmp_path / "ckpt" / "latest.pt"
    save_checkpoint(path, {
        "model_config": asdict(small_config),
        "model": engine.model.state_dict(),
        "tokenizer_json": tokenizer.to_str(),
        "step": 7,
    })
    loaded = Engine.from_checkpoint(path)
    assert loaded.step == 7
    req = Request("What is the sun?", max_new_tokens=6)
    assert loaded.answer(req, seed=3) == engine.answer(req, seed=3)


def test_engine_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        Engine.from_checkpoint(tmp_path / "nope.pt")


# ---- local FastAPI app ----------------------------------------------------------------

def _client(engine, monkeypatch, **env) -> TestClient:
    from serve.app import create_app

    monkeypatch.setenv("SLM_API_KEY", "test-key")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return TestClient(create_app(engine))


def test_app_requires_api_key_config(engine, monkeypatch):
    from serve.app import create_app

    monkeypatch.delenv("SLM_API_KEY", raising=False)
    monkeypatch.delenv("SLM_DEV_NO_AUTH", raising=False)
    with pytest.raises(RuntimeError):
        create_app(engine)


def test_app_auth_validation_and_answer(engine, monkeypatch):
    with _client(engine, monkeypatch) as client:
        assert client.get("/health").json() == {"status": "ok", "device": "cpu"}
        body = {"question": "Why is the sky blue?", "max_new_tokens": 4}
        assert client.post("/generate", json=body).status_code == 401
        assert client.post("/generate", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        ok = {"X-API-Key": "test-key"}
        assert client.post("/generate", json={**body, "extra": 1}, headers=ok).status_code == 422
        assert client.post("/generate", json={**body, "temperature": 9}, headers=ok).status_code == 422
        res = client.post("/generate", json=body, headers=ok)
        assert res.status_code == 200 and "answer" in res.json()


def test_app_rate_limit(engine, monkeypatch):
    with _client(engine, monkeypatch, SLM_RATE_LIMIT_PER_MIN="2") as client:
        body, ok = {"question": "Hi?", "max_new_tokens": 1}, {"X-API-Key": "test-key"}
        codes = [client.post("/generate", json=body, headers=ok).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
