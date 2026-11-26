"""Local HTTP API over slm.inference — for development, or hosting outside RunPod.

Run:  SLM_API_KEY=... uv run uvicorn serve.app:create_app --factory --port 8000
"""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request as HTTPRequest, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from slm.config import Paths
from slm.inference import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_NEW_TOKENS,
    MAX_QUESTION_CHARS,
    TEMPERATURE_RANGE,
    TOP_P_RANGE,
    Engine,
    InputError,
    validate_request,
)


class GenerateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=TEMPERATURE_RANGE[0], le=TEMPERATURE_RANGE[1])
    top_p: float = Field(default=DEFAULT_TOP_P, ge=TOP_P_RANGE[0], le=TOP_P_RANGE[1])


class RateLimiter:
    """In-memory sliding window per client. Fine for one process; use a gateway for real traffic."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


def create_app(engine: Engine | None = None) -> FastAPI:
    api_key = os.environ.get("SLM_API_KEY", "")
    no_auth = os.environ.get("SLM_DEV_NO_AUTH") == "1"
    if not api_key and not no_auth:
        raise RuntimeError("Set SLM_API_KEY (or SLM_DEV_NO_AUTH=1 for local development only).")
    limiter = RateLimiter(int(os.environ.get("SLM_RATE_LIMIT_PER_MIN", "30")))
    state: dict[str, Engine | None] = {"engine": engine}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["engine"] is None:
            default = Paths.from_env().checkpoint_file("tiny", "sft")
            state["engine"] = Engine.from_checkpoint(os.environ.get("SLM_CHECKPOINT", default))
        yield

    app = FastAPI(title="SLM", lifespan=lifespan, docs_url="/docs" if no_auth else None, redoc_url=None)
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(key: str | None = Depends(key_header)) -> None:
        if no_auth:
            return
        if not key or not hmac.compare_digest(key.encode(), api_key.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    @app.get("/health")
    def health() -> dict:
        eng = state["engine"]
        return {"status": "ok" if eng else "loading", "device": eng.device.type if eng else None}

    @app.post("/generate", dependencies=[Depends(require_key)])
    def generate(body: GenerateBody, request: HTTPRequest) -> dict:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")
        try:
            req = validate_request(body.model_dump())
        except InputError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from None
        return state["engine"].answer(req)

    return app
