"""RunPod Serverless handler: answer one question per job.

Job input:  {"question": str, "max_new_tokens"?: int, "temperature"?: float, "top_p"?: float}
Output:     {"answer": str, "tokens": int, "device": str}   or   {"error": str}

Local test:  SLM_CHECKPOINT=checkpoints/tiny/sft/latest.pt uv run worker/serve_handler.py --rp_serve_api
"""

from __future__ import annotations

import logging
import os

from slm.inference import Engine, InputError, validate_request

DEFAULT_CHECKPOINT = "/runpod-volume/checkpoints/tiny/sft/latest.pt"
logger = logging.getLogger("slm.serve")

_engine: Engine | None = None


def get_engine() -> Engine:
    """Load the model once per worker; later jobs reuse it."""
    global _engine
    if _engine is None:
        _engine = Engine.from_checkpoint(os.environ.get("SLM_CHECKPOINT", DEFAULT_CHECKPOINT))
        logger.info("model loaded on %s (step %s)", _engine.device.type, _engine.step)
    return _engine


def set_engine(engine: Engine | None) -> None:
    """For tests: inject an engine (or reset to force a reload)."""
    global _engine
    _engine = engine


def handler(job: dict) -> dict:
    try:
        req = validate_request(job.get("input"))
    except InputError as e:
        return {"error": str(e)}
    try:
        return get_engine().answer(req)
    except Exception:
        # Log the traceback for operators, but never the question text, and don't leak internals.
        logger.exception("generation failed")
        return {"error": "internal error"}


if __name__ == "__main__":
    import runpod

    logging.basicConfig(level=logging.INFO)
    get_engine()  # load before accepting jobs, so the first request isn't slower
    runpod.serverless.start({"handler": handler})
