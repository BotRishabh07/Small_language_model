"""RunPod Serverless handler: run one training stage per job.

Job input:  {"stage": "prepare"|"pretrain"|"sft"|"evaluate", "config": "tiny"|"smoke"|"small",
             "resume"?: bool, "max_steps"?: int, "time_limit_minutes"?: number}
"time_limit_minutes" makes a pretrain/sft job save a checkpoint and return early (stopped_early: true)
once that much time has passed, so long runs go in segments that each stay under the endpoint timeout.
Reads and writes only under SLM_DATA_ROOT (the network volume, /runpod-volume).
"""

from __future__ import annotations

import logging
import os

# Variable-length SFT batches fragment the CUDA allocator; expandable segments avoid spurious OOMs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
from typing import Any

from slm.config import Paths, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "tiny": PROJECT_ROOT / "configs" / "tiny.yaml",
    "smoke": PROJECT_ROOT / "configs" / "smoke.yaml",
    "small": PROJECT_ROOT / "configs" / "small.yaml",
}
STAGES = ("prepare", "pretrain", "sft", "evaluate")
MAX_STEPS_LIMIT = 100_000
MAX_TIME_LIMIT_MINUTES = 110  # endpoint execution timeout is 2 h; leave room for start-up and the final save
DEFAULT_DATA_ROOT = "/runpod-volume"
_FIELDS = {"stage", "config", "resume", "max_steps", "time_limit_minutes"}

logger = logging.getLogger("slm.train")


class JobError(ValueError):
    pass


def parse_job_input(inp: Any) -> dict[str, Any]:
    """Allow-list validation: fixed stage/config names, bounded numbers, no other keys."""
    if not isinstance(inp, dict):
        raise JobError("input must be a JSON object")
    if set(inp) - _FIELDS:
        raise JobError(f"unknown field(s); allowed fields are: {', '.join(sorted(_FIELDS))}")
    stage = inp.get("stage")
    if stage not in STAGES:
        raise JobError(f"'stage' must be one of {STAGES}")
    config = inp.get("config", "tiny")
    if config not in CONFIGS:
        raise JobError(f"'config' must be one of {tuple(CONFIGS)}")
    resume = inp.get("resume", True)
    if not isinstance(resume, bool):
        raise JobError("'resume' must be true or false")
    max_steps = inp.get("max_steps")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= MAX_STEPS_LIMIT
    ):
        raise JobError(f"'max_steps' must be an integer between 1 and {MAX_STEPS_LIMIT}")
    limit = inp.get("time_limit_minutes")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 1 <= limit <= MAX_TIME_LIMIT_MINUTES
    ):
        raise JobError(f"'time_limit_minutes' must be a number between 1 and {MAX_TIME_LIMIT_MINUTES}")
    return {"stage": stage, "config": config, "resume": resume, "max_steps": max_steps, "time_limit_minutes": limit}


def run_stage(params: dict[str, Any], paths: Paths) -> dict[str, Any]:
    cfg = load_config(CONFIGS[params["config"]])
    log = logger.info
    stage = params["stage"]
    if stage == "prepare":
        from slm.prepare import run_prepare

        return run_prepare(cfg, paths, log=log)
    if stage == "pretrain":
        from slm.train import pretrain

        return pretrain(cfg, paths, resume=params["resume"], max_steps=params["max_steps"],
                        time_limit_minutes=params["time_limit_minutes"], log=log)
    if stage == "sft":
        from slm.train import sft

        return sft(cfg, paths, resume=params["resume"], max_steps=params["max_steps"],
                   time_limit_minutes=params["time_limit_minutes"], log=log)
    from slm.evaluate import evaluate

    return evaluate(cfg, paths, log=log)


def handler(job: dict) -> dict:
    try:
        params = parse_job_input(job.get("input"))
    except JobError as e:
        return {"error": str(e)}
    paths = Paths(Path(os.environ.get("SLM_DATA_ROOT", DEFAULT_DATA_ROOT)))
    os.environ.setdefault("HF_HOME", str(paths.root / ".hf_cache"))  # keep dataset cache on the volume
    logger.info("job: %s (data root %s)", params, paths.root)
    try:
        result = run_stage(params, paths)
    except Exception as e:  # training errors contain no user data; return them for debugging
        logger.exception("stage %s failed", params["stage"])
        return {"error": f"{type(e).__name__}: {e}"}
    return {"stage": params["stage"], "config": params["config"], "result": result}


def log_volume_status() -> None:
    """At startup, say whether the network volume and the training inputs are visible."""
    paths = Paths(Path(os.environ.get("SLM_DATA_ROOT", DEFAULT_DATA_ROOT)))
    if not paths.root.is_dir():
        logger.warning("data root %s does not exist: is the network volume attached?", paths.root)
        return
    for name, cfg_path in CONFIGS.items():
        data = paths.for_config(load_config(cfg_path))
        for p in (data.tokenizer_file, data.tokens_dir / "train.bin", data.sft_dir / "train.jsonl"):
            logger.info("[%s] %s %s", name, "found  " if p.is_file() else "MISSING", p)


if __name__ == "__main__":
    import runpod

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log_volume_status()
    runpod.serverless.start({"handler": handler})
