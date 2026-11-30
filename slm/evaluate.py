"""Evaluate a checkpoint: validation loss / perplexity plus answers to a fixed prompt set."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from slm.config import PROJECT_ROOT, Config, Paths
from slm.data import SFTDataset, TokenStream
from slm.inference import Engine, Request
from slm.train import mean_loss

DEFAULT_PROMPTS = PROJECT_ROOT / "eval" / "prompts.txt"
Log = Callable[[str], None]


def load_prompts(path: str | Path) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _ppl(loss: float | None) -> float | None:
    return None if loss is None else math.exp(min(loss, 20))


def evaluate(cfg: Config, paths: Paths, *, stage: str = "sft", prompts_file: str | Path = DEFAULT_PROMPTS,
             log: Log = print) -> dict[str, Any]:
    paths = paths.for_config(cfg)
    ckpt_path = paths.checkpoint_file(cfg.name, stage)
    engine = Engine.from_checkpoint(ckpt_path, device=cfg.runtime.device)
    ev, ctx = cfg.evaluate, cfg.model.context_length
    result: dict[str, Any] = {"checkpoint": str(ckpt_path), "step": engine.step}

    val_bin = paths.tokens_dir / "val.bin"
    if val_bin.exists():
        rng = np.random.default_rng([cfg.runtime.seed, 7])
        data = TokenStream(val_bin)
        batches = [data.get_batch(cfg.pretrain.batch_size, ctx, rng) for _ in range(ev.val_batches)]
        result["pretrain_val_loss"] = mean_loss(engine.model, batches, engine.device, engine.dtype)
        result["pretrain_val_ppl"] = _ppl(result["pretrain_val_loss"])

    sft_val = paths.sft_dir / "val.jsonl"
    if sft_val.exists():
        ds = SFTDataset.from_jsonl(sft_val, ctx)
        bs = cfg.sft.batch_size
        batches = [ds.batch(range(i, min(i + bs, len(ds))), engine.tokenizer.pad_id) for i in range(0, len(ds), bs)]
        result["sft_val_loss"] = mean_loss(engine.model, batches, engine.device, engine.dtype)
        result["sft_val_ppl"] = _ppl(result["sft_val_loss"])

    prompts = load_prompts(prompts_file)
    log(f"[evaluate] answering {len(prompts)} prompts ...")
    started = time.perf_counter()
    rows = []
    for i, question in enumerate(prompts):
        req = Request(question, ev.max_new_tokens, ev.temperature, ev.top_p)
        rows.append((question, engine.answer(req, seed=ev.seed + i)["answer"]))
    result["seconds_per_answer"] = round((time.perf_counter() - started) / max(1, len(prompts)), 3)

    report = paths.eval_dir / f"{cfg.name}-{stage}-step{engine.step}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Eval: {cfg.name} / {stage} / step {engine.step}", ""]
    for key in ("pretrain_val_loss", "pretrain_val_ppl", "sft_val_loss", "sft_val_ppl", "seconds_per_answer"):
        if result.get(key) is not None:
            lines.append(f"- **{key}**: {result[key]:.4f}")
    lines.append("")
    for question, answer in rows:
        lines += [f"**Q:** {question}", "", f"**A:** {answer or '_(empty)_'}", ""]
    report.write_text("\n".join(lines))
    result["report"] = str(report)
    log(f"[evaluate] {result}")
    return result
