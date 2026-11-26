"""Training: pretraining on raw text, then Q&A tuning (SFT). Both share one loop.

Batches are a pure function of (seed, step), so `resume=True` continues exactly where a
checkpoint left off — important on serverless workers that can time out or be retried.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from slm.checkpoint import load_checkpoint, save_checkpoint
from slm.config import Config, ModelConfig, Paths, PretrainConfig, SFTConfig
from slm.data import SFTDataset, TokenStream
from slm.device import autocast, resolve_compile, resolve_device, resolve_dtype
from slm.model import GPT, IGNORE_INDEX
from slm.tokenizer import Tokenizer

Log = Callable[[str], None]
Batch = tuple[torch.Tensor, torch.Tensor]


def lr_at(step: int, total_steps: int, peak: float, floor: float, warmup: int) -> float:
    """Linear warmup, then cosine decay from `peak` to `floor`."""
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    if total_steps <= warmup:
        return peak
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def _fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


@torch.no_grad()
def mean_loss(
    model: torch.nn.Module, batches: list[Batch], device: torch.device, dtype: torch.dtype | None
) -> float | None:
    if not batches:
        return None
    was_training = model.training
    model.eval()
    losses = []
    for x, y in batches:
        with autocast(device, dtype):
            _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss))
    model.train(was_training)
    return sum(losses) / len(losses)


def _check_model_config(ckpt: dict, cfg: ModelConfig) -> None:
    if ckpt["model_config"] != asdict(cfg):
        raise ValueError(
            "checkpoint model config does not match the current config; "
            "use the same config file the checkpoint was trained with"
        )


def require_files(*paths_needed) -> None:
    """Fail early with a clear message (e.g. when the RunPod network volume isn't attached)."""
    missing = [str(p) for p in paths_needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing input file(s): " + ", ".join(missing)
            + " — run data prep / upload first, and check the network volume is attached to this endpoint"
        )


def _check_vocab(tok: Tokenizer, cfg: ModelConfig) -> None:
    if tok.vocab_size > cfg.vocab_size:
        raise ValueError(f"tokenizer vocab {tok.vocab_size} > model vocab_size {cfg.vocab_size}")


def _run_loop(
    *,
    stage: str,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    hp: PretrainConfig | SFTConfig,
    start_step: int,
    total_steps: int,
    micro_batches: Callable[[int], list[Batch]],
    evaluate: Callable[[torch.nn.Module], float | None],
    save: Callable[[int, dict], str],
    device: torch.device,
    dtype: torch.dtype | None,
    use_compile: bool,
    log: Log,
) -> dict[str, Any]:
    result: dict[str, Any] = {"steps": total_steps, "train_loss": None, "val_loss": None, "tokens_per_sec": None}
    if start_step >= total_steps:
        log(f"[{stage}] already at step {start_step}/{total_steps}; nothing to do")
        result["checkpoint"] = save(start_step, result)
        return result

    train_model = torch.compile(model) if use_compile else model
    model.train()
    window_start, window_tokens, window_steps = time.perf_counter(), 0, 0

    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, hp.lr, hp.min_lr, hp.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batches = micro_batches(step)
        loss_sum = 0.0
        for x, y in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device, dtype):
                _, loss = train_model(x, y)
            (loss / len(batches)).backward()
            loss_sum += float(loss.detach())
            window_tokens += int((y != IGNORE_INDEX).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        window_steps += 1
        result["train_loss"] = loss_sum / len(batches)

        if done % hp.log_interval == 0 or done == total_steps:
            elapsed = max(time.perf_counter() - window_start, 1e-9)
            tok_per_sec = window_tokens / elapsed
            eta = (total_steps - done) * elapsed / window_steps
            result["tokens_per_sec"] = round(tok_per_sec, 1)
            log(
                f"[{stage}] step {done}/{total_steps} | loss {result['train_loss']:.4f} | lr {lr:.2e} "
                f"| {tok_per_sec:,.0f} tok/s | ETA {_fmt_duration(eta)}"
            )
            window_start, window_tokens, window_steps = time.perf_counter(), 0, 0

        if done % hp.eval_interval == 0 or done == total_steps:
            result["val_loss"] = evaluate(train_model)
            if result["val_loss"] is not None:
                log(f"[{stage}] step {done} | val loss {result['val_loss']:.4f} "
                    f"| ppl {math.exp(min(result['val_loss'], 20)):.1f}")

        if done % hp.ckpt_interval == 0 or done == total_steps:
            path = save(done, result)
            log(f"[{stage}] checkpoint saved: {path}")
            result["checkpoint"] = path

    return result


def _payload(stage: str, cfg: Config, model: GPT, optimizer, step: int, total: int,
             tok: Tokenizer, metrics: dict) -> dict:
    return {
        "stage": stage,
        "config_name": cfg.name,
        "model_config": asdict(cfg.model),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "total_steps": total,
        "tokenizer_json": tok.to_str(),
        "metrics": {k: (float(v) if isinstance(v, (int, float)) else None)
                    for k, v in metrics.items() if k in ("train_loss", "val_loss", "tokens_per_sec")},
    }


def pretrain(cfg: Config, paths: Paths, *, resume: bool = False, max_steps: int | None = None,
             log: Log = print) -> dict[str, Any]:
    hp = cfg.pretrain
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    use_compile = resolve_compile(cfg.runtime.compile, device)
    torch.manual_seed(cfg.runtime.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    require_files(paths.tokenizer_file, paths.tokens_dir / "train.bin", paths.tokens_dir / "val.bin")
    tok = Tokenizer.from_file(paths.tokenizer_file)
    _check_vocab(tok, cfg.model)
    train_data = TokenStream(paths.tokens_dir / "train.bin")
    val_data = TokenStream(paths.tokens_dir / "val.bin")

    model = GPT(cfg.model).to(device)
    optimizer = model.configure_optimizer(hp.weight_decay, hp.lr, (hp.beta1, hp.beta2), device.type)
    total = max_steps or hp.max_steps
    start = 0
    ckpt_path = paths.checkpoint_file(cfg.name, "pretrain")
    if resume and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        _check_model_config(ckpt, cfg.model)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = int(ckpt["step"])
        log(f"[pretrain] resumed from {ckpt_path} at step {start}")
    elif resume:
        log("[pretrain] no checkpoint found; starting fresh")

    log(f"[pretrain] {model.num_parameters():,} params | device {device.type} | "
        f"dtype {dtype or torch.float32} | compile {use_compile} | {len(train_data):,} train tokens")
    tokens_per_step = hp.batch_size * cfg.model.context_length * hp.grad_accum
    log(f"[pretrain] {tokens_per_step:,} tokens/step x {total:,} steps = {tokens_per_step * total:,} tokens")

    ctx, seed = cfg.model.context_length, cfg.runtime.seed

    def micro_batches(step: int) -> list[Batch]:
        rng = np.random.default_rng([seed, step])
        return [train_data.get_batch(hp.batch_size, ctx, rng) for _ in range(hp.grad_accum)]

    val_rng_seed = [seed, 2**31 - 1]

    def evaluate(m: torch.nn.Module) -> float | None:
        rng = np.random.default_rng(val_rng_seed)  # same val windows every time
        batches = [val_data.get_batch(hp.batch_size, ctx, rng) for _ in range(hp.eval_batches)]
        return mean_loss(m, batches, device, dtype)

    def save(step: int, metrics: dict) -> str:
        save_checkpoint(ckpt_path, _payload("pretrain", cfg, model, optimizer, step, total, tok, metrics))
        return str(ckpt_path)

    result = _run_loop(stage="pretrain", model=model, optimizer=optimizer, hp=hp, start_step=start,
                       total_steps=total, micro_batches=micro_batches, evaluate=evaluate, save=save,
                       device=device, dtype=dtype, use_compile=use_compile, log=log)
    return {"stage": "pretrain", **result}


def sft(cfg: Config, paths: Paths, *, resume: bool = False, max_steps: int | None = None,
        log: Log = print) -> dict[str, Any]:
    hp = cfg.sft
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    use_compile = resolve_compile(cfg.runtime.compile, device)
    torch.manual_seed(cfg.runtime.seed)

    ctx = cfg.model.context_length
    require_files(paths.sft_dir / "train.jsonl")
    train_ds = SFTDataset.from_jsonl(paths.sft_dir / "train.jsonl", ctx)
    val_path = paths.sft_dir / "val.jsonl"
    val_ds = SFTDataset.from_jsonl(val_path, ctx) if val_path.exists() else SFTDataset([], ctx)
    if len(train_ds) == 0:
        raise ValueError("no SFT training examples fit the context window")

    model = GPT(cfg.model).to(device)
    optimizer = model.configure_optimizer(hp.weight_decay, hp.lr, (hp.beta1, hp.beta2), device.type)
    ckpt_path = paths.checkpoint_file(cfg.name, "sft")
    start = 0
    if resume and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        _check_model_config(ckpt, cfg.model)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = int(ckpt["step"])
        log(f"[sft] resumed from {ckpt_path} at step {start}")
    else:
        base_path = paths.checkpoint_file(cfg.name, "pretrain")
        if not base_path.exists():
            raise FileNotFoundError(f"run pretraining first: {base_path} not found")
        ckpt = load_checkpoint(base_path, map_location=device)
        _check_model_config(ckpt, cfg.model)
        model.load_state_dict(ckpt["model"])
        log(f"[sft] starting from pretrained weights {base_path} (step {ckpt['step']})")
    tok = Tokenizer.from_str(ckpt["tokenizer_json"])  # always the tokenizer the weights were trained with

    steps_per_epoch = math.ceil(len(train_ds) / hp.batch_size)
    total = max_steps or hp.epochs * steps_per_epoch
    seed = cfg.runtime.seed
    log(f"[sft] {len(train_ds):,} train / {len(val_ds):,} val examples | {total} steps | device {device.type}")

    def micro_batches(step: int) -> list[Batch]:
        epoch, i = divmod(step, steps_per_epoch)
        order = np.random.default_rng([seed, epoch]).permutation(len(train_ds))
        return [train_ds.batch(order[i * hp.batch_size : (i + 1) * hp.batch_size], tok.pad_id)]

    def evaluate(m: torch.nn.Module) -> float | None:
        batches = [val_ds.batch(range(i, min(i + hp.batch_size, len(val_ds))), tok.pad_id)
                   for i in range(0, len(val_ds), hp.batch_size)]
        return mean_loss(m, batches, device, dtype)

    def save(step: int, metrics: dict) -> str:
        save_checkpoint(ckpt_path, _payload("sft", cfg, model, optimizer, step, total, tok, metrics))
        return str(ckpt_path)

    result = _run_loop(stage="sft", model=model, optimizer=optimizer, hp=hp, start_step=start,
                       total_steps=total, micro_batches=micro_batches, evaluate=evaluate, save=save,
                       device=device, dtype=dtype, use_compile=use_compile, log=log)
    return {"stage": "sft", **result}
