# RunPod Serverless: training and serving

One Docker image, two endpoints, one network volume.

```
            ┌───────────────── network volume (/runpod-volume) ─────────────────┐
 Mac ──S3──▶│ data/tokens/  data/sft/  tokenizer/  checkpoints/  eval_results/  │
            └───────────▲───────────────────────────────▲───────────────────────┘
                        │ read data, write checkpoints  │ read checkpoint
              slm-train endpoint (SLM_HANDLER=train)   slm-serve endpoint (SLM_HANDLER=serve)
```

> Console labels and the S3 API change over time. If a step below doesn't match what
> you see, follow RunPod's current docs. The flow stays the same.

## 1. Build and push the image

RunPod GPUs are x86_64, but your Mac is ARM, so build for `linux/amd64`. Run from the project root:

```bash
docker buildx build --platform linux/amd64 -f worker/Dockerfile -t <registry>/<user>/slm:0.1 --push .
```

**Code-only updates** (no dependency change): build on top of the previous pushed image so the push is a few KB, not ~4 GB:

```bash
docker buildx build --platform linux/amd64 -f worker/Dockerfile.update --build-arg BASE=<registry>/<user>/slm:<old> -t <registry>/<user>/slm:<new> --load .
docker push <registry>/<user>/slm:<new>
```

Then point the endpoint at the new tag. Changing the tag also replaces every worker.

Use a **private** registry repository (Docker Hub, GHCR or similar). If it's private, add the registry credentials in RunPod (Settings → Container Registry Auth).

## 2. Create a network volume

RunPod console → Storage → Network Volume:
- **Size:** 20 GB is plenty.
- **Datacenter:** choose one that has 24 GB GPUs available **and** supports the S3 API if you want to upload from your Mac.
- **Endpoints:** both endpoints must be created in **that same datacenter**.

## 3. Get the data onto the volume

**Option A: prepare on your Mac and upload (recommended; no GPU billing).**
```bash
uv run scripts/prepare_data.py          # downloads a few GB, writes tokenizer + tokens
# Create an S3 API key in the RunPod console, then export the RUNPOD_S3_* and RUNPOD_VOLUME_ID variables (.env.example)
uv run scripts/upload_to_volume.py --dry-run
uv run scripts/upload_to_volume.py
```

**The ~100M model (`configs/small.yaml`, data version `v3`)** uses its own folders (`data/v3/`, `tokenizer/v3/`), so the tiny model's data stays as it is. It downloads ~2.3B tokens (Cosmopedia v2, FineWeb-Edu score ≥ 4, TinyStories) plus smol-smoltalk for SFT, and writes `data/v3/report.md` describing the mix. An interrupted download resumes at the unfinished source:
```bash
uv run scripts/prepare_data.py --config configs/small.yaml
uv run scripts/upload_to_volume.py --config configs/small.yaml --dry-run
uv run scripts/upload_to_volume.py --config configs/small.yaml
```

**Option B: prepare on RunPod.** After step 4, run `uv run scripts/runpod_client.py train --stage prepare`. This adds roughly 30–60 min of billed worker time.

## 4. Create the two endpoints

Serverless → New Endpoint → custom image `<registry>/<user>/slm:0.1`, network volume attached.

| Setting | `slm-train` | `slm-serve` |
|---|---|---|
| Env `SLM_HANDLER` | `train` | `serve` |
| GPU | 24 GB class (L4 / A5000 / RTX 4090) | 16–24 GB, smallest available |
| Min / max workers | 0 / **1** | 0 / small cap, e.g. 3 (cost guard) |
| Execution timeout | ~2 hours | ~60 seconds |
| Idle timeout | short (e.g. 5 s) | 5–60 s; longer means fewer cold starts but more idle billing |
| FlashBoot | optional | **on** |
| Env (optional) | `HF_TOKEN` as a RunPod **secret**, only for option B | `SLM_CHECKPOINT` if not using `/runpod-volume/checkpoints/tiny/sft/latest.pt` |

Put the endpoint IDs and your RunPod API key into `RUNPOD_TRAIN_ENDPOINT_ID`, `RUNPOD_SERVE_ENDPOINT_ID` and `RUNPOD_API_KEY` in your shell or `.env`, never in code.

## 5. Train

```bash
uv run scripts/runpod_client.py train --stage pretrain --config smoke --max-steps 50   # optional quick check, minutes
uv run scripts/runpod_client.py train --stage pretrain --config tiny                    # ~15–40 min
uv run scripts/runpod_client.py train --stage sft --config tiny                         # a few minutes
uv run scripts/runpod_client.py train --stage evaluate --config tiny
```

Worker logs (RunPod console → endpoint → Logs) show loss, tokens/sec and ETA.

- **Interruptions:** jobs resume from the latest checkpoint by default. If one times out, submit the same command again. Pass `--fresh` to start over.
- **Eval report:** written to `eval_results/` on the volume. To read it, attach the volume to a cheap CPU pod, or pass the `--stage evaluate` output JSON along (it includes the losses and the report path).

## 6. Serve

```bash
uv run scripts/runpod_client.py ask "Why is the sky blue?"
```

The first call after an idle period is a cold start (container start and model load, often 10–60 s). Later calls take well under a second.

After retraining, the serve workers pick up the new checkpoint the next time they cold-start. To force it sooner, scale the endpoint to 0 workers and back up, or redeploy.

## Security

- **The RunPod API key gives access to your whole account.** Never ship it to a browser or mobile app. Put your own backend in front of the endpoint: it holds the key (env var or secrets manager), authenticates your users, rate-limits, and calls `/runsync`.
- **Image contents:** the image contains no secrets or data. `HF_TOKEN` and other secrets go in RunPod secrets or env.
- **Serve worker:** validates every input (question ≤ 500 chars, bounded generation settings) and never logs question text.
- **Train endpoint:** accepts only a fixed allow-list of stages and configs.
- **Data:** use public or synthetic data only. **Never train on client data**; small models can memorise and repeat training text.
- **Least privilege:** the image runs as a non-root user. If training fails with `PermissionError` on `/runpod-volume`, rebuild with `--build-arg RUN_AS=root`.

## Rough cost (approximate; check RunPod's current per-second pricing)

| Item | Estimate |
|---|---|
| Full training run (24 GB GPU, ~$0.7/hr flex) | ~₹40–80 |
| Serving while idle | ₹0 (scales to zero) |
| Serving at 10k requests/day (~0.3–1 GPU-s each + cold starts) | ~₹3–6k / month |
| Network volume, 20 GB (~$0.07/GB/month) | ~₹120 / month |
