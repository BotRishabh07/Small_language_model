# Tiny SLM: a 14M-parameter language model, trained from scratch

**Live demo and technical report: [tiny-slm.vercel.app](https://tiny-slm.vercel.app)**

A 13.8M-parameter decoder-only transformer (Llama-style: RoPE, RMSNorm, SwiGLU, tied embeddings),
pretrained from random weights on 524M tokens of TinyStories + Simple English Wikipedia, instruction-tuned
on everyday conversations, and served on scale-to-zero GPUs. Every stage (tokenizer, pretraining,
SFT, evaluation, serving) is implemented here in small, readable PyTorch. Total GPU spend: under $1.

> It's a toy model: answers are grammatical and usually on topic, but **facts are often wrong**.

## Results

| | v1 | v2 (current) |
|---|---|---|
| Pretraining data | TinyStories | TinyStories + Simple English Wikipedia (550M train tokens) |
| SFT data / schedule | Dolly-15k subset · 3 epochs @ 1e-4 | everyday-conversations (4,803 pairs) · 2 epochs @ 6e-5 |
| Base validation loss | 1.535 | 1.728 |
| SFT validation loss / perplexity | 4.12 / 61.6 | **2.89 / 18.0** |
| Forgetting (base val loss after SFT) | +0.27 | **+0.16** |

Each version has its own tokenizer and validation set, so the losses are only indicative. Full
answers to 50 fixed prompts are in [`eval_results/`](eval_results).

**Pretraining:** 8,000 steps × 65,536 tokens on 1× RTX 4090 (bf16, 482k tokens/s, 18.7 min).
AdamW (0.9, 0.95), weight decay 0.1, learning rate 6e-4 with 500-step warmup and cosine decay to 6e-5.

## Layout

| Path | What it is |
|---|---|
| `configs/tiny.yaml` | The model and training recipe: 6 layers, d=384, 6 heads, ctx 512, vocab 8192 |
| `configs/smoke.yaml` | A ~0.6M-param config for tests and quick checks |
| `slm/model.py` | Transformer (RoPE, RMSNorm, SwiGLU, tied embeddings) and sampling |
| `slm/tokenizer.py` | Byte-level BPE + chat template `<\|user\|> … <\|assistant\|> … <\|end\|>` |
| `slm/prepare.py` | Download + filter datasets → train tokenizer → tokenize |
| `slm/train.py` | Pretraining and SFT loops (deterministic batches, resumable checkpoints) |
| `slm/inference.py` | Input validation + load-once generation engine |
| `slm/evaluate.py` | Validation loss / perplexity + answers to `eval/prompts.txt` |
| `worker/` | Container image and RunPod Serverless handlers (`train` / `serve`) |
| `web/` | The Vercel site: static report + two functions that proxy questions to the GPU endpoint |
| `serve/app.py` | Optional local FastAPI server |
| `space/` | Gradio app bundle (for Hugging Face Spaces) |
| `scripts/` | CLI entry points (prepare, train, chat, upload, RunPod client) |
| `docs/runpod.md` | Step-by-step RunPod setup |

## Quick start

```bash
uv sync                      # Python 3.12 + dependencies
uv run pytest                # tests use tiny random models; no downloads
```

```bash
uv run scripts/prepare_data.py                                        # downloads ~3 GB of public data
uv run scripts/pretrain.py --config configs/smoke.yaml --max-steps 50
uv run scripts/sft.py --config configs/smoke.yaml
uv run scripts/chat.py --checkpoint checkpoints/smoke/sft/latest.pt
```

Full-size training runs as serverless GPU jobs; see [docs/runpod.md](docs/runpod.md).

## Data and licenses

| Dataset | Used for | License |
|---|---|---|
| `roneneldan/TinyStories` | pretraining | CDLA-Sharing-1.0 |
| `wikimedia/wikipedia` (`20231101.simple`, articles ≥ 200 chars) | pretraining | CC BY-SA 3.0 / GFDL |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | instruction tuning (v2) | Apache-2.0 |
| `databricks/databricks-dolly-15k` | instruction tuning (v1) | CC BY-SA 3.0 |

Only public data is used.

## Secrets

All credentials are read from environment variables (see `.env.example`); `.env` is gitignored and
nothing secret is committed or baked into the container image.

## License

Code is released under the [Apache-2.0 license](LICENSE). Datasets keep their own licenses (above).
