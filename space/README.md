---
title: Tiny SLM
emoji: 🐣
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: A 14M-parameter language model trained from scratch
---

# Tiny SLM

A ~14M-parameter GPT-style model (6 layers, d=384, RoPE, RMSNorm, SwiGLU) trained from scratch as a learning project.

- **Pretraining:** TinyStories + Simple English Wikipedia (~524M tokens)
- **Q&A tuning:** HuggingFaceTB/everyday-conversations-llama3.1-2k
- Runs on CPU. Answers are short and frequently wrong — it's a toy model.

Training data licenses: TinyStories (CDLA-Sharing-1.0), Simple English Wikipedia (CC BY-SA), everyday-conversations (Apache-2.0).
