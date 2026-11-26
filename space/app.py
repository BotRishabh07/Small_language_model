"""Hugging Face Space: chat with a tiny (~14M parameter) language model trained from scratch."""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr

from slm.inference import Engine, InputError, validate_request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("slm.space")

engine = Engine.from_checkpoint(Path(__file__).parent / "model.pt", device="cpu")

DESCRIPTION = """A **13.8M-parameter** GPT-style model trained from scratch on TinyStories + Simple English
Wikipedia, then tuned on simple everyday Q&A. It is a learning experiment: answers are short and
**often wrong or made up**. Each question is answered on its own (no memory of earlier messages)."""


def respond(message: str, history: list, temperature: float) -> str:
    try:
        req = validate_request({"question": message, "temperature": temperature, "max_new_tokens": 120})
    except InputError as e:
        return f"(invalid input: {e})"
    try:
        return engine.answer(req)["answer"] or "(no answer)"
    except Exception:
        logger.exception("generation failed")  # never log the question text
        return "(something went wrong, please try again)"


demo = gr.ChatInterface(
    fn=respond,
    title="Tiny SLM",
    description=DESCRIPTION,
    additional_inputs=[
        gr.Slider(0.1, 1.5, value=0.3, step=0.1, label="Temperature (lower = more focused)"),
    ],
    examples=[
        ["Why do birds build nests?", 0.3],
        ["How do I make a friend?", 0.3],
        ["What is a volcano?", 0.3],
    ],
)

if __name__ == "__main__":
    demo.launch()
