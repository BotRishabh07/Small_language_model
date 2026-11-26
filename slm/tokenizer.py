"""Byte-level BPE tokenizer (Hugging Face `tokenizers`) plus the chat template.

Chat format:  <|bos|> <|user|> {question} <|assistant|> {answer} <|end|>
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

PAD = "<|pad|>"
BOS = "<|bos|>"
END = "<|end|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
SPECIAL_TOKENS = [PAD, BOS, END, USER, ASSISTANT]


def strip_special(text: str) -> str:
    """Remove special-token strings from untrusted text so users can't inject <|end|> etc."""
    previous = None
    while previous != text:  # loop: removing one can reveal another ("<|e<|end|>nd|>")
        previous = text
        for token in SPECIAL_TOKENS:
            text = text.replace(token, "")
    return text


class Tokenizer:
    def __init__(self, hf: HFTokenizer) -> None:
        self._tk = hf
        ids = {t: hf.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in ids.items() if i is None]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens: {missing}")
        self.pad_id: int = ids[PAD]
        self.bos_id: int = ids[BOS]
        self.end_id: int = ids[END]
        self.user_id: int = ids[USER]
        self.assistant_id: int = ids[ASSISTANT]

    # ---- construction / persistence -------------------------------------------------
    @classmethod
    def train(
        cls,
        texts: Iterable[str] | Iterator[str],
        vocab_size: int,
        min_frequency: int = 2,
        show_progress: bool = False,
    ) -> "Tokenizer":
        tk = HFTokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tk.train_from_iterator(texts, trainer=trainer)
        return cls(tk)

    @classmethod
    def from_file(cls, path: str | Path) -> "Tokenizer":
        return cls(HFTokenizer.from_file(str(path)))

    @classmethod
    def from_str(cls, data: str) -> "Tokenizer":
        return cls(HFTokenizer.from_str(data))

    def to_str(self) -> str:
        return self._tk.to_str()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tk.save(str(path))

    # ---- encoding -------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(strip_special(text), add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encodings = self._tk.encode_batch([strip_special(t) for t in texts], add_special_tokens=False)
        return [e.ids for e in encodings]

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids, skip_special_tokens=True)

    def encode_chat(self, question: str, answer: str | None = None) -> tuple[list[int], int]:
        """Token ids for one exchange, and the prompt length (tokens before the answer).

        With answer=None this is the prompt to generate from.
        """
        prompt = [self.bos_id, self.user_id] + self.encode(" " + question.strip()) + [self.assistant_id]
        if answer is None:
            return prompt, len(prompt)
        return prompt + self.encode(" " + answer.strip()) + [self.end_id], len(prompt)
