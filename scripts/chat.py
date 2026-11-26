"""Chat with a checkpoint in the terminal.

    uv run scripts/chat.py --checkpoint checkpoints/tiny/sft/latest.pt
"""

import argparse

from slm.config import Paths
from slm.inference import Engine, InputError, validate_request


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(Paths.from_env().checkpoint_file("tiny", "sft")))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=120)
    args = p.parse_args()

    engine = Engine.from_checkpoint(args.checkpoint)
    print(f"loaded {args.checkpoint} on {engine.device.type} (step {engine.step}). Type 'exit' to quit.")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            req = validate_request(
                {"question": question, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens}
            )
        except InputError as e:
            print(f"(invalid input: {e})")
            continue
        print("slm>", engine.answer(req)["answer"])


if __name__ == "__main__":
    main()
