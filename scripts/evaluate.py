"""Evaluate a checkpoint: val loss/perplexity + answers to eval/prompts.txt, written to eval_results/.

    uv run scripts/evaluate.py --config configs/smoke.yaml --stage sft
"""

import argparse

from slm.config import Paths, load_config
from slm.evaluate import DEFAULT_PROMPTS, evaluate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/smoke.yaml")
    p.add_argument("--stage", choices=["pretrain", "sft"], default="sft")
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    args = p.parse_args()
    evaluate(load_config(args.config), Paths.from_env(), stage=args.stage, prompts_file=args.prompts)


if __name__ == "__main__":
    main()
