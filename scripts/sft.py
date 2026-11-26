"""Q&A-tune a pretrained checkpoint locally.

    uv run scripts/sft.py --config configs/smoke.yaml
"""

import argparse

from slm.config import Paths, load_config
from slm.train import sft


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/smoke.yaml")
    p.add_argument("--resume", action="store_true", help="continue from the latest SFT checkpoint")
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args()
    sft(load_config(args.config), Paths.from_env(), resume=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
