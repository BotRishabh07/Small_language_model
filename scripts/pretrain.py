"""Pretrain locally (use the smoke config on the Mac; real training runs on RunPod).

    uv run scripts/pretrain.py --config configs/smoke.yaml --max-steps 50
"""

import argparse

from slm.config import Paths, load_config
from slm.train import pretrain


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/smoke.yaml")
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--max-steps", type=int, default=None, help="override the configured number of steps")
    args = p.parse_args()
    pretrain(load_config(args.config), Paths.from_env(), resume=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
