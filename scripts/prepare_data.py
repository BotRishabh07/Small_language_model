"""Download public datasets, train the tokenizer and tokenize — locally on the Mac (CPU work, free).

    uv run scripts/prepare_data.py                       # all steps
    uv run scripts/prepare_data.py --steps tokenize      # just one step
"""

import argparse

from slm.config import PROJECT_ROOT, Paths, load_config
from slm.prepare import STEPS, run_prepare


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    args = p.parse_args()
    run_prepare(load_config(args.config), Paths.from_env(), steps=args.steps)


if __name__ == "__main__":
    main()
