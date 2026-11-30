"""Upload locally prepared data to a RunPod network volume via its S3-compatible API.

Uploads the tokenizer, token files and SFT data (≈1 GB for tiny, ≈4.5 GB for small) so GPU workers don't spend
billed time on data prep. Credentials come from environment variables only:

    RUNPOD_S3_ACCESS_KEY, RUNPOD_S3_SECRET_KEY   S3 API key created in the RunPod console
    RUNPOD_S3_ENDPOINT                           e.g. https://s3api-<datacenter>.runpod.io
    RUNPOD_S3_REGION                             the datacenter id, e.g. <datacenter>
    RUNPOD_VOLUME_ID                             the network volume id (used as the bucket)

    uv run scripts/upload_to_volume.py --dry-run
    uv run scripts/upload_to_volume.py
    uv run scripts/upload_to_volume.py --config configs/small.yaml   # the 100M model's data (data/v3)

If your datacenter doesn't offer the S3 API, run the `prepare` stage on the train endpoint instead.
"""

import argparse
import os
import sys
from pathlib import Path

from slm.config import PROJECT_ROOT, Paths, load_config


def files_to_upload(paths: Paths) -> list[Path]:
    wanted = [
        paths.tokenizer_file,
        paths.tokens_dir / "train.bin",
        paths.tokens_dir / "val.bin",
        paths.tokens_dir / "meta.json",
        paths.sft_dir / "train.jsonl",
        paths.sft_dir / "val.jsonl",
    ]
    missing = [str(p) for p in wanted if not p.is_file()]
    if missing:
        sys.exit("missing files (run scripts/prepare_data.py first):\n  " + "\n  ".join(missing))
    report = paths.data_dir / "report.md"  # optional: older data versions have none
    return wanted + [report] if report.is_file() else wanted


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"environment variable {name} is not set")
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="list what would be uploaded")
    p.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "tiny.yaml"),
                   help="config whose data version to upload")
    args = p.parse_args()

    paths = Paths.from_env().for_config(load_config(args.config))
    files = files_to_upload(paths)
    keys = [f.relative_to(paths.root).as_posix() for f in files]
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    for key in keys:
        print(f"  {key}")
    print(f"{len(files)} files, {total_mb:,.1f} MB")
    if args.dry_run:
        return

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=_env("RUNPOD_S3_ENDPOINT"),
        region_name=_env("RUNPOD_S3_REGION"),
        aws_access_key_id=_env("RUNPOD_S3_ACCESS_KEY"),
        aws_secret_access_key=_env("RUNPOD_S3_SECRET_KEY"),
    )
    bucket = _env("RUNPOD_VOLUME_ID")
    for f, key in zip(files, keys):
        print(f"uploading {key} ...")
        s3.upload_file(str(f), bucket, key)
    print("done")


if __name__ == "__main__":
    main()
