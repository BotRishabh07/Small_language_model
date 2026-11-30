"""Talk to the RunPod Serverless endpoints.

    uv run scripts/runpod_client.py train --stage pretrain --config tiny
    uv run scripts/runpod_client.py train --stage sft --config tiny
    uv run scripts/runpod_client.py train --stage evaluate --config tiny
    uv run scripts/runpod_client.py train --stage pretrain --config small --time-limit 50   # one segment
    uv run scripts/runpod_client.py ask "Why is the sky blue?"
    uv run scripts/runpod_client.py status <job-id> --endpoint train

Environment: RUNPOD_API_KEY, RUNPOD_TRAIN_ENDPOINT_ID, RUNPOD_SERVE_ENDPOINT_ID.
The API key is account-wide: keep it on your machine / backend, never in a browser or app.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

API_BASE = "https://api.runpod.ai/v2"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"environment variable {name} is not set")
    return value


def _endpoint_id(which: str) -> str:
    value = _env("RUNPOD_TRAIN_ENDPOINT_ID" if which == "train" else "RUNPOD_SERVE_ENDPOINT_ID")
    if not _ID_RE.match(value):
        sys.exit("endpoint id has unexpected characters")
    return value


def _call(method: str, url: str, body: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {_env('RUNPOD_API_KEY')}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"RunPod API error {e.code}: {e.read().decode(errors='replace')[:500]}")


def _wait(endpoint: str, job_id: str, poll_seconds: float) -> dict:
    if not _ID_RE.match(job_id):
        sys.exit("job id has unexpected characters")
    last = None
    while True:
        res = _call("GET", f"{API_BASE}/{endpoint}/status/{job_id}")
        status = res.get("status")
        if status != last:
            print(f"[{time.strftime('%H:%M:%S')}] {status}")
            last = status
        if status in TERMINAL:
            return res
        time.sleep(poll_seconds)


def _print_result(res: dict) -> None:
    print(json.dumps(res.get("output", res), indent=2))
    if res.get("status") != "COMPLETED":
        sys.exit(1)


def cmd_train(args: argparse.Namespace) -> None:
    endpoint = _endpoint_id("train")
    job_input = {"stage": args.stage, "config": args.config, "resume": not args.fresh}
    if args.max_steps:
        job_input["max_steps"] = args.max_steps
    if args.time_limit:
        job_input["time_limit_minutes"] = args.time_limit
    res = _call("POST", f"{API_BASE}/{endpoint}/run", {"input": job_input})
    print(f"submitted job {res['id']}: {job_input}")
    _print_result(_wait(endpoint, res["id"], poll_seconds=20))


def cmd_ask(args: argparse.Namespace) -> None:
    endpoint = _endpoint_id("serve")
    job_input = {"question": args.question, "max_new_tokens": args.max_new_tokens, "temperature": args.temperature}
    res = _call("POST", f"{API_BASE}/{endpoint}/runsync", {"input": job_input})
    if res.get("status") not in TERMINAL:  # cold start: runsync may return before the job finishes
        res = _wait(endpoint, res["id"], poll_seconds=2)
    output = res.get("output") or {}
    if res.get("status") == "COMPLETED" and "answer" in output:
        print(output["answer"])
    else:
        _print_result(res)


def cmd_status(args: argparse.Namespace) -> None:
    res = _call("GET", f"{API_BASE}/{_endpoint_id(args.endpoint)}/status/{args.job_id}")
    print(json.dumps(res, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="run a training stage on the train endpoint and wait")
    t.add_argument("--stage", required=True, choices=["prepare", "pretrain", "sft", "evaluate"])
    t.add_argument("--config", default="tiny", choices=["tiny", "smoke", "small"])
    t.add_argument("--max-steps", type=int, help="override the total steps (changes the LR schedule)")
    t.add_argument("--time-limit", type=float, metavar="MIN",
                   help="stop after MIN minutes with a checkpoint; resubmit to continue (same schedule)")
    t.add_argument("--fresh", action="store_true", help="ignore existing checkpoints (default: resume)")
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("ask", help="ask the serve endpoint a question")
    a.add_argument("question")
    a.add_argument("--max-new-tokens", type=int, default=120)
    a.add_argument("--temperature", type=float, default=0.7)
    a.set_defaults(func=cmd_ask)

    s = sub.add_parser("status", help="show a job's status")
    s.add_argument("job_id")
    s.add_argument("--endpoint", choices=["train", "serve"], default="train")
    s.set_defaults(func=cmd_status)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
