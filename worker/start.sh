#!/bin/sh
# Container entrypoint: SLM_HANDLER picks which RunPod handler this endpoint runs.
set -eu
case "${SLM_HANDLER:-serve}" in
  serve) exec python -u worker/serve_handler.py "$@" ;;
  train) exec python -u worker/train_handler.py "$@" ;;
  *) echo "SLM_HANDLER must be 'serve' or 'train'" >&2; exit 1 ;;
esac
