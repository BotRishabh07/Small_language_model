#!/bin/sh
# Data prep on a RunPod CPU pod (fast datacenter network, no upload from a laptop).
#
# Works on the pod's local container disk (the raw text is ~9 GB, too much to keep on the
# 20 GB network volume), then copies only what training needs onto the volume:
#   data/<dataset>/{tokens,sft,report.md,raw/stats.json} and tokenizer/<dataset>/tokenizer.json
# Finally it prints PREP_DONE (or PREP_FAILED) and sleeps, so the container is not restarted
# and the run repeated; stop the pod once the line appears.
#
# Pod env: PREP_CONFIG (default configs/small.yaml), VOLUME (default /runpod-volume).
set -u
CONFIG="${PREP_CONFIG:-configs/small.yaml}"
VOLUME="${VOLUME:-/runpod-volume}"
WORK=/tmp/slm-work
# Run the code next to this script: /app in the image, or a copy uploaded to the volume
# (then start the pod with PYTHONPATH set to that copy).
cd "$(dirname "$0")/.."

run() {
  set -e
  DATASET=$(python -c "from slm.config import load_config; print(load_config('$CONFIG').data.dataset)")
  [ -n "$DATASET" ] || { echo "config has no data.dataset; refusing to write the legacy layout"; return 1; }
  [ -d "$VOLUME" ] || { echo "network volume not mounted at $VOLUME"; return 1; }
  # Fail now, not after an hour of prep, if this user can't write the outputs.
  mkdir -p "$VOLUME/data/$DATASET" "$VOLUME/tokenizer/$DATASET"
  touch "$VOLUME/data/$DATASET/.write_test" && rm "$VOLUME/data/$DATASET/.write_test"
  mkdir -p "$WORK"
  echo "prep: config=$CONFIG dataset=$DATASET work=$WORK volume=$VOLUME"
  df -h "$WORK" "$VOLUME" || true

  SLM_DATA_ROOT="$WORK" HF_HOME="$WORK/.hf_cache" python -u -m slm.prepare --config "$CONFIG"

  SRC="$WORK/data/$DATASET"
  DST="$VOLUME/data/$DATASET"
  echo "copying outputs to $DST ..."
  mkdir -p "$DST/raw" "$VOLUME/tokenizer/$DATASET"
  cp -r "$SRC/tokens" "$SRC/sft" "$DST/"
  cp "$SRC/report.md" "$DST/"
  cp "$SRC/raw/stats.json" "$DST/raw/"
  cp "$WORK/tokenizer/$DATASET/tokenizer.json" "$VOLUME/tokenizer/$DATASET/"
  ls -la "$DST/tokens" "$DST/sft"
  cat "$DST/report.md"
}

if (run); then echo "PREP_DONE"; else echo "PREP_FAILED"; fi
exec sleep infinity
