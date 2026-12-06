#!/usr/bin/env bash
# Re-run the whole frozen experiment on GDELT English + Translingual events (configs/translingual.yaml).
# Needs both streams downloaded first:
#   uv run python -m cooplink.data.download                       # English (done for the main run)
#   uv run python -m cooplink.data.download --stream translation  # Translingual
# Resumable: forecast steps skip origins that already have output.
set -euo pipefail
cd "$(dirname "$0")/.."
C=configs/translingual.yaml
mkdir -p data/translingual/raw data/translingual/processed data/translingual/forecasts outputs/translingual
log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "combine streams";   uv run python -m cooplink.data.download --combine --config $C
log "clean";             uv run python -m cooplink.data.clean --config $C
log "cohort and panel";  uv run python -m cooplink.data.panel --config $C
log "examples";          uv run python -m cooplink.tasks --config $C
for v in count_only count_only_119 graph; do
  log "timestral $v";    uv run python -m cooplink.models.timestral_forecast --variant $v --config $C
done
for m in arima prophet; do
  log "$m";              uv run python -m cooplink.models.classical --model $m --workers 4 --config $C
done
log "evaluate validation"; uv run python -m cooplink.evaluate --config $C
log "figures validation";  uv run python -m cooplink.figures --config $C
log "DONE (test year not scored; run: uv run python -m cooplink.evaluate --config $C --split test --final)"
