#!/usr/bin/env bash
# Bounded, unattended pilot run: trains Method A and Method D on synthetic
# data, evaluates both, writes results/RESULTS.md, then commits and pushes.
# Wall-clock is capped per method so this cannot run indefinitely on a
# laptop GPU overnight. ponytail: fixed time budget instead of a real
# scheduler/queue; raise MINUTES_PER_METHOD or split into more methods if
# this ever needs to run unattended across multiple nights.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
MINUTES_PER_METHOD="${MINUTES_PER_METHOD:-30}"

log() { echo "[run_overnight $(date '+%H:%M:%S')] $*"; }

log "smoke test"
"$PY" tests/test_physcot3d.py

for method in A D; do
    log "training method $method (budget ${MINUTES_PER_METHOD}m)"
    "$PY" -m physcot3d.train --method "$method" --minutes "$MINUTES_PER_METHOD"
    log "evaluating method $method"
    "$PY" -m physcot3d.evaluate --method "$method"
done

log "writing report"
"$PY" -m physcot3d.report

log "committing and pushing"
git add -A
if git diff --cached --quiet; then
    log "no changes to commit"
else
    git commit -m "Overnight pilot run: Method A vs Method D synthetic benchmark results"
    git push
fi

log "done"
