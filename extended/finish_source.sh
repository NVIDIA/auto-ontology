#!/bin/zsh
# ABOUTME: Completes a source after run_source.sh: judges any packets that failed (the judge resumes by key), then
# ABOUTME: assembles, reconciles, re-judges shared targets and exports the second-judge packets again.
# SPDX-License-Identifier: Apache-2.0
set -e
setopt null_glob
cd "$(dirname "$0")"
SRC=$1; WORKERS=${2:-8}
set -a; . "${OPENROUTER_ENV_FILE:-.env.openrouter}"; set +a
RUN="uv run --project .. --env-file .env --env-file .env.verum python -W ignore"
log() { echo "[$(date +%H:%M:%S)] $SRC $*"; }
for p in a b; do
  for st in stage1 stage2; do
    rm -f out/$SRC/pass-$p/$st/decisions/failures.txt
    log "re-judge missing $p $st"; ${=RUN} judge.py $SRC $p $st --workers $WORKERS --chunk 20
  done
  log "assemble pass $p"; ${=RUN} map_schema.py $SRC assemble $p
done
log "reconcile";           ${=RUN} map_schema.py $SRC reconcile
log "joint re-judge";      ${=RUN} rejudge_shared.py $SRC --workers $WORKERS
log "second-judge export"; ${=RUN} second_judge.py $SRC export
log "done"
