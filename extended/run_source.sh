#!/bin/zsh
# ABOUTME: Runs the two mapping passes for one source end to end with the DeepSeek judge: exports, judging, assemble,
# ABOUTME: reconcile with the predicate guard, joint re-judge of shared targets, second-judge packet export.
# SPDX-License-Identifier: Apache-2.0
set -e
setopt null_glob
cd "$(dirname "$0")"
SRC=$1; WORKERS=${2:-8}
set -a; . "${OPENROUTER_ENV_FILE:-.env.openrouter}"; set +a
RUN="uv run --project .. --env-file .env --env-file .env.verum python -W ignore"
log() { echo "[$(date +%H:%M:%S)] $SRC $*"; }
for p in a b; do
  rm -f out/$SRC/pass-$p/stage1/decisions/*.jsonl out/$SRC/pass-$p/stage2/decisions/*.jsonl
  log "stage1 export pass $p";  ${=RUN} map_schema.py $SRC stage1-export $p 1
  log "stage1 judge pass $p";   ${=RUN} judge.py $SRC $p stage1 --workers $WORKERS
  log "stage2 export pass $p";  ${=RUN} map_schema.py $SRC stage2-export $p 1
  log "stage2 judge pass $p";   ${=RUN} judge.py $SRC $p stage2 --workers $WORKERS
  log "assemble pass $p";       ${=RUN} map_schema.py $SRC assemble $p
done
log "reconcile";                ${=RUN} map_schema.py $SRC reconcile
log "joint re-judge";           ${=RUN} rejudge_shared.py $SRC --workers $WORKERS
log "second-judge export";      ${=RUN} second_judge.py $SRC export
log "done"
