#!/bin/zsh
# ABOUTME: Runs the two mapping passes for one value-unit source (pass A = Auto Ontology vectors on :3011, pass B = BM25),
# ABOUTME: judges both with the DeepSeek judge, assembles, reconciles and exports the second-judge packets.
# SPDX-License-Identifier: Apache-2.0
set -e
cd "$(dirname "$0")"
SRC=$1; WORKERS=${2:-8}
ENVDIR=${NV_ENV_DIR:-.}
set -a; . "${OPENROUTER_ENV_FILE:-.env.openrouter}"; set +a
RUN="uv run --project ${UV_PROJECT:-..} --env-file $ENVDIR/.env --env-file $ENVDIR/.env.verum python -W ignore"
log() { echo "[$(date +%H:%M:%S)] $SRC $*"; }
for p in a b; do
  log "export $p";                 ${=RUN} map_values.py $SRC export $p 1
  log "judge $p";                  ${=RUN} judge.py $SRC $p values --workers $WORKERS
  log "judge $p again (resume)";   ${=RUN} judge.py $SRC $p values --workers $WORKERS
  log "assemble $p";               ${=RUN} map_values.py $SRC assemble $p
done
log "reconcile";                   ${=RUN} map_values.py $SRC reconcile
log "second-judge export";         ${=RUN} second_judge.py $SRC export --size 60
log "done"
