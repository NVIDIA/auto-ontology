#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the backend test suite against a disposable Postgres.
#
#   dev_tools/run_tests.sh [pytest args...]   # default: auto_ontology dev_tools -q
#   dev_tools/run_tests.sh --down             # remove the test database container
#
# Starts a pgvector container (no volume, own credentials, port 5433) so it never
# collides with the dev database, applies migrations, then runs pytest with the
# `kumo` extra installed. The container stays up between runs for speed.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=gsf-test-pg
PORT=5433

if [[ "${1:-}" == "--down" ]]; then
  docker rm -fv "$NAME" >/dev/null 2>&1 || true
  echo "removed $NAME"
  exit 0
fi

# Fixed throwaway credentials, deliberately independent of .env.
export POSTGRES_USER=testuser POSTGRES_PASSWORD=testpass123
export POSTGRES_HOST=localhost POSTGRES_PORT=$PORT POSTGRES_DATABASE=gsf_test

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  docker rm -fv "$NAME" >/dev/null 2>&1 || true
  # Bind to loopback only: the credentials above are public.
  docker run -d --name "$NAME" \
    -e POSTGRES_USER="$POSTGRES_USER" -e POSTGRES_PASSWORD="$POSTGRES_PASSWORD" \
    -e POSTGRES_DB="$POSTGRES_DATABASE" -p "127.0.0.1:$PORT:5432" pgvector/pgvector:pg17 >/dev/null
fi

# The image restarts once during init, so require several consecutive successful
# real connections rather than a single pg_isready.
ok=0
for _ in $(seq 60); do
  if docker exec "$NAME" psql -U "$POSTGRES_USER" -d "$POSTGRES_DATABASE" -tAc 'select 1' >/dev/null 2>&1; then
    ok=$((ok + 1)); [[ $ok -ge 3 ]] && break
  else
    ok=0
  fi
  sleep 1
done
[[ $ok -ge 3 ]] || { echo "Postgres in $NAME did not become ready" >&2; exit 1; }

uv run --extra kumo alembic upgrade head >/dev/null
if [[ $# -eq 0 ]]; then set -- auto_ontology dev_tools -q; fi
exec uv run --extra kumo pytest -p no:cacheprovider "$@"
