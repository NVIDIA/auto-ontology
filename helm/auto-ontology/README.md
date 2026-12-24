<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recovering a Helm release after a catalog migration

**Helm rollback alone cannot undo a committed migration.** The Job runs
`alembic upgrade head`. Backend and ingestion Pods wait for their exact
revision. Downgrading can discard SQL provenance and usage that surviving
catalog links cannot reconstruct. Prefer fixing the new release in place,
especially if it has accepted writes.

## Before upgrading

These steps cover `d81f3c6a2b47` → `6b9a8703f6bd` on bundled PostgreSQL.
Allow room for two databases on the PVC. Reserve the unused names
`ao_before` and `ao_upgraded`. In one Bash session set `NS`, `RELEASE` and
a secure off-cluster `BACKUP_DIR`. Record the working Helm revision as
`OLD_RELEASE` and note the replica counts.
Pause reconciliation, incoming traffic, scheduled ingestion and external
writers. Confirm both migration Jobs have finished before each backup.

```bash
set -euC
umask 077
backup=$(mktemp -d "$BACKUP_DIR/ao.XXXXXXXX")
selector="app.kubernetes.io/instance=$RELEASE"
helm history -n "$NS" "$RELEASE"
kubectl -n "$NS" get deployments,jobs -l "$selector"

stop_writers() {
  kubectl -n "$NS" scale deployment -l "$selector" --replicas=0
  kubectl -n "$NS" wait --for=delete pod --timeout=180s \
    -l "$selector,app.kubernetes.io/component in (backend,ingestion,frontend,pgadmin)"
}
db() {
  kubectl -n "$NS" exec -i postgres-0 -- sh -ec '
    export PGUSER="$POSTGRES_USER" PGDATABASE="$POSTGRES_DB"
    exec "$@"
  ' sh "$@"
}
revision() {
  db psql -XAt -v ON_ERROR_STOP=1 "$@" -c 'SELECT version_num FROM public.alembic_version' </dev/null
}

stop_writers
test "$(revision)" = d81f3c6a2b47
db pg_dump -Fc </dev/null > "$backup/before.dump"
db createdb -T template0 ao_before </dev/null
db pg_restore -1 -d ao_before < "$backup/before.dump"
test "$(revision -d ao_before)" = d81f3c6a2b47
```

Keep the dump and restored copy. In another terminal run the upgrade with
`--wait --wait-for-jobs` and automatic rollback disabled. Keep traffic and
external writers paused until the expected revision and replicas are ready.

## If the migration succeeds but the workloads fail

Close external database sessions. The swap keeps the migrated database
as `ao_upgraded` and gives the tested copy the name used by the chart.

```bash
swap_database() {
  db psql -X -1 -v ON_ERROR_STOP=1 -d postgres -v keep="$1" -v next="$2" -f - <<'SQL'
\getenv live POSTGRES_DB
ALTER DATABASE :"live" RENAME TO :"keep";
ALTER DATABASE :"next" RENAME TO :"live";
SQL
}

stop_writers
test "$(revision)" = 6b9a8703f6bd
test "$(revision -d ao_before)" = d81f3c6a2b47
db pg_dump -Fc </dev/null > "$backup/after.dump"
swap_database ao_upgraded ao_before
test "$(revision)" = d81f3c6a2b47
helm rollback -n "$NS" "$RELEASE" "$OLD_RELEASE" --wait --wait-for-jobs
```

The old release sees only pre-upgrade data. Keep writes paused for a
temporary fallback. To retry with a fixed build, restore the migrated
database first. Stop if either copy has writes to reconcile.

```bash
stop_writers
test "$(revision)" = d81f3c6a2b47
test "$(revision -d ao_upgraded)" = 6b9a8703f6bd
swap_database ao_before ao_upgraded
test "$(revision)" = 6b9a8703f6bd
```

Deploy the fixed build. Verify readiness, SQL provenance and usage before
resuming writes. Retain both dumps until recovery is confirmed.
