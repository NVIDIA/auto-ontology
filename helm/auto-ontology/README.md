<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recovering a Helm release after a catalog migration

**Helm rollback alone cannot undo a committed migration.** The Job runs
`alembic upgrade head` and the Pods wait for their exact revision. A downgrade
can discard SQL provenance and usage. If writes have resumed, fix the new
release in place.

Upgrade older catalogs in one `alembic upgrade head` invocation, as the
chart does. Stopping at `ef62363e9111` or `6b9a8703f6bd` makes old
definition counts indistinguishable from later real executions. Upgrades
starting from those revisions preserve the counts.

## Prepare a maintenance window

Use this procedure for the bundled PostgreSQL instance with an unchanged
database name, role and PVC. Allow space for two databases. Pause GitOps,
traffic and scheduling. Block other clients, including pgAdmin, until grants
are verified. In Bash with `jq`, set `NS`, `RELEASE`, a private off-cluster
`BACKUP_DIR` and the saved working chart and overrides (`OLD_CHART`,
`OLD_VALUES`). Wait for both migration Jobs to finish before each backup.
Stop on any error.

```bash
set -euCo pipefail
umask 077
backup=$(mktemp -d "$BACKUP_DIR/ao.XXXXXXXX")
selector="app.kubernetes.io/instance=$RELEASE"
stop_writers() {
  kubectl -n "$NS" scale deployment -l "$selector" --replicas=0
  kubectl -n "$NS" wait --for=delete pod --timeout=180s \
    -l "$selector,app.kubernetes.io/component in (backend,ingestion,frontend,pgadmin)"
}
db() {
  kubectl -n "$NS" exec -i postgres-0 -- sh -ec '
    export PGUSER="$POSTGRES_USER" PGDATABASE="$POSTGRES_DB" PGPASSWORD="$POSTGRES_PASSWORD"
    exec "$@"
  ' sh "$@"
}
check_revision() {
  pin=$(helm get values -n "$NS" "$RELEASE" -a -o json | jq -er '.backend.alembicRevision')
  test "$(db psql -XAtc 'SELECT version_num FROM public.alembic_version' </dev/null)" = "$pin"
}
identity() {
  db psql -XAt -v ON_ERROR_STOP=1 -f - <<'SQL'
SELECT json_build_array(datname, datdba, datconnlimit,
  ARRAY(SELECT a::text FROM unnest(coalesce(datacl, acldefault('d',datdba))) a ORDER BY 1),
  ARRAY(SELECT (setrole, setting)::text FROM pg_db_role_setting, unnest(setconfig) setting
        WHERE setdatabase = d.oid ORDER BY 1))
FROM pg_database d WHERE datname = current_database();
SQL
}

stop_writers
check_revision
old=$pin
identity > "$backup/identity"
db pg_dump -Fc --create </dev/null > "$backup/before.dump"
db pg_restore --create -f /dev/null < "$backup/before.dump"
```

Keep this shell open. In another terminal run the planned `helm upgrade`
with `--set ingestion.replicas=0 --wait --wait-for-jobs` and automatic
rollback disabled. Ingestion writes at startup even without traffic.
On success, verify readiness before re-enabling ingestion and writes.

## If the migration commits but the workloads fail

Keep clients disconnected. Retire the migrated database and recreate the
original from the archive. `--create` restores its owner, grants and settings.
Use a separate maintenance database even when the application uses `postgres`.

```bash
stop_writers
check_revision
test "$pin" != "$old"
identity | cmp - "$backup/identity"
db pg_dump -Fc --create </dev/null > "$backup/after.dump"
maint=postgres
if [[ $(db printenv POSTGRES_DB </dev/null) == postgres ]]; then maint=template1; fi
db psql -X -1 -v ON_ERROR_STOP=1 -d "$maint" -v saved="ao_failed_$(date +%s)" -f - <<'SQL'
\getenv live POSTGRES_DB
ALTER DATABASE :"live" RENAME TO :"saved";
ALTER DATABASE :"saved" ALLOW_CONNECTIONS false;
SQL
db pg_restore --create --exit-on-error -d "$maint" < "$backup/before.dump"
identity | cmp - "$backup/identity"
test "$(db psql -XAtc 'SELECT version_num FROM public.alembic_version' </dev/null)" = "$old"
helm upgrade -n "$NS" "$RELEASE" "$OLD_CHART" --reset-values -f "$OLD_VALUES" \
  --set ingestion.replicas=0 --wait --wait-for-jobs
check_revision
```

Verify service readiness and SQL history before restoring the desired
ingestion replicas and reopening traffic. Keep both archives. Future upgrades
must start from the restored database. Leave the failed copy offline.
