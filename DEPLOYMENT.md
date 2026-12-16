<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deploying Auto-Ontology on Kubernetes

## Released artifacts

Releases are published to the public NGC Catalog under the `nvidia` org:

| Artifact | Location |
|---|---|
| Backend + ingestion image | `nvcr.io/nvidia/auto-ontology` |
| Frontend (Next.js) image | `nvcr.io/nvidia/auto-ontology-frontend` |
| MCP server image | `nvcr.io/nvidia/auto-ontology-mcp` |
| Helm chart | `auto-ontology` in the `https://helm.ngc.nvidia.com/nvidia` Helm repo (also listed in the NGC Catalog) |

Each release tags its images with the chart version, and the chart pins its
own images to that tag.

## Deploying a Release

To install the latest published release:

1. Add the NGC Helm repo:

   ```bash
   helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
   helm repo update
   ```

   `helm search repo nvidia/auto-ontology --versions` lists the available
   releases.

2. Put the secrets in a values file. Create it in an editor rather than on
   the command line, so they stay out of shell history and process arguments,
   restrict it with `chmod 600`, and keep it out of git:

   ```yaml
   # auto-ontology-secrets.yaml
   defaultModelsApiKey: <API-KEY>
   postgresPassword: <POSTGRES-PASSWORD>
   adminEmail: <ADMIN-EMAIL>
   adminPassword: <ADMIN-PASSWORD>
   connectionStrings: <CONNECTION-STRINGS>   # optional; or add connections in the UI
   ```

3. Install the chart:

   ```bash
   helm install auto-ontology nvidia/auto-ontology -f auto-ontology-secrets.yaml
   ```

   This installs the latest release; add `--version <version>` to pin one.
   `helm list` shows which chart version was installed.

   `adminEmail` and `adminPassword` are required: self-service sign-up is
   disabled, so they create the first admin, and the install fails without
   them. If users will reach the app somewhere other than
   `http://localhost:3000` (the port-forward below), also set `appUrl` to that
   exact origin.

4. Expose the UI:

   ```bash
   kubectl port-forward svc/frontend 3000:3000
   ```

   The frontend (and pgAdmin) Services are `ClusterIP` by default. To expose
   the frontend on a node port instead, install with
   `--set frontend.service.type=NodePort` (port `frontend.service.nodePort`,
   default 30000) and set `appUrl` to that origin. Upgrading from a chart
   version that defaulted to NodePort? Set `frontend.service.type=NodePort`
   (and `pgadmin.service.type=NodePort`) to keep your existing access.

## Rolling back

Rolling the Helm release back does not roll the catalog schema back. The
migration Job only upgrades, and each release's backend and ingestion pods
wait for the exact Alembic revision that release ships
(`backend.alembicRevision`). Once a newer migration has committed, rolling
the chart back alone leaves the previous release's migrate Job failing on a
revision its image does not know and its pods waiting. Prefer rolling
forward with a fixed release. To return to the exact pre-upgrade state,
restore a database backup taken before the upgrade.

An explicit Alembic downgrade is the other route, and a database backup
before it is mandatory, not advisory. Downgrade to the
`backend.alembicRevision` of the release you are rolling back to
(`helm get values <release> --revision <N> --all | grep alembicRevision`),
not necessarily the revision before the current one. Every revision between
the two values runs its `downgrade()`, and several of them drop tables or
columns, so a multi-release downgrade can lose far more than the one
revision worked through here: `56c2f2a8e15e` (semantic FK review). Before
downgrading, check what that revision would lose. Stop model imports and
curation edits first: start no new import, let any import already running
finish, and make sure no one reviews semantic FKs meanwhile, but leave the
backend running, because the export below goes through it. An import or a
review that lands after the check can add reviewed edges or pending
repairs the check and the export never saw, so keep both stopped until
the rollback is done. Also turn semantic compilation off (Settings >
Management > Semantic Compilation) and let any pass already running
finish, noting whether it was on so you can restore that state later.
Compilation normally never deletes an attribute a `reviewed` edge names,
but the downgrade clears that method, so the protection is gone until
the saved reviews are restored after a later upgrade, and while
compilation is on the ingestion service compiles once at startup. Keep compilation off through the
downgrade, the rollback, the whole time the older release runs, and that
later upgrade, until the restore below has completed, and do not run a
semantic reset or a manual compile in that window either: a reset deletes
the attributes themselves, and the saved ids never come back. Then check:

```sql
SELECT count(*) FROM column__semantic_fk WHERE method = 'reviewed';
SELECT id FROM column_attribute WHERE embedding_repair_pending;
```

If either is non-zero, export the model, and also save the reviewed rows
to a file outside the cluster, running psql from your workstation (for
example over `kubectl port-forward`) so the file lands there:

```sql
\copy (SELECT column_id, attribute_id, use_in_join_paths, reviewed_by, reviewed_at, containment, vector_distance, join_verified, rationale FROM column__semantic_fk WHERE method = 'reviewed') TO 'reviewed_semantic_fks.csv' CSV HEADER
```

The export alone does not retain every review: it carries a semantic FK
only when the target attribute is linked to a term in the exported scope,
and a reviewed edge can target an attribute with an owning column but no
term link. Imports may run while the older release is active, so an
import there can change `use_in_join_paths` after the rows above were
saved. The restore therefore treats the value already on a surviving
edge as the later decision and keeps it; the saved value is used only
when the edge itself has to be reinserted. The saved evidence
(`containment`, `vector_distance`, `join_verified`, and `rationale`)
works the same way: a surviving edge keeps whatever evidence it
currently carries, and the saved evidence is written only when a
deleted edge is reinserted. An edge that an import deleted and then
recreated before the restore counts as surviving, so its evidence can
differ from the saved values and the restore will not overwrite it.
Straight after a later upgrade, before reopening curation or imports
and with semantic compilation still off, load the saved rows into a
staging table in one psql session, run from the workstation directory
holding the saved file. Loading the CSV, rather than substituting saved values into SQL
literals, keeps values containing an apostrophe intact, and empty saved
fields load as `NULL`:

```sql
CREATE TEMP TABLE saved_reviewed_semantic_fks (
  column_id text NOT NULL,
  attribute_id text NOT NULL,
  use_in_join_paths boolean NOT NULL,
  reviewed_by text,
  reviewed_at timestamptz,
  containment double precision,
  vector_distance double precision,
  join_verified boolean,
  rationale text,
  restore_confirmed boolean NOT NULL DEFAULT false
);
\copy saved_reviewed_semantic_fks (column_id, attribute_id, use_in_join_paths, reviewed_by, reviewed_at, containment, vector_distance, join_verified, rationale) FROM 'reviewed_semantic_fks.csv' CSV HEADER
SELECT count(*) FROM saved_reviewed_semantic_fks;
```

Still in that session, check for surviving edges whose
`use_in_join_paths` no longer matches the saved value:

```sql
SELECT saved.column_id, saved.attribute_id,
       saved.use_in_join_paths AS saved, fk.use_in_join_paths AS current
FROM saved_reviewed_semantic_fks AS saved
JOIN column__semantic_fk AS fk
  ON fk.column_id = saved.column_id
 AND fk.attribute_id = saved.attribute_id
WHERE fk.use_in_join_paths <> saved.use_in_join_paths;
```

Each row is a change made after the save, for example by an import on
the older release; a replacing import that deleted the edge and added
it back without the field also shows up here when the saved value was
`false`, carrying the default `true` rather than a decision anyone made. The restore below keeps the
current value, so a join an import disabled stays disabled and a
deliberate later import change stays in place. If you know a listed
change was not deliberate and the saved value should win for that edge,
set that edge back before continuing; do not assume either value is
right without checking.

Also list surviving edges whose current evidence differs from the
saved evidence, as an import that deleted and recreated the edge,
with different evidence or none, would leave things:

```sql
SELECT saved.column_id, saved.attribute_id,
       saved.containment, fk.containment AS current_containment,
       saved.vector_distance, fk.vector_distance AS current_vector_distance,
       saved.join_verified, fk.join_verified AS current_join_verified,
       saved.rationale, fk.rationale AS current_rationale
FROM saved_reviewed_semantic_fks AS saved
JOIN column__semantic_fk AS fk
  ON fk.column_id = saved.column_id
 AND fk.attribute_id = saved.attribute_id
WHERE fk.containment IS DISTINCT FROM saved.containment
   OR fk.vector_distance IS DISTINCT FROM saved.vector_distance
   OR fk.join_verified IS DISTINCT FROM saved.join_verified
   OR fk.rationale IS DISTINCT FROM saved.rationale;
```

The restore below does not write saved evidence onto a surviving
edge, so decide each listed difference before continuing and keep the
saved CSV until you have. Where the current evidence should stand,
leave it; the restore keeps it. Where the saved evidence
should win for an edge, write it back from the staging table before
continuing, naming each such pair:

```sql
UPDATE column__semantic_fk AS fk
SET containment = saved.containment,
    vector_distance = saved.vector_distance,
    join_verified = saved.join_verified,
    rationale = saved.rationale
FROM saved_reviewed_semantic_fks AS saved
WHERE fk.column_id = saved.column_id
  AND fk.attribute_id = saved.attribute_id
  AND (saved.column_id, saved.attribute_id)
      IN (('<column_id>', '<attribute_id>'));
```

Add one tuple per pair the saved evidence should win for, and check
that the update reports one row per tuple listed. If the current
evidence should win everywhere, run no update.

Also list saved rows whose column or attribute no longer exists, as a
semantic reset or a re-ingest that dropped it would leave things.
Record those reviews: they cannot be restored, and only the
pre-downgrade backup holds them. The restore skips them, so one missing
end does not block every other review:

```sql
SELECT column_id, attribute_id FROM saved_reviewed_semantic_fks AS saved
WHERE NOT EXISTS (SELECT 1 FROM catalog_column AS c
                  WHERE c.id = saved.column_id)
   OR NOT EXISTS (SELECT 1 FROM column_attribute AS a
                  WHERE a.id = saved.attribute_id);
```

Also list saved pairs whose column and attribute both still exist but
whose edge is absent. An import on the older release may have deleted
such an edge deliberately, so restoring it without asking could undo
that removal and make a removed join path available again:

```sql
SELECT saved.column_id, saved.attribute_id
FROM saved_reviewed_semantic_fks AS saved
WHERE EXISTS (SELECT 1 FROM catalog_column AS c
              WHERE c.id = saved.column_id)
  AND EXISTS (SELECT 1 FROM column_attribute AS a
              WHERE a.id = saved.attribute_id)
  AND NOT EXISTS (SELECT 1 FROM column__semantic_fk AS fk
                  WHERE fk.column_id = saved.column_id
                    AND fk.attribute_id = saved.attribute_id);
```

Confirm each listed pair individually before continuing: restore it
only if its removal was not a deliberate later decision. Mark only the
confirmed pairs, naming each one:

```sql
UPDATE saved_reviewed_semantic_fks
SET restore_confirmed = true
WHERE (column_id, attribute_id) IN (('<column_id>', '<attribute_id>'));
```

Add one tuple per confirmed pair, and check that the update reports
one row per tuple listed; a mistyped id updates nothing and would
otherwise pass unnoticed. Leave every unconfirmed pair at the
default `false`; the restore below skips it. Record the unconfirmed
pairs and keep the saved CSV, as no later step re-adds them. If no
listed pair is confirmed, run no update.

Then restore the reviews:

```sql
INSERT INTO column__semantic_fk
  (column_id, attribute_id, use_in_join_paths, method, reviewed_by, reviewed_at,
   containment, vector_distance, join_verified, rationale)
SELECT column_id, attribute_id, use_in_join_paths, 'reviewed',
       reviewed_by, reviewed_at,
       containment, vector_distance, join_verified, rationale
FROM saved_reviewed_semantic_fks AS saved
WHERE EXISTS (SELECT 1 FROM catalog_column AS c
              WHERE c.id = saved.column_id)
  AND EXISTS (SELECT 1 FROM column_attribute AS a
              WHERE a.id = saved.attribute_id)
  AND (saved.restore_confirmed
       OR EXISTS (SELECT 1 FROM column__semantic_fk AS fk
                  WHERE fk.column_id = saved.column_id
                    AND fk.attribute_id = saved.attribute_id))
ON CONFLICT (column_id, attribute_id) DO UPDATE
SET method = 'reviewed',
    reviewed_by = EXCLUDED.reviewed_by,
    reviewed_at = EXCLUDED.reviewed_at;
```

Check that the insert reports the staging row count minus the orphaned
rows and the unconfirmed absent pairs listed above. The insert form
restores a deleted edge only for a pair the operator confirmed above;
there is no curation or API path that re-adds a deleted reviewed edge
yet, so do not rely on re-confirming it there. Once every restorable
saved review is restored, turn semantic compilation back on if it was on before; turning it on starts a pass.
Note the pending attribute ids too: their repair intent does not survive
the downgrade, and a later upgrade plus repeat import does not rediscover
it, so those attributes need a manual re-embed. If both are zero,
downgrading that revision loses none of that data.

Then scale the backend and ingestion Deployments to 0 so nothing writes
against the schema mid-downgrade, and wait for their pods to terminate
before backing up or downgrading: scaling returns as soon as the desired
replica count is set, while a terminating pod can still write. Only once
no backend or ingestion pod remains, back up the database and run the
downgrade from the newer backend image (the older image does not contain
the newer migration files):

```bash
# <fullname> is the release name unless fullnameOverride is set.
kubectl scale deployment/<fullname> deployment/ingestion \
  -n <namespace> --replicas=0
kubectl wait --for=delete pods -n <namespace> --timeout=5m \
  -l 'app.kubernetes.io/instance=<release>,app.kubernetes.io/component in (backend,ingestion)'
```

If the wait reports no matching pods, they have already terminated. The
image entrypoint only accepts its service modes, so override it, loading
the release Secret for the database environment:

```bash
kubectl run alembic-downgrade -n <namespace> --rm -i --restart=Never \
  --image=<newer-backend-image> \
  --overrides='{"spec":{"containers":[{"name":"alembic-downgrade","image":"<newer-backend-image>","command":["alembic","downgrade","<target-revision>"],"envFrom":[{"secretRef":{"name":"<fullname>-secrets"}}]}]}}'
```

`<fullname>` is the release name unless `fullnameOverride` is set; add
`imagePullSecrets` to the override if the newer image is in a private
registry. Only then roll the Helm release back, which also scales the
Deployments back up.

Downgrading revision `56c2f2a8e15e` drops `reviewed_by`, `reviewed_at`, and
`embedding_repair_pending`, and rewrites every `reviewed` semantic FK method
to `NULL`; the method it replaced was overwritten when the review was
recorded, so restarting the old release cannot recover it. The FK edges
survive, but an edge created by the review alone is left with a `NULL`
method and no measured evidence. The downgrade does not repair pgvector:
an attribute whose embedding repair was pending can stay unindexed or stale
in search until it is manually re-embedded.
