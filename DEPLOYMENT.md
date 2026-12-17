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

Rolling the Helm release back does not roll the schema back. The catalog
migration Job only goes forward and the frontend (Prisma) Job
reconciles forward only, failing rather than dropping columns, and
each release's backend and ingestion pods wait for the exact Alembic
revision that release ships (`backend.alembicRevision`). Once a newer
migration has committed, rolling the chart back alone leaves the previous
release's migrate Job failing on a revision its image does not know and
its pods waiting.

Supported recovery is to roll forward with a fixed release, or to return
to the exact pre-upgrade state by restoring a backup of the whole
database, all schemas, taken before the upgrade as one snapshot. Scale
the backend, ingestion, and frontend Deployments to 0 and wait for their
pods to terminate before restoring, then roll the Helm release back,
which also scales the Deployments back up. Everything written after the
backup is lost, reviews included.

An in-place Alembic downgrade is not a supported rollback: several
revisions drop tables or columns on downgrade, and the Prisma schema has
no downgrade at all, so a partial downgrade is not a coherent return to
the older release. If you use one anyway, a database backup first is
mandatory, the Deployments above stay at 0 with no pods remaining, and
the downgrade runs from the newer backend image (the older image does
not contain the newer migration files), overriding the image entrypoint
and loading the release Secret for the database environment:

```bash
# <fullname> is the release name unless fullnameOverride is set.
kubectl scale deployment/<fullname> deployment/ingestion deployment/frontend \
  -n <namespace> --replicas=0
kubectl wait --for=delete pods -n <namespace> --timeout=5m \
  -l 'app.kubernetes.io/instance=<release>,app.kubernetes.io/component in (backend,ingestion,frontend)'
kubectl run alembic-downgrade -n <namespace> --rm -i --restart=Never \
  --image=<newer-backend-image> \
  --overrides='{"spec":{"containers":[{"name":"alembic-downgrade","image":"<newer-backend-image>","command":["alembic","downgrade","<target-revision>"],"envFrom":[{"secretRef":{"name":"<fullname>-secrets"}}]}]}}'
```

Downgrade to the `backend.alembicRevision` of the release you are
rolling back to (`helm get values <release> --revision <N> --all | grep
alembicRevision`); every revision between the two values runs its
`downgrade()`, so read each one before running it to see what it
loses. For example,
downgrading `56c2f2a8e15e` drops `reviewed_by`, `reviewed_at`,
and `embedding_repair_pending` and rewrites every `reviewed` semantic FK
method to `NULL`, unrecoverably; the edges and their evidence survive,
but the older release's semantic compilation may then delete attributes
only a review protected, and a pending embedding repair stays unindexed
or stale until manually re-embedded. That revision therefore refuses to
downgrade while reviewed rows or pending markers exist unless you pass
`-x acknowledge_data_loss=1` in the downgrade command above, as
`"command":["alembic","-x","acknowledge_data_loss=1","downgrade","<target-revision>"]`.
Add `imagePullSecrets` to the override if the newer image is in a
private registry. If the wait reports no matching pods, they have
already terminated. Delete any still-retrying newer migrate Job before
restoring or downgrading, or it can re-upgrade the database, and suspend
GitOps self-heal first if you use it, or scaling to 0 is reverted.
