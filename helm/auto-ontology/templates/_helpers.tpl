{{/*
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/}}
{{/* Common helpers */}}

{{- define "auto-ontology.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "auto-ontology.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "auto-ontology.labels" -}}
app.kubernetes.io/name: {{ include "auto-ontology.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- end -}}

{{- define "auto-ontology.componentLabels" -}}
{{ include "auto-ontology.labels" . }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{- define "auto-ontology.componentSelectorLabels" -}}
app.kubernetes.io/name: {{ include "auto-ontology.name" .root }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{- define "auto-ontology.secretName" -}}
{{ include "auto-ontology.fullname" . }}-secrets
{{- end -}}

{{/*
Memoized lookup of the live <release>-secrets Secret so multiple templates in
the same render (secret.yaml plus Deployment checksum annotations) reuse one
lookup result and, when lookup returns empty (first install or offline
`helm template` / Argo CD renders), generate random secrets exactly once per
render instead of producing different values per template.
*/}}
{{- define "auto-ontology.existingSecret" -}}
{{- if not (hasKey . "_autoOntologyExistingSecret") -}}
{{- $_ := set . "_autoOntologyExistingSecret" (lookup "v1" "Secret" .Release.Namespace (include "auto-ontology.secretName" .)) -}}
{{- end -}}
{{- end -}}

{{- define "auto-ontology.authSecret" -}}
{{- if .Values.authSecret -}}
{{- .Values.authSecret -}}
{{- else if hasKey . "_autoOntologyAuthSecret" -}}
{{- index . "_autoOntologyAuthSecret" -}}
{{- else -}}
{{- include "auto-ontology.existingSecret" . -}}
{{- $existingSecret := index . "_autoOntologyExistingSecret" -}}
{{- $val := "" -}}
{{- if and $existingSecret $existingSecret.data (index $existingSecret.data "AUTH_SECRET") -}}
{{- $val = index $existingSecret.data "AUTH_SECRET" | b64dec -}}
{{- else -}}
{{- $val = randAlphaNum 48 -}}
{{- end -}}
{{- $_ := set . "_autoOntologyAuthSecret" $val -}}
{{- $val -}}
{{- end -}}
{{- end -}}

{{- define "auto-ontology.ingestionServiceAuthToken" -}}
{{- if .Values.ingestionServiceAuthToken -}}
{{- .Values.ingestionServiceAuthToken -}}
{{- else if hasKey . "_autoOntologyIngestionServiceAuthToken" -}}
{{- index . "_autoOntologyIngestionServiceAuthToken" -}}
{{- else -}}
{{- include "auto-ontology.existingSecret" . -}}
{{- $existingSecret := index . "_autoOntologyExistingSecret" -}}
{{- $val := "" -}}
{{- if and $existingSecret $existingSecret.data (index $existingSecret.data "INGESTION_SERVICE_AUTH_TOKEN") -}}
{{- $val = index $existingSecret.data "INGESTION_SERVICE_AUTH_TOKEN" | b64dec -}}
{{- else -}}
{{- $val = randAlphaNum 48 -}}
{{- end -}}
{{- $_ := set . "_autoOntologyIngestionServiceAuthToken" $val -}}
{{- $val -}}
{{- end -}}
{{- end -}}

{{/*
Pod template annotations for workloads that share INGESTION_SERVICE_AUTH_TOKEN
from the bundled Secret (backend and ingestion). When bundledSecret.enabled is
true, adds `checksum/secret` computed from the memoized secret.yaml render so
any token rotation or offline render change rolls both Deployments together
instead of leaving one service with a stale token.
*/}}
{{- define "auto-ontology.podAnnotations" -}}
{{- $annotations := dict -}}
{{- if .Values.bundledSecret.enabled -}}
{{- $_ := set $annotations "checksum/secret" (include (print $.Template.BasePath "/secret.yaml") . | sha256sum) -}}
{{- end -}}
{{- with .Values.podAnnotations -}}
{{- $annotations = merge $annotations (deepCopy .) -}}
{{- end -}}
{{- if $annotations -}}
annotations:
{{- toYaml $annotations | nindent 2 }}
{{- end -}}
{{- end -}}

{{/*
Image reference for a component image map. Prefers an immutable digest when
`.digest` is set (e.g. GitOps digest-pinning), otherwise falls back to `:tag`.
Usage: {{ include "auto-ontology.image" .Values.backend.image }}
*/}}
{{- define "auto-ontology.image" -}}
{{- if .digest -}}
{{ .repository }}@{{ .digest }}
{{- else -}}
{{ .repository }}:{{ .tag }}
{{- end -}}
{{- end -}}

{{/*
Image pull secrets shared by all Auto Ontology workload pods. Empty by default (local /
minikube pull public images); set `imagePullSecrets` to pull private images
(e.g. a private registry credential such as nvcr.io).
*/}}
{{- define "auto-ontology.imagePullSecrets" -}}
{{- with .Values.imagePullSecrets }}
imagePullSecrets:
{{- toYaml . | nindent 0 }}
{{- end }}
{{- end -}}

{{/*
A Service routes only to Ready endpoints, so `nc -z` succeeds only after
each datastore's readiness probe has passed.
*/}}
{{- define "auto-ontology.waitForDeps" -}}
- name: wait-for-postgres
  image: busybox:1.36
  imagePullPolicy: {{ .Values.imagePullPolicy }}
  command:
    - sh
    - -c
    - |
      until nc -z postgres {{ .Values.postgres.service.port }}; do
        echo "waiting for postgres..."
        sleep 2
      done
  {{- include "auto-ontology.initResources" . | nindent 2 }}
{{- end -}}

{{/*
Init container that blocks until the frontend's Prisma schema exists in Postgres,
gating on the `frontend.user` table that seed-admin (auth/seed-admin.ts, run from
instrumentation.ts on boot) writes to. Without this the frontend can start and
seed the bootstrap admin before the migrate Job has created the tables, which
fails with TableDoesNotExist and leaves no admin account (login then fails).
Polls with psql from the same image Postgres uses, so the client is guaranteed
present and already pulled. Runs after auto-ontology.waitForDeps, so Postgres is reachable.
*/}}
{{- define "auto-ontology.waitForSchema" -}}
- name: wait-for-schema
  image: "{{ .Values.postgres.image.repository }}:{{ .Values.postgres.image.tag }}"
  imagePullPolicy: {{ .Values.imagePullPolicy }}
  envFrom:
    - secretRef:
        name: {{ include "auto-ontology.secretName" . }}
  command:
    - sh
    - -c
    - |
      until PGPASSWORD="$POSTGRES_PASSWORD" psql -h "$POSTGRES_HOST" -p "$POSTGRES_PORT" \
        -U "$POSTGRES_USER" -d "$POSTGRES_DATABASE" -tAc \
        "SELECT 1 FROM information_schema.tables WHERE table_schema='frontend' AND table_name='user'" \
        2>/dev/null | grep -q 1; do
        echo "waiting for prisma schema (frontend.user)..."
        sleep 2
      done
  {{- include "auto-ontology.initResources" . | nindent 2 }}
{{- end -}}

{{/*
Init container that blocks until the backend's Alembic migrations have been
applied *to the revision this release ships*. Without it the backend goes Ready
and serves 500s on every catalog call while auto-ontology-migrate is still running --
the Job is a normal release resource, so nothing else orders the two.

Gating on a table's existence is not enough: it is satisfied from the first
install onward, so on an upgrade that adds a column the new Pods roll out while
the migration is still running and every query touching that column fails with
UndefinedColumn. This compares `alembic_version.version_num` against the head
revision baked into the image at build time, so it blocks on upgrades too.

Mirrors auto-ontology.waitForSchema, which does the same for Prisma's `frontend` schema.
Runs after auto-ontology.waitForDeps, so Postgres is reachable.
*/}}
{{- define "auto-ontology.waitForCatalogSchema" -}}
- name: wait-for-catalog-schema
  image: "{{ .Values.postgres.image.repository }}:{{ .Values.postgres.image.tag }}"
  imagePullPolicy: {{ .Values.imagePullPolicy }}
  envFrom:
    - secretRef:
        name: {{ include "auto-ontology.secretName" . }}
  command:
    - sh
    - -c
    - |
      until PGPASSWORD="$POSTGRES_PASSWORD" psql -h "$POSTGRES_HOST" -p "$POSTGRES_PORT" \
        -U "$POSTGRES_USER" -d "$POSTGRES_DATABASE" -tAc \
        "SELECT 1 FROM public.alembic_version WHERE version_num = '{{ .Values.backend.alembicRevision }}'" \
        2>/dev/null | grep -q 1; do
        echo "waiting for alembic revision {{ .Values.backend.alembicRevision }}..."
        sleep 2
      done
  {{- include "auto-ontology.initResources" . | nindent 2 }}
{{- end -}}

{{/*
Init container that blocks until the Prisma columns the backend writes to in the
`frontend` schema exist. The backend's chat persistence (server/chat/conversation_dal.py)
inserts into and updates Prisma-owned tables, and the frontend migrate Job runs in
parallel with the backend rollout. Gating on a table's existence is satisfied before
`prisma db push` adds a new column, so this checks information_schema.columns for
every column the backend's writes name that was added after the table itself.
Add a pair to `$columns` whenever such a write starts naming a new Prisma column.
Runs after auto-ontology.waitForDeps, so Postgres is reachable.
*/}}
{{- define "auto-ontology.waitForFrontendColumns" -}}
{{- $columns := list "messages.target_db" "conversation_analytics.target_db" -}}
{{- $pairs := list -}}
{{- range $columns -}}
{{- $parts := splitList "." . -}}
{{- $pairs = append $pairs (printf "('%s','%s')" (index $parts 0) (index $parts 1)) -}}
{{- end -}}
- name: wait-for-frontend-columns
  image: "{{ .Values.postgres.image.repository }}:{{ .Values.postgres.image.tag }}"
  imagePullPolicy: {{ .Values.imagePullPolicy }}
  envFrom:
    - secretRef:
        name: {{ include "auto-ontology.secretName" . }}
  command:
    - sh
    - -c
    - |
      until PGPASSWORD="$POSTGRES_PASSWORD" psql -h "$POSTGRES_HOST" -p "$POSTGRES_PORT" \
        -U "$POSTGRES_USER" -d "$POSTGRES_DATABASE" -tAc \
        "SELECT count(*) FROM information_schema.columns WHERE table_schema='frontend' AND (table_name, column_name) IN ({{ join "," $pairs }})" \
        2>/dev/null | grep -qx {{ len $columns }}; do
        echo "waiting for prisma columns ({{ join ", " $columns }})..."
        sleep 2
      done
  {{- include "auto-ontology.initResources" . | nindent 2 }}
{{- end -}}

{{/*
Tiny resource bounds for the busybox wait-* init containers. Without an explicit
limit, some namespace LimitRanges inject a large default limits.cpu, which
(because pod quota counts max(initContainers, sum(containers))) can make every
pod claim that much CPU and exhaust a ResourceQuota.
*/}}
{{- define "auto-ontology.initResources" -}}
resources:
  requests:
    cpu: 10m
    memory: 16Mi
  limits:
    cpu: 100m
    memory: 64Mi
{{- end -}}
