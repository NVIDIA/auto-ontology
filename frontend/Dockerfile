# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# Auto Ontology Next.js frontend image
# ---------------------------------------------------------------------------
# Build (from /frontend):  docker build -t auto-ontology-frontend:latest .
# Run:                     docker run --rm -p 3000:3000 \
#                              -e PYTHON_API_URL=http://auto-ontology:3001 \
#                              auto-ontology-frontend:latest
#
# Uses Next.js standalone output (NEXT_OUTPUT=standalone) for a small image.
# The runtime image only contains the standalone server, static assets and
# public files — node_modules from the build stage are intentionally excluded.
# ---------------------------------------------------------------------------

ARG NODE_MAJOR=22
ARG PNPM_VERSION=10.10.0
ARG BASE_IMG=nvcr.io/nvidia/base/ubuntu
ARG BASE_IMG_TAG=jammy-20250619

############################
# Stage 0: base-node
############################
# Install Node.js on top of the NVIDIA Ubuntu base; shared by every
# downstream stage so the install only happens once.
FROM $BASE_IMG:$BASE_IMG_TAG AS base-node

ARG NODE_MAJOR
# The pinned base image predates later Ubuntu security fixes (libssl3, ...),
# so apply them first; every later stage builds on this one.
RUN --mount=type=secret,id=build_ca,required=false \
    apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && if [ -f /run/secrets/build_ca ]; then \
      cp /run/secrets/build_ca /usr/local/share/ca-certificates/build-ca.crt; \
      update-ca-certificates; \
    fi \
 && curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 # Node is installed, so the package repository is not needed by the image.
 # Leaving it configured would make every later apt-get update depend on
 # NodeSource TLS, including stages that only install OS packages.
 && rm -f /etc/apt/sources.list.d/nodesource.list \
          /etc/apt/sources.list.d/nodesource.sources \
          /etc/apt/preferences.d/nodejs \
          /etc/apt/preferences.d/nsolid \
          /usr/share/keyrings/nodesource.gpg \
 && sed -i '/deb\.nodesource\.com/d' /etc/apt/sources.list \
 && apt-get purge -y --auto-remove curl gnupg \
 && rm -rf /var/lib/apt/lists/*

# Package postinstall hooks such as Prisma download native tools with Node's
# HTTPS client. Trust the operating system's CA bundle as well as Node's
# bundled roots so corporate TLS interception and newer certificate chains work
# without disabling certificate verification.
ENV NODE_USE_SYSTEM_CA=1

############################
# Stage 1: deps
############################
FROM base-node AS deps

ARG PNPM_VERSION
ENV PNPM_HOME=/pnpm \
    PATH=/pnpm:$PATH \
    CI=1

RUN npm install -g --silent corepack@latest \
 && corepack enable \
 && corepack prepare pnpm@${PNPM_VERSION} --activate

WORKDIR /app

# Install only what's needed to resolve the dependency graph deterministically.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml .npmrc ./
COPY prisma ./prisma

RUN --mount=type=cache,id=pnpm-store,target=/pnpm/store \
    --mount=type=secret,id=build_ca,required=false \
    if [ -f /run/secrets/build_ca ]; then \
      NODE_EXTRA_CA_CERTS=/run/secrets/build_ca pnpm install --frozen-lockfile; \
    else \
      pnpm install --frozen-lockfile; \
    fi

############################
# Stage 2: builder
############################
FROM base-node AS builder

# Backend URL baked into the Next.js rewrite manifest at build time
# (Next.js evaluates rewrites() during `next build`, not at server startup).
# Defaults to the in-cluster Service name used by the helm chart.
ARG PYTHON_API_URL=http://auto-ontology:3001

ARG PNPM_VERSION
ENV PNPM_HOME=/pnpm \
    PATH=/pnpm:$PATH \
    CI=1 \
    NEXT_TELEMETRY_DISABLED=1 \
    NEXT_OUTPUT=standalone \
    PYTHON_API_URL=${PYTHON_API_URL}

RUN npm install -g --silent corepack@latest \
 && corepack enable \
 && corepack prepare pnpm@${PNPM_VERSION} --activate

WORKDIR /app

COPY --from=deps /app/node_modules ./node_modules
COPY . .

RUN pnpm build

############################
# Stage 3: runner
############################
FROM base-node AS runner

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends tini ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 1001 nodejs \
 && useradd  --system --uid 1001 --gid nodejs --home /app --shell /usr/sbin/nologin nextjs

WORKDIR /app

# Standalone output places the project under <traceRoot-relative path>/.
# In this build the project is copied to /app, and outputFileTracingRoot
# is the parent dir, so the bundle structure ends up rooted at /app/app/.
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone/ ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./app/.next/static
COPY --from=builder --chown=nextjs:nodejs /app/public ./app/public

# Prisma CLI + schema + config, used by the Helm `frontend-migrate` Job
# to run `prisma db push` against Postgres. Lives in /app/migrate so it
# doesn't perturb the Next.js standalone node_modules at /app/app.
COPY --from=builder --chown=nextjs:nodejs /app/prisma /app/migrate/prisma
COPY --from=builder --chown=nextjs:nodejs /app/prisma.config.ts /app/migrate/prisma.config.ts
# prisma pins mysql2 3.15.3 exactly, even in its latest 7.x; it only uses it
# for MySQL, but the copy still ships (GHSA-3f6p-5ww8-9rcr, fixed in 3.22.0).
# @prisma/config pins effect 3.20.0 exactly (GHSA-7589-6fvf-x4pw, fixed in
# 3.22.1). This install doesn't see the pnpm overrides in package.json, so it
# repeats each one it needs.
# npm is only needed to install this; migrate.sh runs prisma with plain
# `node`, so npm, npx and corepack are removed from the runtime image along
# with the vulnerable packages they bundle.
RUN cd /app/migrate \
 && echo '{"name":"auto-ontology-migrate","version":"0.0.1","private":true,"dependencies":{"prisma":"7.7.0","dotenv":"17.4.2"},"overrides":{"deepmerge-ts":"^8.0.2","mysql2":"^3.22.0","effect":"^3.22.1"}}' > package.json \
 && npm install --omit=dev --no-audit --no-fund --no-package-lock \
 && chown -R nextjs:nodejs /app/migrate \
 && rm -rf /usr/lib/node_modules/npm /usr/lib/node_modules/corepack \
           /usr/bin/npm /usr/bin/npx /usr/bin/corepack /root/.npm

# License and attribution files (OSRB): see CONTAINER_THIRD_PARTY_NOTICES.md.
COPY LICENSE THIRD_PARTY_NOTICES.md CONTAINER_THIRD_PARTY_NOTICES.md OPEN_SOURCE_NOTICE /licenses/

USER nextjs

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD node -e "require('http').get('http://127.0.0.1:'+(process.env.PORT||3000)+'/',(r)=>process.exit(r.statusCode<500?0:1)).on('error',()=>process.exit(1))"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["node", "app/server.js"]
