# NVIDIA Auto Ontology Helm Chart Overview

## Description

The NVIDIA Auto Ontology Helm chart deploys the Auto Ontology application on
Kubernetes. Auto Ontology drafts a semantic ontology from schemas, metadata, and
query history, connects business concepts to data, and provides context for
agentic analytics and natural-language SQL querying. Expert review and
certification remain important for business meaning and generated results.

The chart deploys the FastAPI backend, ingestion worker, Next.js frontend,
Postgres with pgvector, and an optional pgAdmin interface. It also includes
database migration Jobs, Services, persistent database storage, and configurable
Secrets. The backend and ingestion worker use the same application image with
different entrypoints. Model reasoning, embeddings, and reranking run through
configured external inference services; the chart does not package model weights.
The MCP server is deployed separately and is not a workload in this chart.

This Helm chart is ready for commercial or non-commercial use.

### License/Terms of Use

Auto Ontology is licensed under the [Apache License, Version 2.0](https://github.com/NVIDIA/auto-ontology/blob/main/LICENSE).
Third-party software deployed by the chart retains its respective licenses and
terms. Consult the [third-party notices](https://github.com/NVIDIA/auto-ontology/blob/main/THIRD_PARTY_NOTICES.md),
[container notices](https://github.com/NVIDIA/auto-ontology/blob/main/CONTAINER_THIRD_PARTY_NOTICES.md),
and the component-specific notices distributed with the frontend image. Referenced model services and externally retrieved materials
are governed by their own terms, conditions, and licenses.

You are responsible for ensuring that your use of NVIDIA provided models complies
with all applicable laws.

### Deployment Geography

Global.

### Release Date and Distribution

[Auto Ontology v1.5.0](https://github.com/NVIDIA/auto-ontology/releases/tag/v1.5.0)
was released on GitHub on December 22, 2026.

See the [NGC Catalog listing](https://catalog.ngc.nvidia.com/orgs/nvidia/helm-charts/auto-ontology)
for available chart versions.

Chart name: `auto-ontology`. Planned chart version: `1.5.0`.
Planned application version: `1.5.0`.

## Deployment Details

### Kubernetes Compatibility

**Versions Tested:** Kubernetes v1.35.9 in production and v1.35.8 in staging,
as reported by the engineering team. These identify the running deployment
environments; they are not a comprehensive Kubernetes compatibility matrix.

CI is configured to lint and package the chart using Helm v3.16.4 in the staging
publish workflow.

**Recommended Minimum Version:** Use a Kubernetes release currently supported by
your cluster provider. A project-specific minimum Kubernetes version has not
been declared; confirm compatibility with your target cluster before deployment.

The chart uses Kubernetes `apps/v1` workloads, Services, migration Jobs, Secrets,
and a PersistentVolumeClaim. See the
[CI chart validation workflow](https://github.com/NVIDIA/auto-ontology/blob/a8bc7ccff4cf03ab056126cd8ff90d9781a3b659/.github/workflows/staging-publish-chart.yml#L40).
Helm linting and packaging do not constitute installation or runtime testing
against a Kubernetes cluster.

### Installation and Configuration

Use the [deployment guide](https://github.com/NVIDIA/auto-ontology/blob/main/DEPLOYMENT.md)
to add the NVIDIA Helm repository, configure credentials and authorized data
connections, and install the chart:

```bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
helm install auto-ontology nvidia/auto-ontology --version 1.5.0 -f auto-ontology-secrets.yaml
```

The version-pinned command applies once chart version 1.5.0 is published.
Configure model-service API credentials, database credentials, and the initial
administrator in a protected values file or an externally managed Kubernetes
Secret. Set the application URL to the actual frontend origin. The frontend
Service defaults to ClusterIP; use port forwarding or configure ingress or an
appropriate Service type for the deployment.

The default image references for the backend/ingestion and frontend use the public
NVIDIA registry and match application version 1.5.0. Kubernetes pulls the configured
images when deploying the workloads. The database requires persistent storage;
select a suitable storage class and capacity for the environment. pgAdmin is an
optional administration component and can be disabled.

The application services run on CPU. Inference executes in the separately
configured model services, whose hardware, networking, and licensing requirements
must be satisfied by the deployment operator. Review data access, model endpoint
configuration, and permissions before processing sensitive information.

### Trustworthy AI and Responsible Use

NVIDIA believes Trustworthy AI is a shared responsibility and we have established
policies and practices to enable development for a wide array of AI applications.
Developers should work with their internal team to ensure this system meets
requirements for the relevant industry and use case and addresses unforeseen
product misuse.

Users are responsible for inputs and outputs. Users are responsible for ensuring
safe integration, including implementing guardrails as well as other safety
mechanisms, prior to deployment.

Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns
[here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).

# Get Help

See the [Auto Ontology README](https://github.com/NVIDIA/auto-ontology),
[Kubernetes deployment guide](https://github.com/NVIDIA/auto-ontology/blob/main/DEPLOYMENT.md),
and [Helm chart source](https://github.com/NVIDIA/auto-ontology/tree/main/helm/auto-ontology).
The [NGC chart listing](https://catalog.ngc.nvidia.com/orgs/nvidia/helm-charts/auto-ontology)
identifies the chart as having no Enterprise support.
