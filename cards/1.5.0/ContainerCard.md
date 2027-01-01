# NVIDIA Auto Ontology Overview

## Description

NVIDIA Auto Ontology is an open library and application that drafts an ontology
from database schemas, metadata, and query history. It provides a semantic layer
that connects business concepts to data, supports expert editing and certification,
and exposes that context to agents through MCP and APIs. Its initial use case is
structured data analytics, including natural-language questions translated into SQL.
Expert review remains necessary for definitions and business logic.

The application containers provide a Python FastAPI backend and ingestion service,
a Next.js frontend, and a separately deployed MCP server. Configured model services
support reasoning, embeddings, and reranking.

The container components are ready for commercial or non-commercial use.

### License/Terms of Use

Auto Ontology is released under the [Apache License 2.0](https://github.com/NVIDIA/auto-ontology/blob/main/LICENSE).
By pulling and using this container, you accept the terms and conditions of this license.

This container includes third-party open source software; see `/licenses/` inside
the image (`THIRD_PARTY_NOTICES.md`, `CONTAINER_THIRD_PARTY_NOTICES.md`, and
`OPEN_SOURCE_NOTICE`). External model services and retrieved materials are governed
by their respective terms, conditions, and licenses.

You are responsible for ensuring that your use of NVIDIA provided models complies
with all applicable laws.

### Deployment Geography

Global.

### Release Date

[Auto Ontology v1.5.0](https://github.com/NVIDIA/auto-ontology/releases/tag/v1.5.0)
was released on GitHub on December 22, 2026.

See the NGC Catalog for available container versions:

- [Backend and ingestion](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology)
- [Frontend](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-frontend)
- [MCP server](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-mcp)

## Program Classes

The Auto Ontology containers include the following software services. Each service
is packaged in its application image and is pulled automatically when its
Kubernetes or Compose deployment starts.

| Name & Link | Use Case | How to Pull |
| --- | --- | --- |
| [Auto Ontology backend and ingestion services](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology) | Serve semantic-layer REST APIs, ingest authorized data sources, and compile ontology context. | Automatic |
| [Auto Ontology frontend](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-frontend) | Provide the web interface for ontology management, querying, and administration. | Automatic |
| [Auto Ontology MCP server](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-mcp) | Expose semantic query and ontology exploration tools to authorized agents through MCP. | Automatic |

The software references the following external NVIDIA model services. Operators
manually configure service endpoints and credentials; Auto Ontology calls those
services during use and does not download model weights into its application
containers. Manual below refers to configuring access to each model service.

| Name & Link | Use Case | How to Pull |
| --- | --- | --- |
| [nvidia/nemotron-3.5-lightning-30b-a3b](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard) | Reasoning and non-reasoning language-model roles. | Manual |
| nvidia/nemotron-3.5-embed-1b | Generate embeddings for semantic retrieval. | Manual |
| nvidia/nemotron-3.5-rerank-8b | Rerank retrieval candidates. | Manual |

## Deployment Details

Auto Ontology is downloadable software distributed through GitHub and the public
NGC Catalog. The Kubernetes deployment uses Helm. Install the Auto Ontology chart,
configure model endpoint credentials, database credentials and an administrator,
and provide authorized data connections. The frontend talks to the backend;
the ingestion service builds the catalog and semantic context. The MCP server is
a separate HTTP client of the backend API and uses each caller's authorization.

See the [deployment instructions](https://github.com/NVIDIA/auto-ontology/blob/main/DEPLOYMENT.md)
and [MCP documentation](https://github.com/NVIDIA/auto-ontology/blob/main/docs/mcp.md).
Docker Compose is also documented for local use.

### Supported Hardware Microarchitecture Compatibility

The backend/ingestion, frontend, and MCP application containers run on CPU only;
NVIDIA GPU acceleration within these application containers is Not Applicable.
Model inference runs in separate services at the configured endpoints. Hardware
requirements for self-hosted inference depend on the selected model and serving
environment.

For the optional self-hosted NVIDIA NIM model service, the standard NVIDIA model
hardware guidance applies:

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA’s hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.

This guidance concerns the separate model service, rather than a GPU requirement
or measured performance claim for the Auto Ontology application containers.

## References

- [Auto Ontology source and overview](https://github.com/NVIDIA/auto-ontology)
- [Architecture](https://github.com/NVIDIA/auto-ontology/blob/main/docs/architecture.md)
- [Authentication](https://github.com/NVIDIA/auto-ontology/blob/main/docs/authentication.md)
- [Source license](https://github.com/NVIDIA/auto-ontology/blob/main/LICENSE)
- [Third-party notices](https://github.com/NVIDIA/auto-ontology/blob/main/THIRD_PARTY_NOTICES.md)
- [Container notices](https://github.com/NVIDIA/auto-ontology/blob/main/CONTAINER_THIRD_PARTY_NOTICES.md)

## Container Version(s)

Planned release versions:

- Backend/ingestion v1.5.0 - FastAPI backend and ingestion worker, with different entrypoints; image repository `nvcr.io/nvidia/auto-ontology`.
- Frontend v1.5.0 - Next.js user interface; image repository `nvcr.io/nvidia/auto-ontology-frontend`.
- MCP v1.5.0 - Separately deployed MCP server; image repository `nvcr.io/nvidia/auto-ontology-mcp`.

## Security Common Vulnerabilities and Exposures (CVEs)

Please review the Security Scanning tab on NGC to view the latest security scan results.
For certain open-source vulnerabilities listed in the scan results, NVIDIA provides a response in the form of a Vulnerability Exploitability eXchange (VEX) document. The VEX information can be reviewed and downloaded from the Security Scanning tab.

- [Backend/ingestion container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology)
- [Frontend container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-frontend)
- [MCP container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/auto-ontology-mcp)

## Ethical Considerations

NVIDIA believes Trustworthy AI is a shared responsibility and we have established
policies and practices to enable development for a wide array of AI applications.
Developers should work with their internal developer team to ensure these software
components meet requirements for the relevant industry and use case and address
unforeseen product misuse.

Users are responsible for inputs and outputs. Users are responsible for ensuring safe integration, including implementing guardrails as well as other safety mechanisms, prior to deployment.

Generated ontology definitions, SQL and answers require validation against the
underlying data and intended business meaning. Deployers should restrict database
and model-service access to authorized use, assess handling of sensitive metadata
and query content, and review model outputs before consequential use.

Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).

# Get Help

## Getting Started with Auto Ontology

See the [Auto Ontology README](https://github.com/NVIDIA/auto-ontology#quickstart)
and [deployment guide](https://github.com/NVIDIA/auto-ontology/blob/main/DEPLOYMENT.md).
The NGC listings identify these containers as having no Enterprise support.


## Getting started with the NIM

Deploying and integrating the NIM is straightforward thanks to our industry standard APIs. Visit the NIM Container page for release documentation, deployment guides and more [the hyperlink](https://catalog.ngc.nvidia.com/orgs/nim/teams/nvidia/containers/nemotron-3.5-lightning-30b-a3b).

For optional self-hosted reasoning inference, deploy the NVIDIA Nemotron model
service separately and configure Auto Ontology to use its endpoint.

The NIM is a separately distributed inference service with its own governing
terms and hardware requirements. The Auto Ontology application images remain
available through the application container links above.
