<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Notices

Auto-Ontology — Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.

This product includes the third-party open-source software listed below.
The complete text of each license referenced here is reproduced in the
`licenses/` folder of the corresponding upstream project, or is available
at the URL provided. Inclusion of an OSS component on this list does not
imply that the component is statically or dynamically linked into every
build artifact — see `pyproject.toml`, `frontend/package.json`, and the
`Dockerfile`s for actual dependency graphs.

---

## Backend (Python — `pyproject.toml`)

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| Alembic | >=1.19.1 | MIT | https://github.com/sqlalchemy/alembic |
| apache-ossie-nvidia-auto-ontology | git (`nvidia`) | Apache-2.0 | https://github.com/apache/ossie-converters |
| azure-identity (optional `fabric` extra) | >=1.27.0 | MIT | https://github.com/Azure/azure-sdk-for-python |
| boto3 | >=1.35.0 | Apache-2.0 | https://github.com/boto/boto3 |
| cryptography | >=50.0.1 | Apache-2.0 OR BSD-3-Clause | https://github.com/pyca/cryptography |
| databricks-sql-connector (`databricks-sql-connector[pyarrow]`) | >=4.4.0 | Apache-2.0 | https://github.com/databricks/databricks-sql-python |
| docling-core (installed by `docling-slim`) | >=2.109.0 | MIT | https://github.com/docling-project/docling-core |
| docling-slim (`docling-slim[convert-core,format-html,format-office]`) | >=2.159.2 | MIT | https://github.com/docling-project/docling |
| DuckDB | >=1.5.5 | MIT | https://github.com/duckdb/duckdb-python |
| FastAPI | >=0.141.1 | MIT | https://github.com/fastapi/fastapi |
| HTTPX | >=0.28.1 | BSD-3-Clause | https://github.com/encode/httpx |
| hvac | >=2.4.0 | Apache-2.0 | https://github.com/hvac/hvac |
| importlib-metadata | >=8.7.1 | Apache-2.0 | https://github.com/python/importlib_metadata |
| kumo-relational-client (`kumo-relational-client[relational]`) | >=1.0.0,<2 | Apache-2.0 — see note below | https://github.com/NVIDIA/kumo-relational-client |
| langchain-core | >=1.6.1 | MIT | https://github.com/langchain-ai/langchain |
| langchain-nvidia-ai-endpoints | >=1.4.3 | MIT | https://github.com/langchain-ai/langchain-nvidia |
| langchain-openai | >=1.3.0,<1.3.5 | MIT | https://github.com/langchain-ai/langchain |
| langchain-postgres | >=0.0.17 | MIT | https://github.com/langchain-ai/langchain-postgres |
| mysql-connector-python | >=26.7.0 | GPL-2.0 with Universal FOSS Exception — see note below | https://github.com/mysql/mysql-connector-python |
| NumPy | >=2.5.2 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://github.com/numpy/numpy |
| openai | ==2.44.0 | Apache-2.0 | https://github.com/openai/openai-python |
| oracledb (python-oracledb) | >=26.1.0 | Apache-2.0 OR UPL-1.0 | https://github.com/oracle/python-oracledb |
| pandas | >=2.3.3,<3 | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| Pillow | >=13.0.0 | MIT-CMU — see note below | https://github.com/python-pillow/Pillow |
| presto-python-client | >=0.8.4,<0.9 | Apache-2.0 | https://github.com/prestodb/presto-python-client |
| psycopg (`psycopg[binary]`) | >=3.3.4 | LGPL-3.0-only — see note below | https://github.com/psycopg/psycopg |
| psycopg-pool | >=3.3.1 | LGPL-3.0-only | https://github.com/psycopg/psycopg |
| pure-sasl | >=0.6.2 | MIT | https://github.com/thobbs/pure-sasl |
| Pydantic | >=2.13.5 | MIT | https://github.com/pydantic/pydantic |
| pyheavydb | >=8.0.1.post1 | Apache-2.0 | https://github.com/heavyai/pyheavydb |
| PyHive (`pyhive[hive-pure-sasl]`) | >=0.7.0 | Apache-2.0 | https://github.com/dropbox/PyHive |
| pyjks | >=20.0.0 | MIT | https://github.com/kurtbrose/pyjks |
| pyodbc (optional `fabric` extra) | >=5.3.0 | MIT | https://github.com/mkleehammer/pyodbc |
| pypdfium2 | >=5.16.0 | BSD-3-Clause OR Apache-2.0 — see note below | https://github.com/pypdfium2-team/pypdfium2 |
| python-docx (installed by `docling-slim`) | >=1.2.0 | MIT | https://github.com/python-openxml/python-docx |
| python-dotenv | >=1.2.3 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| python-multipart | >=0.0.32 | Apache-2.0 | https://github.com/Kludex/python-multipart |
| python-pptx (installed by `docling-slim`) | >=1.0.2 | MIT | https://github.com/scanny/python-pptx |
| PyYAML | >=6.0.3 | MIT | https://github.com/yaml/pyyaml |
| regex | >=2026.7.19 | Apache-2.0 AND CNRI-Python | https://github.com/mrabarnett/mrab-regex |
| Requests | >=2.34.2 | Apache-2.0 | https://github.com/psf/requests |
| snowflake-connector-python | >=4.7.2 | Apache-2.0 | https://github.com/snowflakedb/snowflake-connector-python |
| SQLAlchemy | >=2.0.52 | MIT | https://github.com/sqlalchemy/sqlalchemy |
| SQLGlot (`sqlglot[c]`) | >=30.17.0 | MIT | https://github.com/tobymao/sqlglot |
| Thrift | >=0.24.0 | Apache-2.0 | https://github.com/apache/thrift |
| thrift-sasl | >=0.4.3 | Apache-2.0 | https://github.com/cloudera/thrift_sasl |
| tqdm | >=4.70.0 | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| trino | >=0.339.0 | Apache-2.0 | https://github.com/trinodb/trino-python-client |
| Uvicorn (`uvicorn[standard]`) | >=0.52.4 | BSD-3-Clause | https://github.com/Kludex/uvicorn |

The `binary` extra installs the `psycopg-binary` wheel, which bundles
prebuilt native libraries rather than linking the system ones. Those carry
their own licenses and are redistributed inside any image built from this
repo: libpq (PostgreSQL License), OpenSSL 3 (Apache-2.0), MIT Kerberos
(MIT-style), and OpenLDAP (OpenLDAP Public License). Building against a
system libpq instead — `psycopg[c]` or plain `psycopg` — avoids bundling
them.

The `pyarrow` extra of `databricks-sql-connector` installs Apache Arrow's
`pyarrow` (Apache-2.0), whose wheel bundles the Arrow C++ libraries and
their own notices.

The `c` extra of `sqlglot` installs `sqlglotc` (MIT, same project), prebuilt
mypyc-compiled extension modules for SQLGlot's tokenizer, parser and
generator. The wheels embed mypyc's runtime library, part of mypy (MIT).

The `pypdfium2` wheel bundles a prebuilt PDFium (BSD-3-Clause) and the
libraries built into it, among them FreeType, HarfBuzz, ICU, libjpeg-turbo,
OpenJPEG, libpng, libtiff, Little CMS and zlib. Their license texts ship in the
wheel under `BUILD_LICENSES/`.

The `Pillow` wheel likewise bundles the image libraries it is built with; their
license texts are in the wheel's `LICENSE`.

`mysql-connector-python` is licensed under GPL-2.0 with Oracle's Universal
FOSS Exception, which lets it be combined with software under OSI-approved
licenses such as Apache-2.0. It is used unmodified.

`kumo-relational-client[relational]` resolves to NVIDIA wheels vendored under
`vendor/wheels/`: `kumo-relational-client` 1.0.0, `kumo-connectors` 1.0.0 and
`kumo-relational-engine` 1.0.0, all Apache-2.0. `kumo-relational-engine`
bundles Mermaid (MIT); its license text ships in the wheel as
`kumo_relational_engine/rfm/assets/MERMAID_LICENSE`.

The optional `fabric` extra (`uv sync --extra fabric`, or the backend image
built with `--build-arg WITH_FABRIC=true`) installs `pyodbc` and
`azure-identity`; the latter pulls in `azure-core`, `msal` and
`msal-extensions`, all MIT. The extra is not installed by default.

The optional `odbc` extra (`uv sync --extra odbc`, or the backend image built
with `--build-arg WITH_ODBC=true`) installs `pyodbc`, MIT. The image then also
installs Ubuntu's `unixodbc` package (unixODBC; its libraries are LGPL-2.1),
used unmodified. Neither is installed by default.

### Backend development dependencies (not redistributed)

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| HTTPX | >=0.28.1 | BSD-3-Clause | https://github.com/encode/httpx |
| pytest | >=9.1.1 | MIT | https://github.com/pytest-dev/pytest |
| Ruff | >=0.16.5 | MIT | https://github.com/astral-sh/ruff |

### Release tooling (`release` dependency group, not redistributed)

Installed only by the Helm chart release workflow to run
`dev_tools/release_helm_chart.py`.

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| ngcsdk | >=4.37.0 | Apache-2.0 | https://ngc.nvidia.com/ |
| PyYAML | >=6.0.3 | MIT | https://github.com/yaml/pyyaml |

### Sample databases (test fixtures, not redistributed in any build artifact)

Vendored under `dev_tools/fixtures/sql/` and used only to seed local development and
test databases. See `dev_tools/fixtures/sql/README.md` for provenance and for the
modifications made to Pagila.

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| Pagila | pagila-v3.1.0 (trimmed; see `dev_tools/fixtures/sql/README.md`) | MIT | https://github.com/devrimgunduz/pagila |
| Chinook Database | master (unmodified) | MIT | https://github.com/lerocha/chinook-database |

Pagila is Copyright (c) Devrim Gündüz. Chinook is Copyright (c) 2008-2024 Luis
Rocha. Both are distributed under the MIT licence; the full licence text
accompanies each upstream project at the URLs above.

---

## Frontend (Node.js — `frontend/package.json`)

### Runtime dependencies

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| @better-auth/api-key | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| @better-auth/core | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| @better-auth/mcp | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| @better-auth/oauth-provider | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| @better-auth/sso | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| @nvidia/foundations-react-core (Kaizen UI) | ^0.604.1 | Apache-2.0 | https://www.npmjs.com/package/@nvidia/foundations-react-core |
| @prisma/adapter-pg | ^7.7.0 | Apache-2.0 | https://github.com/prisma/prisma |
| @prisma/client | ^7.7.0 | Apache-2.0 | https://github.com/prisma/prisma |
| @sigma/node-border | ^3.0.0 | MIT | https://github.com/jacomyal/sigma.js |
| @tanstack/react-query | ^5.103.2 | MIT | https://github.com/TanStack/query |
| axios | ^1.20.0 | MIT | https://github.com/axios/axios |
| better-auth | 1.7.4 | MIT | https://github.com/better-auth/better-auth |
| d3-force | ^3.0.0 | ISC | https://github.com/d3/d3-force |
| dayjs | ^1.11.21 | MIT | https://github.com/iamkun/dayjs |
| dotenv | ^17.4.2 | BSD-2-Clause | https://github.com/motdotla/dotenv |
| graphology | ^0.26.0 | MIT | https://github.com/graphology/graphology |
| jose | ^6.1.0 | MIT | https://github.com/panva/jose |
| Next.js (next) | 16.4.6 | MIT | https://github.com/vercel/next.js |
| node-postgres (pg) | ^8.20.0 | MIT | https://github.com/brianc/node-postgres |
| React (react) | 19.2.4 | MIT | https://github.com/facebook/react |
| React DOM (react-dom) | 19.2.4 | MIT | https://github.com/facebook/react |
| sigma | ^3.0.3 | MIT | https://github.com/jacomyal/sigma.js |
| zod | ^4.4.3 | MIT | https://github.com/colinhacks/zod |

### Frontend development / build dependencies

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| @svgr/webpack | ^8.1.0 | MIT | https://github.com/gregberge/svgr |
| @tailwindcss/postcss | ^4 | MIT | https://github.com/tailwindlabs/tailwindcss |
| @types/d3-force | ^3.0.10 | MIT | https://github.com/DefinitelyTyped/DefinitelyTyped |
| @types/node | ^20 | MIT | https://github.com/DefinitelyTyped/DefinitelyTyped |
| @types/pg | ^8.20.0 | MIT | https://github.com/DefinitelyTyped/DefinitelyTyped |
| @types/react | ^19 | MIT | https://github.com/DefinitelyTyped/DefinitelyTyped |
| @types/react-dom | ^19 | MIT | https://github.com/DefinitelyTyped/DefinitelyTyped |
| ESLint | ^9 | MIT | https://github.com/eslint/eslint |
| eslint-config-next | 16.3.8 | MIT | https://github.com/vercel/next.js |
| Prettier | ^3.8.1 | MIT | https://github.com/prettier/prettier |
| Prisma CLI (prisma) | ^7.7.0 | Apache-2.0 | https://github.com/prisma/prisma |
| Tailwind CSS | ^4 | MIT | https://github.com/tailwindlabs/tailwindcss |
| ts-morph | ^28.0.0 | MIT | https://github.com/dsherret/ts-morph |
| tsx | ^4.23.11 | MIT | https://github.com/privatenumber/tsx |
| TypeScript | ^5 | Apache-2.0 | https://github.com/microsoft/TypeScript |
| Vite | ^8.3.0 | MIT | https://github.com/vitejs/vite |
| Vitest | ^4.1.11 | MIT | https://github.com/vitest-dev/vitest |

---

## MCP server (Python — `mcp/pyproject.toml`)

### Runtime dependencies

| Component | Version | License | Project URL |
| --- | --- | --- | --- |
| FastMCP | >=3.2.4,<4 | Apache-2.0 | https://github.com/PrefectHQ/fastmcp |
| HTTPX | >=0.28.1 | BSD-3-Clause | https://github.com/encode/httpx |
| Pydantic | >=2 | MIT | https://github.com/pydantic/pydantic |
| python-dotenv | >=1.0 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |

---

## License texts

- **Apache License 2.0** — see [`LICENSE`](./LICENSE) in this repository, or
  https://www.apache.org/licenses/LICENSE-2.0.
- **MIT License** — https://opensource.org/license/mit/
- **BSD 2-Clause "Simplified" License** — https://opensource.org/license/bsd-2-clause/
- **BSD 3-Clause "New" or "Revised" License** — https://opensource.org/license/bsd-3-clause/
- **GNU Lesser General Public License v3.0 only (LGPL-3.0-only)** —
  https://www.gnu.org/licenses/lgpl-3.0.html
- **GNU General Public License v2.0 (GPL-2.0)** —
  https://www.gnu.org/licenses/old-licenses/gpl-2.0.html; **Universal FOSS
  Exception, Version 1.0** — https://oss.oracle.com/licenses/universal-foss-exception/
- **MIT-CMU License** — https://spdx.org/licenses/MIT-CMU.html
- **CNRI Python License (CNRI-Python)** — https://opensource.org/license/cnri-python/
- **ISC License** — https://opensource.org/license/isc-license-txt/
- **PostgreSQL License** — https://opensource.org/license/postgresql/
- **OpenLDAP Public License** — https://www.openldap.org/software/release/license.html

The Apache 2.0 license under which Auto-Ontology is distributed is fully compatible
with each of the licenses listed above when those components are used as
unmodified upstream dependencies. If you redistribute any modified copy of
a third-party component, you must preserve and follow the terms of that
component's original license in addition to the terms of `LICENSE`.

---

## Updating this file

The tables above list the **direct** dependencies declared in
`pyproject.toml` and `frontend/package.json`, not the full transitive
closure. When adding, removing, or upgrading a direct dependency, update
the corresponding row in the same change. For the resolved closure and its
pinned versions, see `uv.lock` and `frontend/pnpm-lock.yaml`.
