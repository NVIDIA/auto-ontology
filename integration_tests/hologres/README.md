<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hologres integration tests

Use an isolated, SSL-enabled Hologres test database (4.0 or newer) with permission to
create and remove schemas and Dynamic Tables. The account must be able to
read its own query history and call `hg_dump_script`. Each test uses fresh
`ao_it_` schemas, synthetic data, reverse-order cleanup and a final
`DROP SCHEMA ... RESTRICT`. An empty log is a test failure.

Set `HG_HOST`, `HG_PORT`, `HG_DATABASE`, `HG_USER` and `HG_PASSWORD` through
your shell or secret manager. Keep them separate from `POSTGRES_*`, which
must point to an expendable **local** pgvector database whose name ends in
`_test`. Use a database owner for that local fixture. Its test-only foreign
data wrapper has no handler or remote connection and is rolled back.
The local catalog must have no database row matching `HG_DATABASE`.
The question test fixes the embeddings and model replies, then runs the real
retrieval, profiling and SQL execution paths.

```sh
uv sync --locked --extra kumo
uv run --no-sync alembic upgrade head
uv run --no-sync pytest auto_ontology/connectors/tests/test_hologres.py -q
uv run --no-sync pytest integration_tests/hologres -q -rs
```

To also exercise Hologres foreign table declarations, provide an authorized
`HG_FOREIGN_PROJECT` and `HG_FOREIGN_TABLE` with an `id BIGINT` column and
a working account mapping. That optional test reads metadata only. It skips
when no upstream fixture has been designated. The suite never creates user
mappings, grants privileges, or reads rows from a foreign table.
