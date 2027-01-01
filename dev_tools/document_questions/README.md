<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Document questions

A fixed set of questions for checking chat's answers from uploaded documents. The
files and questions are made up, and the data questions run on the `pagila` demo
database.

1. Seed and ingest `pagila` (`dev_tools.fixtures.seed_local_postgres`, then
   `dev_tools.local_ingest`), with `CONNECTION_STRINGS` naming it.
2. Upload everything in `files/` except the `.license` files under **Settings → File
   Management**, and nothing else, then wait until each file is ready.
3. From the repo root:

   ```bash
   uv run python -m dev_tools.document_eval
   ```

Every question is asked twice, without and with document search, whatever the
**Documents in Chat** setting is. The output lists what failed and how many passed:

| Kind | Checks |
| --- | --- |
| `document` | Answered from a file, and cites it |
| `both` | A number from the data that needs a value from a file |
| `sql` | Data only: must do as well with the search on, and cite nothing |
| `none` | In neither: must say so |

Answers vary between runs. Use `--repeat 3` before drawing a conclusion, `--kind
sql` to ask one kind, and `--out` to keep every answer.

For your own set, copy `questions.json` and pass it with `--questions`. A question
is checked by any of `answer_sql` (the number it must state), `contains` and
`excludes` (patterns), and by `cites` (file names; empty for none).
