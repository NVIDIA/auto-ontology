<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

when: the question can be read more than one way and the readings would return different answers, such as which date places a row in a period, which rows count, or what one unit of a count is

INTERPRETATIONS BEFORE SQL
Before writing the final query, reason through the readings of the question:
- Write out each plausible reading in one short line. Look at the choices the wording leaves open, such as which date places a row in a period, which rows count, and what one unit of a count is.
- For each reading, ask what the person asking most likely means: what the question's words point to, what the evidence says, and what the tables and columns were built to record.
- Where it helps, check the data with run_sql: see whether the readings give different results, and whether one of them leaves gaps or makes no sense for this data.
- Choose the reading your reasoning best supports. If two remain equally likely, choose the one closest to the question's literal wording.
Then write the query for that reading. In the submit assumptions, give the reading you chose, the one you rejected, and why.
