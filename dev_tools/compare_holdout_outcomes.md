<!--
SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
SPDX-License-Identifier: Apache-2.0
-->

# Comparing reviewed outcomes on a fixed panel

Run `python -m dev_tools.compare_holdout_outcomes --project books panel.csv before.csv after.csv`
on approved **answerable** cases only. Freeze the panel before either run.
Keep the source snapshot and grading rubric fixed, and grade each run independently.

| CSV | Header | Example rows |
|---|---|---|
| Panel | `project,case_id,group` | `books,t1,holdout` and `books,t2,control` |
| Before | `project,case_id,outcome` | `books,t1,wrong` and `books,t2,correct` |
| After | `project,case_id,outcome` | `books,t2,refused` and `books,t1,correct` |

This example gains one holdout and loses one control to a new refusal.
Refusals can overlap with regressions. A missing run result is an error.
Only aggregate counts leave the tool. Use opaque IDs and keep ungradable cases
and tasks where a refusal is correct out of this panel.
