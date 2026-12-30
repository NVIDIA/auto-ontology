<!--
SPDX-FileCopyrightText: 2026 yitae jeong
SPDX-License-Identifier: Apache-2.0
-->

# Comparing a second read path against SQL

A plan for [#1098](https://github.com/NVIDIA/auto-ontology/issues/1098).
Could an external client check a read-only Neo4j projection of
the order data while Auto Ontology continues to answer through SQL? The client
would keep the second result out of the answer. No new connector or routing
API is assumed.

## Start with a result that looks right either way

Take [Wide World Importers question 17](https://github.com/NVIDIA/auto-ontology-eval/blob/10e956becb644fa4e20baefa9ef5e5b8f21479bf/datasets/wideworldimporters/evaluation.json#L162-L171)
and ask a separate follow-up.

> Which five suppliers sold the most units of items in Novelty Items or
> Clothing? Count each order line once, even if the item belongs to both
> groups. Break ties by ascending supplier ID.

Both ways of counting below rank suppliers **4, 5, 12, 1, 10**, in that order.

| Count quantity once per | Rows summed | Supplier 4 units |
| --- | ---: | ---: |
| Order line | 158,024 | 2,842,918 |
| Matching membership | 166,390 | 3,398,446 |

Checking only the ranking would accept 555,528 extra units for supplier 4.
The other four totals are 244,010, 137,217, 127,356 and 104,165 in both cases.

To reproduce this control from the [pinned CSVs](https://github.com/NVIDIA/auto-ontology-eval/tree/10e956becb644fa4e20baefa9ef5e5b8f21479bf/datasets/wideworldimporters/data),
resolve both names in Warehouse.StockGroups. Select the matching rows
in Warehouse.StockItemStockGroups. For the first row of the table, keep
distinct StockItemIDs before looking up Sales.OrderLines. For the second,
keep every membership. In both cases, get SupplierID from Warehouse.StockItems,
sum Quantity by supplier, then sort by total descending and supplier ID
ascending. The row counts cover all suppliers before taking five. Keep the
follow-up separate from the original benchmark score.

## What the external client would check

1. **Fix the meaning once.** Use the [MCP glossary tools](mcp.md) to inspect
   the Term and its mappings. The fixture would supply a reviewed definition
   version, scope, counting rule, parameters and input snapshot for both
   paths. A model's choice of database alone cannot identify the counting rule.
2. **Check before reading.** Require independent read permission for each
   path and evidence that the projection covers the same snapshot and
   mapping. If either is unknown, skip the second read and record why.
   Never use a projection to bypass a denied source read.
3. **Check each result against the fixture.** Compare all five ordered
   (supplier ID, units) pairs. On the fixed fixture, also compare the
   qualifying OrderLineIDs **with multiplicity** before aggregation.
   Each ID must occur once. Two paths can agree on the same wrong answer.
   Check the IDs with separate, reviewed fixture queries. The aggregate rows
   from `ask_question` cannot establish which lines contributed. Treat a
   truncated comparison as incomplete.
4. **Keep the primary answer independent.** Give the extra read its own
   time and concurrency limits. Return the SQL answer without waiting for
   the comparison. Record mismatches for review without logging raw order
   lines. Measure any contention the extra work causes on the primary path.

Run three controls before interpreting timings. The membership count above
must fail the once-per-line check. A stale projection must receive no query.
A timed-out comparison must leave the SQL answer unchanged and count as a
miss for the second path.

## Would changing the route help?

Replay the same scheduled requests separately through each fixed path and
the proposed policy. This separates the cost of running two reads in parallel
from the cost of choosing one. Fix the deadline and request mix before the
run. Count complete, correct answers by the deadline over **all scheduled
requests**. A fallback gets the remaining time on the original clock and
counts as one request. Keep skips, rejections and failures in the denominator.

Report which requests gained or lost an on-time answer by operation. Show
p50, p95 and p99 for complete correct replies alongside the counts. Rejecting
slow work can lower p95 while the number of on-time answers stays flat.
Include decision and queue time, and account separately for building and
refreshing the projection.
