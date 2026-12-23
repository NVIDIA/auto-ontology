<!--
SPDX-FileCopyrightText: 2026 yitae jeong
SPDX-License-Identifier: Apache-2.0
-->

# Sharing a reviewed Term across agent handoffs

Design proposal for [#269](https://github.com/NVIDIA/auto-ontology/issues/269),
dependent on retained revisions in [#268](https://github.com/NVIDIA/auto-ontology/issues/268).
The references and operations below are proposed behavior. They are not API
fields available today.

## Which definition did the first agent use?

An analyst asks a sales agent for the top suppliers by units ordered. A second
agent prepares a campaign report and a third checks the result. All three see
the same products. Sales counts each qualifying line once. Campaigns might
credit its quantity to each matching group. The second agent needs to know
which rule produced the first answer before deciding whether to reuse it.

This can be tested with a variation on [WideWorldImporters question 17](https://github.com/NVIDIA/auto-ontology-eval/blob/10e956becb644fa4e20baefa9ef5e5b8f21479bf/datasets/wideworldimporters/evaluation.json#L162-L171).
Filter the order lines to items in Novelty Items or Clothing. Rank by summed
quantity, then ascending supplier ID. A membership test with `EXISTS` gives
supplier 4 a total of 2,842,918 units. Joining each matching membership before
summing gives 3,398,446. The top five supplier IDs stay in the same order.
Both departments and their policies are hypothetical.

## The smallest useful handoff

Let the first agent pass an opaque reference to a reviewed definition. The
service resolves it for the receiving principal. The reference grants no
access. Keep the following facts on the service side.

| Fact | Why it matters |
| --- | --- |
| Source, business scope and stable Term ID | The same label can refer to different definitions. |
| Approved revision and aggregation grain | A rename can preserve meaning. A change of counting unit can change the answer. |
| Source snapshot or freshness evidence | Identical definitions can produce different totals after new orders arrive. |

The receiving agent asks either for the current approved definition or for an
explicit historical revision. Check access for the receiving principal before
returning metadata or rows. Resolve ambiguous scope with the user. If historical
data is unavailable, say which part can still be verified. An old definition
alone cannot reproduce a past total.

For the first implementation, resolve the definition and run a fresh query.
Reusing rows would also require matching the query, parameters, effective row
access and data snapshot. Keep that optimization out of the initial change.

A workflow checkpoint can hold the reference. Keep pending query rows and
unreleased totals out of the checkpoint. Otherwise, a second agent could
recover a value from an intermediate step after the release check withheld
it. On resume, resolve the reference under the receiving principal's current
permissions. If a search index suggests a Term, resolve it against the
approval record for the requested scope and time.

## When the search index falls behind

An order has two lines. The item on the 10-unit line belongs to both groups.
The item on the 5-unit line belongs to one. Revision 7 counts each line once
(15 units). Revision 8 credits each matching group (25 units). Keep the order
fixed and delay the index update after approving revision 8.

| Request | Index points to | Approved for this request | Expected result |
| --- | --- | --- | --- |
| Current, just after approval | 7 | 8 | Resolve 8 and compute 25, or hold the answer. |
| Current, after the index catches up | 8 | 8 | Compute 25. |
| Explicitly as of revision 7, with access and the original data | 8 | 7 | Compute 15 using the retained definition. |
| Same historical request after access is revoked | 8 | None | Withhold the result. |

During the delay, the latest indexed entry is already out of date. After the
update, filtering for the latest entry would hide a retained definition that
the reader may still use.

## When the order changes but the Term stays the same

Now correct the second line from 5 units to 7. Revision 8 still counts the
first line twice. A reader asking for “the total under revision 8” could
mean either 25 or 27 units. Ask which order snapshot to use if the request
does not say and the scope has no default.

| Request | Calculation | Expected result |
| --- | --- | --- |
| Current total under revision 8 | 10 × 2 + 7 | 27 units |
| Reproduce the earlier report under revision 8 | 10 × 2 + 5 | 25 units if the original rows are retained and accessible |
| Reproduce that report after the original rows expire | No source snapshot | Say the earlier total cannot be reproduced |

A matching Term revision is insufficient to reuse the earlier total. In
particular, substituting today's rows would change the historical report.

## When the evidence changes but the total stays the same

Go back to the 25 units before the correction. Suppose the report requires
a reviewer to approve the specific source revision used. The reviewer
approves revision A of `Q1-Table-1`. The publisher then reissues exactly
the same rows as revision B under the same label. The total, citation and
even a hash of the rows still match. None identifies which revision the
reviewer approved.

Keep Term revision 8 and the reader's permissions fixed. Check access on
each request.

| Request | Resolved source | Can the report use the review of A? |
| --- | --- | --- |
| Retry publication with the same key and payload | A | Yes. Return the recorded outcome. |
| Request the current report after the reissue | B | No. Hold it for review of B. |
| Reproduce the report as of A after the reissue | A | Yes, if A is retained. |

For this policy, record the immutable source revision ID with the review.
At release, compare it with the ID resolved for the request. Running the query
again confirms the total but cannot establish approval.

## Two writers, two readers

1. Editors A and B both propose a change to the same Term from revision 7.
   Check the authenticated editor's authority and compare the base revision
   atomically. Record both proposals. Once one is approved as revision 8,
   mark the incompatible proposal for review. Never apply it silently over 8.
2. Bind each retry key to the editor, scope and payload. Reauthorize on retry.
   An identical retry returns its recorded outcome. Reject a changed payload
   under the same key. Keep review decisions and their reasons in the history.
3. Each reader resolves the definition and its source mappings from one
   committed catalog view. End the transaction before calling a model or
   querying a remote source. Carry the reference across that gap.
4. Before recording an answer for release, recheck the receiving principal,
   requested scope and revision in the same transaction as the decision.
   A stale current request must be recomputed or held. A historical request
   may use the retained revision if policy allows. A revocation blocks either.
   This check cannot recall an answer already delivered.

## Acceptance cases for a prototype

Use two independent database sessions. Place the commit deliberately between
reads or after both writers have read the same base. Test the observed decisions
against the approved records without asking a model to grade its own output.

| Schedule | Expected observation |
| --- | --- |
| One approved definition, two authorized readers | Both can answer. An agent that always asks for review fails this case. |
| One atomic update changes two mappings between a reader's two lookups | Each response sees either the complete old pair or the complete new pair. |
| Two conflicting approvals based on revision 7 | At most one advances the head. Both proposals remain inspectable. |
| A retry arrives after authorization was revoked | No previous result is disclosed. |
| Access is revoked between computing a total and recording its release | The release is blocked. Resuming from an intermediate checkpoint cannot recover the total. |
| Pause index updates, approve revision 8, then resume updates | While access stays fixed, the historical request can use 7 before and after catch-up. The current request must never use 7. |
| Refresh the order lines while retaining the same approved definition | A current request can use a fresh query. If the old data is unavailable, report that the historical total cannot be reproduced. |
| Reissue identical rows under a new source revision when review is revision-specific | Hold the current report. An authorized reader can still reproduce the reviewed version if retained. |
| An agent switches departments but the numeric answer happens to match | The old scope cannot authorize the new use. |
| A definition advances during generation | A current request is rechecked. An authorized historical request can still identify revision 7. |

The outstanding policy decision is whether a disputed proposal should suspend
current answers or leave the last reviewed revision active with a warning.
Record the choice per scope and test it explicitly. A model may request a
review. Only the service should decide whether an answer can be released.
