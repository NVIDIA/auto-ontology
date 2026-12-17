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
permissions. If a search index suggests a Term, look up its approved revision
before using the suggested definition.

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
| A search index still lists a superseded definition | The current request uses the approved revision or stops if it cannot be resolved. |
| An agent switches departments but the numeric answer happens to match | The old scope cannot authorize the new use. |
| A definition advances during generation | A current request is rechecked. An authorized historical request can still identify revision 7. |

The outstanding policy decision is whether a disputed proposal should suspend
current answers or leave the last reviewed revision active with a warning.
Record the choice per scope and test it explicitly. A model may request a
review. Only the service should decide whether an answer can be released.
