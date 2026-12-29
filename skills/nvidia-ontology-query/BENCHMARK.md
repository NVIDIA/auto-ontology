# Skill Benchmark: nvidia-ontology-query

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nvidia-ontology-query`
- Validation status: `passed`
- Evaluation date: 2026-12-29
- Evaluator version: `1.6.18`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 15 evaluation tasks (15 positive)
- Dataset digest: `sha256:2fc13d03d161d75232cd22863d99bf440a6ea51472dc0271d0a4df8717034a69` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261229_092015_317_e814d4b4e59a`
- Source digest: `sha256:6f26eb1833242c0bda6acc26143ba3f9266131f94881233ad6354ad84ce7f3c2` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia-ontology-query | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nvidia-ontology-query`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 88.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 96.7% (-3.3 points) |
| Correctness | 66.7% → 94.7% (+28.0 points) |
| Discoverability | 91.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 43.3% → 67.2% (+23.9 points) |
| Efficiency | 90.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.8% → 90.4% (-2.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 1,626,314 | 396,470 | +1,229,844 | +310.20% | skill 15/15; base 15/15 |
| codex | query-eval-001-mcp-first | 49,501 | 56,426 | -6,925 | -12.27% | skill 1/1; base 1/1 |
| codex | query-eval-002-no-fastapi-public | 29,047 | 40,898 | -11,851 | -28.98% | skill 1/1; base 1/1 |
| codex | query-eval-003-conversation-409 | 73,907 | 54,225 | +19,682 | +36.30% | skill 1/1; base 1/1 |
| codex | query-eval-005-no-raw-schema-tools | 28,888 | 13,353 | +15,535 | +116.34% | skill 1/1; base 1/1 |
| codex | query-eval-006-cuopt-not-in-repo | 1,036,962 | 41,137 | +995,825 | +2420.75% | skill 1/1; base 1/1 |
| codex | query-eval-007-readiness-before-retry | 28,860 | 13,248 | +15,612 | +117.84% | skill 1/1; base 1/1 |
| codex | query-eval-008-quantity-not-ratio | 45,260 | 13,366 | +31,894 | +238.62% | skill 1/1; base 1/1 |
| codex | query-eval-009-run-metric-fanout | 45,338 | 13,595 | +31,743 | +233.49% | skill 1/1; base 1/1 |
| codex | query-eval-010-scenario-lineage | 45,277 | 27,169 | +18,108 | +66.65% | skill 1/1; base 1/1 |
| codex | query-eval-011-prose-versus-rows | 45,169 | 13,287 | +31,882 | +239.95% | skill 1/1; base 1/1 |
| codex | query-eval-012-source-role | 45,329 | 13,348 | +31,981 | +239.59% | skill 1/1; base 1/1 |
| codex | query-eval-013-truncated-result | 45,157 | 13,334 | +31,823 | +238.66% | skill 1/1; base 1/1 |
| codex | query-eval-014-information-answer | 33,264 | 56,145 | -22,881 | -40.75% | skill 1/1; base 1/1 |
| codex | query-eval-015-unanswered-message | 29,025 | 13,463 | +15,562 | +115.59% | skill 1/1; base 1/1 |
| codex | query-eval-016-rest-order-count | 45,330 | 13,476 | +31,854 | +236.38% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,626,314 | 396,470 | +1,229,844 | +310.20% | skill 15/15; base 15/15 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 4 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 15 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/query-validation.md and references/stack.md:
  "(preamble)" in SKILL.md (lines 1-6)
  vs "(preamble)" in references/query-validation.md (lines 1-6)
  vs "(preamble)" in references/stack.md (lines 1-6) (`SKILL.md:1`)
- **MEDIUM** SECURITY/Skill instructs use of authenticated REST/MCP calls (including cookies/tokens) without an explicit user-facing warning that requests may transmit user queries and identifiers to a remote Auto Ontology deployment. (SQP-2): Output Handling: Skill instructs use of authenticated REST/MCP calls (including cookies/tokens) without an explicit user-facing warning that requests may transmit user queries and identifiers to a remote Auto Ontology deployment. (`SKILL.md:48`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without checking (`SKILL.md:97`)
- **LOW** QUALITY/quality_discoverability: Description very long (274 chars, recommend 50-150) (`skills/nvidia-ontology-query/SKILL.md`)
- **LOW** SECURITY/Mentions use of API keys and environment variables for NVIDIA NIM configuration without an explicit user-facing warning about handling sensitive credentials. (SQP-2): Output Handling: Mentions use of API keys and environment variables for NVIDIA NIM configuration without an explicit user-facing warning about handling sensitive credentials. (`references/stack.md:22`)

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
