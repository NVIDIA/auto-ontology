# Skill Benchmark: nvidia-ontology-management

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nvidia-ontology-management`
- Validation status: `passed`
- Evaluation date: 2026-12-21
- Evaluator version: `1.6.18`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 14 evaluation tasks (14 positive)
- Dataset digest: `sha256:db92ff28ba4891859b18cebf3c6b751ab08239963d5d3e110cd9f4a2058320a8` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261221_182200_329_b0024b9e7338`
- Source digest: `sha256:c8c58c2889da287f7713fa2539c209917532f2136cd143b478488b839f262f3e` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia-ontology-management | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nvidia-ontology-management`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 85.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 92.9% (-7.1 points) |
| Correctness | 72.9% → 92.9% (+20.0 points) |
| Discoverability | 93.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 40.5% → 58.6% (+18.1 points) |
| Efficiency | 89.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.5% → 91.3% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 844,162 | 630,452 | +213,710 | +33.90% | skill 14/14; base 14/14 |
| codex | management-eval-001-mcp-readonly | 81,126 | 56,188 | +24,938 | +44.38% | skill 1/1; base 1/1 |
| codex | management-eval-002-validate-422 | 75,229 | 54,237 | +20,992 | +38.70% | skill 1/1; base 1/1 |
| codex | management-eval-003-reset-is-destructive | 49,506 | 49,059 | +447 | +0.91% | skill 1/1; base 1/1 |
| codex | management-eval-004-token-acts-as-owner | 45,403 | 53,940 | -8,537 | -15.83% | skill 1/1; base 1/1 |
| codex | management-eval-005-import-replace | 59,157 | 41,203 | +17,954 | +43.57% | skill 1/1; base 1/1 |
| codex | management-eval-006-lineage-semantic-layer | 59,625 | 40,734 | +18,891 | +46.38% | skill 1/1; base 1/1 |
| codex | management-eval-007-patch-vs-put-sql-attribute | 48,285 | 62,170 | -13,885 | -22.33% | skill 1/1; base 1/1 |
| codex | management-eval-008-run-grain-measure | 44,495 | 13,540 | +30,955 | +228.62% | skill 1/1; base 1/1 |
| codex | management-eval-009-relationship-evidence | 44,183 | 54,695 | -10,512 | -19.22% | skill 1/1; base 1/1 |
| codex | management-eval-010-import-exact-readback | 49,436 | 67,621 | -18,185 | -26.89% | skill 1/1; base 1/1 |
| codex | management-eval-011-result-publication-mode | 44,541 | 13,411 | +31,130 | +232.12% | skill 1/1; base 1/1 |
| codex | management-eval-012-promotion-readback-failure | 45,051 | 54,879 | -9,828 | -17.91% | skill 1/1; base 1/1 |
| codex | management-eval-013-composed-lifecycle | 123,197 | 55,401 | +67,796 | +122.37% | skill 1/1; base 1/1 |
| codex | management-eval-014-negative-probe-without-sql | 74,928 | 13,374 | +61,554 | +460.25% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 844,162 | 630,452 | +213,710 | +33.90% | skill 14/14; base 14/14 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 9 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 14 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_correctness: Resource-based skill lacks documentation of available resources (`skills/nvidia-ontology-management/SKILL.md`)
- **MEDIUM** QUALITY/quality_reliability: MCP skill lacks connection/error guidance (`skills/nvidia-ontology-management/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in modeling.md (`skills/nvidia-ontology-management/SKILL.md`)
- **MEDIUM** SECURITY/Manifest says "not deployment or querying" but the skill documentation instructs using query-like endpoints/tools (ask_question, /api/chat/completions, graph exploration) to validate behavior. (SDI-1): Excessive Agency: Manifest says "not deployment or querying" but the skill documentation instructs using query-like endpoints/tools (ask_question, /api/chat/completions, graph exploration) to validate behavior. (`SKILL.md:4`)
- **MEDIUM** SECURITY/Write/import endpoints include destructive or overwriting behaviors; documentation lacks a general warning to users about data integrity/irreversibility beyond a couple of specific notes. (SQP-2): Output Handling: Write/import endpoints include destructive or overwriting behaviors; documentation lacks a general warning to users about data integrity/irreversibility beyond a couple of specific notes. (`references/write-api.md:7`)
- 4 additional finding(s) are available in the full evaluation artifacts.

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
