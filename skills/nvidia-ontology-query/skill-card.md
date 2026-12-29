## Description: <br>
Query Auto Ontology through authenticated MCP or REST access and validate readiness, semantic intent, generated SQL, returned rows, and answer claims. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to answer business questions through an existing Auto Ontology deployment and check that generated SQL, returned data, and answer prose support the intended claim. It also guides troubleshooting of authentication, readiness, conversations, and empty or unanswered results, while handing mutations and publication to the management skill. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, OAuth Token, Other [browser session cookie]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Grounded query and answer validation](references/query-validation.md) <br>
- [Auto Ontology in a broader stack](references/stack.md) <br>
- [Runtime contract](assets/runtime-contract.yaml) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, API Calls, Query validation guidance] <br>
**Output Format:** [Natural-language answers and validation findings with supporting SQL and returned rows when available; REST chat responses use server-sent events.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [MCP question results are capped at 100 rows and include row-count and truncation indicators. Validate material intent, SQL, rows, truncation, and prose before presenting claim-bearing answers; report unverifiable constraints or incomplete responses instead of stronger claims. Information answers may legitimately contain no SQL or rows.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
15 evaluation tasks (15 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the user's task and expected workflow. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and skill routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison definitions

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; it does not override the dimension gate.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- N/A sources are omitted from Efficiency, remaining weights are renormalized, and the dimension is marked partial. A negative case without a routing target is N/A.
- Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores, expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.
- Token Usage reports actual Tier 3 tokens for every observed agent/case pair and both conditions. Total tokens are prompt plus completion; prompt includes cached reads, which are not added twice. Efficiency instead uses uncached prompt plus completion. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values indicate fewer tokens. Coverage records observed attempts and is never estimated.

Tier 1 static analysis also records five SkillSpector analyzers using `openai/openai/gpt-5.2`, revision `2.13.5`: `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Their recorded determinism is nondeterministic / provider_defaults. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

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

## Skill Version(s): <br>
0.2.3 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
