## Description: <br>
Model and publish Auto Ontology semantics. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to inspect and modify Auto Ontology terms, relationships, measures, and semantic models, and to prepare governed publication with persisted-state verification. Deployment and general querying are outside its scope; MCP is read-only, and writes require approved REST or source-writer paths. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Source-grounded ontology modeling](references/modeling.md) <br>
- [Governed publication, readback, and rollback](references/publication.md) <br>
- [Ontology write API (index)](references/write-api.md) <br>
- [Machine-readable runtime contract](assets/runtime-contract.yaml) <br>
- [Skill Benchmark: nvidia-ontology-management](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, API Calls, Files, Configuration instructions] <br>
**Output Format:** [Proposed semantic changes and verification reports, REST requests, and YAML model exports/imports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [State proposed changes before writing and verify persisted changes afterward. Model imports require a scoped backup and exact re-export comparison. When no approved publication writer exists, retain local receipts and explicitly report that nothing was published.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
14 evaluation tasks (14 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the skill avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals present in this run

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and supplies 50% of Efficiency.

### Scoring and comparison rules

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; intermediate values are NEUTRAL.
- The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Positive-case skill routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace the full dimension scores or change the publication verdict.
- Token Usage totals count prompt plus completion tokens, with cached reads already included in prompt tokens. Efficiency instead uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is observed, not estimated.

### Static-analysis provenance

Tier 1 SkillSpector analyzers used `openai/openai/gpt-5.2`, revision `2.13.5`, through the `openai` adapter. The analyzers were `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Provider was not recorded; determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort used provider defaults and were not forwarded; seed was unset and not forwarded. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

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

## Skill Version(s): <br>
0.2.4 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
