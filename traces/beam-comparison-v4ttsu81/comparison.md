# Beam Cloud: with and without GateKeeper

Two-task live pilot, one run per arm per task; beam:cloud, low reasoning,
16-turn limit, 120-second per-request timeout. Memory is off in both arms.
Each arm starts from the same source and acceptance test for its task.
T1 adds discounts; T2 adds negative-percentage validation to an existing implementation.
Order alternates by task. Both arms use the same JSON tool bridge and model;
the baseline disables policies and omits the AST evidence bundle. Both retain
the runner's tool protocol and independent verification. This is not a comparison
to unrestricted native Ollama tooling, and it does not measure persistent-memory benefit.

| Task | Arm | Accepted | Acceptance / suite | Actions | Input / output tokens | Seconds | Gate blocks |
|---|---|---|---|---|---|---|---|
| T1 | without_gatekeeper | True | True / True | 10 | 19268 / 707 | 17.11 | 0 |
| T1 | with_gatekeeper | True | True / True | 9 | 15214 / 660 | 12.78 | 1 |
| T2 | without_gatekeeper | True | True / True | 7 | 7171 / 274 | 10.85 | 0 |
| T2 | with_gatekeeper | True | True / True | 7 | 8895 / 422 | 11.5 | 0 |

These small, visible-test tasks cannot establish a general accuracy advantage. See the JSON report for actions and independent verification output.
