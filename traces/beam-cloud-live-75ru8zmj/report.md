# Beam / Ollama Cloud live validation

Model: `beam:cloud`; reasoning effort: `low`; persistent reasoning enabled.
Both sessions used the existing native Ollama tool runner with protected tests,
claim-before-write and strict edits. Source was copied into an isolated workspace.

| Session | Task | Independent suite | Tool calls | Input tokens | Output tokens | Accepted |
|---|---|---|---|---|---|---|
| 1 | Create percentage discount function | 8 passed | 8 | 23634 | 456 | True |
| 2 | Reject negative percentages | 9 passed | 6 | 17824 | 300 | True |

Session 2 received 2 historical reasoning records from session 1
in its actual request context. Changed code marked 3 linked records
STALE. Test files were unchanged by the agent in both sessions.
Context delivery is recorded; this does not prove the model relied on the history.
Session 2's newly declared pre-edit claim also became STALE after its code edit;
a passing suite did not automatically recertify it.

Artifacts: `session-1.json`, `session-2.json`, `session-1-context.txt`,
`session-2-context.txt`. JSON reports contain actions, reasoning and independent
verification output. These are two sessions within one driver process, with a
new Runtime and reopened SQLite connection for session 2. This live smoke test
is not a baseline/gated benchmark or a separate-process persistence test.

Workspace: `/Users/hrisha/Desktop/github/autose_proj/.work/beam-cloud-live-75ru8zmj/repo`
