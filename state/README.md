# State layer

The state layer answers four questions without replaying chat history.

| Path | Question | Write rule |
|---|---|---|
| `STATE.md` | What is running and what comes next? | Main agent updates on every observable change |
| `decisions/D-####.md` | What was decided, by whom and with what boundary? | One decision per file; new course changes use a new id |
| `tasks/T-####.md` | What may this unit touch and how is it accepted? | Created before non-trivial work |
| `DECISIONS.md`, `agents.md` | What are the current indexes? | Generated only; never hand-edit |
| `naming.yaml` | Which variant label is canonical? | Change with a naming decision |
| `facts.yaml` | Which metrics feed GENERATED document blocks? | Change with the relevant evidence |
| `gate_config.json` | Which narrow gate exemptions exist? | Every exemption cites a decision |
| `ORCHESTRATION.md` | Who may seat, how dispatch and handoff work, the correction protocol and the three vetoes? | Rule text; a change needs a decision and the matching pointer in `agent.md` |

## Minimal workflow

1. Read `STATE.md` and the relevant decision/task card.
2. Stay inside the card's `owned` globs and honour `forbidden`.
3. Register training processes and write each run to the ledger.
4. Regenerate indexes and run the required gates.
5. Update `STATE.md`, close the task, commit with the decision id.

```powershell
& "D:\Anything\python\python.exe" code\tools\agentops.py state-index
& "D:\Anything\python\python.exe" code\tools\agentops.py sync-facts --check
& "D:\Anything\python\python.exe" code\tools\agentops.py task-audit T-0008
& "D:\Anything\python\python.exe" code\tools\agentops.py gate g0
```

## Decisions and approvals

Decision metadata includes `date`, `by`, `status`, `scope`, `supersedes` and
`superseded_by`. Use `state-index` after adding or changing decision metadata.
The protocol base is `D-0008` (gates, cards, live state, process and naming
registry); L3 retiering is `D-0012`. The layer model, seating rules, dispatch
defaults, handoff package, correction protocol and vetoes are recorded by
`D-0027` and `D-0029` in `state/ORCHESTRATION.md`. `D-0008` remains the protocol
base; it is not obsolete.

Training, push/publish/release and irreversible actions are L3: absence of an
explicit prior approval is denial. Cross-zone L2 work needs a card and gates but
not a separate user approval. A push approval covers only the commits and action
named in its record.

## Gates

- G0: pre-commit and CI structural checks.
- G1: G0 plus report-number and document-consistency checks.
- G2: G1 plus clean tree and reachable remote; required before push.

All gates fail closed. Skipping the pre-commit hook needs a decision. The shared
rules are in `agent.md`; this file does not duplicate their full rationale.

## Time and numbers

Recorded moments use minute precision with local offset:
`YYYY-MM-DDTHH:MM+08:00`. Durations and sample offsets keep seconds. Historical
coarse dates remain unchanged when their exact minute was never captured.

Figures in GENERATED blocks come from metrics JSON through `sync-facts`; live
status belongs in `STATE.md`, while experimental evidence belongs in `runs/`.
Do not turn this layer into a second experiment report.
