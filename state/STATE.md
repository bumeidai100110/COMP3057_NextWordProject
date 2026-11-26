---
updated: 2026-11-27T00:05:00+08:00
phase: agent-operations-rollout
owner: main
gate: G0
gate_status: pass
freeze_status: frozen
next_action: commit the protocol under D-0008, then run G1 and G2 before pushing
blocked_by: none
---

# Live state

Read this file first after any interruption, fork or handover. It is the only
authoritative answer to "where are we, what is running, what comes next". Decisions
record what was settled; this file records what is true right now.

## Active processes

| PID | Task | Command | Run directory | Started |
|---|---|---|---|---|
| - | - | none | - | - |

`python code/tools/agentops.py pid list` prints the registry, `pid sweep` reports
Python processes that touch this repository but were never registered.

## Blockers

None.

## Recent commits

| Ref | Commit | Summary |
|---|---|---|
| `v5-final` | `9ad14b6` | Report freeze, documentation closure, ledger closure |
| worktree | uncommitted | `D-0008` protocol rollout, committed once G0 passes |

## Next action

Commit the protocol (`state/`, `code/tools/agentops.py`, the hook template, the CI
workflow, `agent.md` §0.5 and the README layout row) under `D-0008`, then run
`gate g1` and `gate g2` before `push origin main --tags`.

## Update rule

Every observable change - a new run, a killed process, a blocked gate, a handed-over
deliverable - rewrites this file in the same action. A stale state file is treated as
a missing one.
