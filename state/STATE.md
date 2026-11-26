---
updated: 2026-11-27T00:15:00+08:00
phase: agent-operations-live
owner: main
gate: G2
gate_status: pass
freeze_status: frozen
next_action: none; the protocol is live and the next workstream starts from a task card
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

## Leases

None held. `state/locks/` is empty apart from its README.

## Recent commits

| Ref | Commit | Summary |
|---|---|---|
| `v5-final` | `9ad14b6` | Report freeze, documentation closure, ledger closure |
| current `main` | `git log -1 --format=%h` at read time | Protocol rollout under `D-0008` and `T-0001`: gates, task cards, process registry, leases, naming registry, fact injection |

## Verification

`gate g0`, `gate g1` and `gate g2` all pass on the current tree. The negative case was
exercised deliberately: a probe file containing a `TBD` cell made G0 fail, and removing
it made G0 pass again, so the gate is not decoration.

## Update rule

Every observable change - a new run, a killed process, a blocked gate, a handed-over
deliverable - rewrites this file in the same action. A stale state file is treated as
a missing one.
