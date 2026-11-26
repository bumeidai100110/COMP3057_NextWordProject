---
updated: 2026-11-27T01:05+08:00
phase: agent-operations-live
owner: main
gate: G2
gate_status: pass
freeze_status: frozen
next_action: T-0002 closes with this commit; the next workstream starts from a new card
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
Python processes that touch this repository but were never registered. The sweep
enumerates through PowerShell CIM (`wmic` is gone from Windows 11), names the
backend that answered, refuses to answer at all when it cannot enumerate, and
excludes its own interpreter, which used to count as an orphan.

## Blockers

None.

## Leases

None held. `state/locks/` is empty apart from its README.

## Recent commits

| Ref | Commit | Summary |
|---|---|---|
| `v5-final` | `9ad14b6` | Report freeze, documentation closure, ledger closure |
| protocol rollout | `0c3ecb9` | Protocol rollout under `D-0008` and `T-0001`: gates, task cards, process registry, leases, naming registry, fact injection |
| current `main` | `git log -1 --format=%h` at read time | `T-0002` hardening under `D-0010` and `D-0011`: sweep enumeration backend, minute-precision stamps, G0 timestamp check |

## Verification

`gate g0`, `gate g1` and `gate g2` pass on the current tree. Negative cases were
exercised deliberately rather than assumed, and the transcript is
`runs/tests/logs/TOOL-01.txt`:

- `pid sweep` passed with no Python process alive, failed with the pid of an
  unregistered sentinel named, passed again once that pid was registered, and
  stayed green after `pid kill` removed it.
- The timestamp check rejected the live state while it still carried seconds, and
  rejected `D-0099`, a probe decision written day-only; deleting the probe turned
  G0 green again.

## Update rule

Every observable change - a new run, a killed process, a blocked gate, a handed-over
deliverable - rewrites this file in the same action. A stale state file is treated as
a missing one.
