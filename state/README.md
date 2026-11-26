# State layer

Two files answer two different questions. Keep them apart.

| File | Question | Write mode |
|---|---|---|
| `state/DECISIONS.md` | What has been decided, and what supersedes what | generated from `decisions/*.md` by `gen_decision_index.py`; never edited by hand |
| `state/STATE.md` | What is running right now, and what comes next | rewritten in place by the orchestrator |
| `state/agents.md` | Which task cards exist, with which globs and budgets | generated from `tasks/*.md` by `agentops.py state-index` |
| `state/naming.yaml` | Which label is canonical for a variant | edited only together with a decision |
| `state/facts.yaml` | Which document blocks are rendered from metrics JSON | edited only together with a decision |
| `state/gate_config.json` | Which exemptions the gates honour, and why | one entry, one decision reference |

One entry point runs everything: `python code/tools/agentops.py`
(`state-index`, `sync-facts`, `gate g0|g1|g2`, `task-audit T-00xx`, `pid ...`).
The protocol itself is `D-0008` and `agent.md` §0.5.

## Decision records

One decision per file: `state/decisions/D-0001.md`. Append-only. A decision is
never edited after it is written; to change course, write a new decision and set
`supersedes: D-000x` on the new one and `superseded_by: D-000y` on the old one.

Required fields:

| Field | Meaning |
|---|---|
| `date` | ISO timestamp the decision was taken, minute precision with a local offset (`2026-11-27T00:56+08:00`) |
| `by` | `main`, `organizer` or a worker id |
| `status` | `active` or `superseded` |
| `scope` | comma-separated zones the decision binds (`code`, `data`, `runs`, `report`, `docs`, `git`, `hardware`) |
| `supersedes` | decision ids this entry replaces, or `none` |
| `superseded_by` | decision ids that replace this entry, or `none` |

## Timestamps

A recorded moment is a stamp, not a measurement, so it carries no seconds:
`YYYY-MM-DDTHH:MM+08:00`, local offset, minute precision. One rule for the
`updated` field of `STATE.md`, the `date` of a decision, `Last updated` and
`last_gate` in a zone header, a lease `expires`, and the process registry
`registered`. See `D-0011`.

Durations (`t_s`, `duration_s`) and due dates (`expiry`, a ledger `Date` cell)
keep their own units: one is a measurement, the other names a day. `D-0001` to
`D-0009` keep `date: YYYY-MM-DD` — the minute was never recorded and a derived
value would be invention. `state/gate_config.json` names the first decision that
must be minute-precise, so the exemption is visible rather than implied.

G0 refuses a `HH:MM:SS` anywhere under `state/`, a `STATE.md` whose `updated`
does not parse as a minute stamp, and a decision above the floor that carries a
bare date.

## Rules

1. Only the main agent and the orchestrator may write decision files. Workers read.
2. Every commit message and every ledger row cites the decision id it executes.
3. An agent that cannot find a decision covering its action must stop and ask.
4. The index is generated: run `code/tools/gen_decision_index.py`. It fails on
   duplicate ids, missing fields, or a dangling `supersedes` reference.
5. Absence of a decision is denial for L3 actions: starting a training run, anything
   that takes effect outside this repository (push, publish, release), and anything
   irreversible beyond a plain deletion (history rewrite, force push, data purge).
   L2 actions - cross-zone work, deletion, three or more parallel lines - need a
   card and the gates, not an approval. `D-0012`.

## Adding one

```text
state/decisions/D-0008.md   # new file, next free number
python code/tools/gen_decision_index.py
```
