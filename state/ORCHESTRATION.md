# Orchestration rules

This file is the single authority for who may seat whom, how work is dispatched,
what a handoff carries, how a wrong turn is corrected, and which vetoes apply. It
exists so a new agent can follow the rules from the documents alone, without
session memory. `agent.md` points here; it does not duplicate this prose.

The state-layer write rules live in `state/README.md`; the lease rules live in
`state/locks/README.md`; the action tiers and gates live in `agent.md` sections 5
and 6.

## 1. Layers

The workflow has three separate layers. The requirement layer and the orchestration
layer are not merged into one.

| Layer | Who it is | Speaks to | Seats | Duty |
|---|---|---|---|---|
| Requirement | The user side | Orchestration layer only | Orchestration layer | Adjudicates and approves; never dispatches an executor directly |
| Orchestration | The planning and integration seat | Requirement layer; execution layer | Execution layer only | Decomposes the brief, dispatches, integrates outputs, adjudicates conflicts; the only layer that may seat an execution worker or secretary |
| Execution | Workers and secretaries, as peer roles | Orchestration layer | Nothing | Carries out bounded tasks; a secretary also verifies lower-layer deliverables |

A secretary sits alongside the execution worker as a peer role inside the execution
layer. Both are dispatched by the orchestration layer. A secretary does not report
to a worker, and a worker cannot seat a secretary.

Terminology: the orchestration layer is the seat that decomposes the brief,
dispatches workers and secretaries, integrates outputs and adjudicates conflicts.
The zone documents call this same seat the `orchestrator` - for example, the seat
that performs git write operations, fills the ledger stage table, or seats a worker.
Those existing uses mean this layer; this file does not rewrite that wording.

### How to tell which layer you are

Answer in order; the first matching rule decides.

1. The user addressed you directly with a task and you hold no card: you are the
   requirement layer. You adjudicate and approve; you do not dispatch an executor.
2. Your card `scope` starts with `role: orchestration`: you are the orchestration
   layer. You decompose, dispatch, integrate and adjudicate conflicts.
3. Your card `scope` starts with `role: worker | layer: execution |` or
   `role: secretary | layer: execution-parallel |`: you are the execution layer.
   You carry out the bounded unit; you have zero seating right.
4. Neither a direct user address nor a card applies: you have not been seated. Stop
   and report; do not seat anyone and do not write outside an existing card
   (no card, no spawn).

## 2. Tiers and layers are orthogonal

The tier axis and the layer axis must not be conflated.

- **Tier (L0–L3)** is the blast-radius / consequence axis defined in `agent.md`
  section 5: how wide the action reaches and whether its effect escapes the
  repository or cannot be undone.
- **Layer** is who acts: requirement, orchestration or execution.

A task's tier does not decide its layer, and a layer does not decide its tier. L3
approval (training, push/publish/release, irreversible action) still belongs to the
requirement layer, recorded through the orchestration layer, before the action runs.

## 3. Seating rules

### Who may seat a lower layer

- The orchestration layer seats the execution layer (workers and secretaries).
- The requirement layer seats the orchestration layer.
- The execution layer has zero seating right: neither a worker nor a secretary may
  dispatch another agent.

### Maximum depth

Maximum depth is three layers, with two seating edges: requirement → orchestration →
execution. No fourth layer may be created.

### Pre-seat conditions

Before seating any execution unit, the orchestration layer holds both:

1. The lease for the write zone (`lock claim`, see `state/locks/README.md`), and
2. A task card for the dispatched unit (`state/tasks/T-####.md`).

Without either, the unit is not seated. "No card, no spawn" applies here too.

### Resume versus new card

Prefer resuming an existing unit by appending a message to it. Resume applies when
all three hold: the write zone is the same, the prior context is still valid, and
the prior agent has not been terminated.

Open a new card only when at least one holds: the write zone changes, the prior
agent was terminated, or the prior context was overturned by a later decision. The
card or the dispatch note must state which condition applies and why.

Scope of this resume rule: it governs agent instances only. Experiment run
directories are evidence: under `D-0022`, a killed or finished run directory stays
read-only and a fresh attempt takes a new run id. Resuming an agent must never
overwrite an on-disk run directory; evidence is appended only.

## 4. L0 whitelist: kept local, never dispatched

L0 work stays in the orchestration / main seat. It is not handed to a worker or a
secretary. The existing L0 definition in `agent.md` section 5 covers one small local
edit with no training and no external effect; the whitelist below splits that into
an editable class and a read-only class.

**Editable L0 - change one parameter.** A single value in one location, with no
downstream effect and no derived artifact to update. It stays without a card; if it
is committed, it passes G0 like any other change.

**Read-only L0 - no write at all.** No card, no commit, therefore no gate run, and
no dispatch. The read-only whitelist has exactly three items:

| Read-only L0 item | Boundary |
|---|---|
| Read one file | A pure read; no write, no conclusion that changes an output |
| Check one status or metric snapshot | One observed state or one existing metric reading; no new run |
| Compute one number | A single checkable derivation from a named JSON path and key; no multi-step model change |

Anything outside these four - two files, a derived artifact, a decision change, an
external effect - moves to L1 or above, gets a card, and follows the gates.

## 5. Secretaries

### Registration

Each execution unit gets its own task card. Worker and secretary share the execution
layer, queue for the same lease, and both have zero seating right. The card `scope`
begins with one of the prefixes:

```text
  - scope: role: worker | layer: execution | <bounded unit>
  - scope: role: secretary | layer: execution-parallel | <one bounded verification or small task>
```

The generated roster `state/agents.md` keeps its existing columns. Role semantics are
carried by this rule text together with the card scope; the roster does not need a
role column.

### Why the roster has no role column

`state/agents.md` is generated from the nine standard card fields by
`code/tools/agentops.py state-index` and must never be hand-edited. Adding a role
column means changing the shared generator. That tool is outside this round's
boundary, sits in a neighbouring active card's territory, and carries concurrency
risk. A schema column buys no mutual-exclusion benefit: exclusion is enforced by
leases and cards, not by the roster display.

### Queueing and duties

- A secretary queues normally for the lease, like any other worker. Writes are serial;
  a secretary does not grab a write zone in parallel with another holder.
- A secretary takes small bounded tasks and verifies lower-layer deliverables against
  the card's acceptance conditions.
- A secretary never certifies its own output. The orchestration layer accepts or
  rejects the deliverable after checking it.

## 6. Dispatch defaults and exceptions

### Default: parallel dispatch

Dispatch in parallel when the work fits any of: mutually independent sources,
homogeneous batches, heterogeneous modules, or a long-running background task.

Scope of this default: parallel dispatch applies to the dispatch layer only. The
training-serial hardware discipline (`D-0017`, `agent.md` section 7, `T-0010`) is
not lifted by this default; two training runs never run in parallel, whatever the
dispatch shape.

### Exception: single writer

A high-cohesion state stream that one writer must hold serially goes to a single
executor; do not split that state across parallel units.

### Dispatch brief

Every dispatch brief is self-contained: repository paths, task and decision ids,
boundaries (owned and forbidden zones), acceptance command, and prohibitions. Vague
wording from an earlier chat is not passed through; the brief stands on its own.

## 7. Handoff package

A handoff carries seven fields. The first five pre-existed; task id and base_commit
were added by `D-0027`.

| # | Field | Content |
|---|---|---|
| 1 | Environment facts | Machine, interpreter path, repository path, git executable, remote |
| 2 | Settled decisions | Active decision ids and what each one bounds |
| 3 | Existing numbers | Every figure with its JSON file path and key; no figure from chat or second-hand markdown |
| 4 | Acceptance commands | Copy-pasteable commands with the absolute interpreter path and every argument |
| 5 | Prohibitions | Forbidden globs, frozen documents, held-out data, off-limits tools |
| 6 | Task id | The `T-####` card the receiving unit works under |
| 7 | base_commit | The commit the card was opened from, for the ownership audit |

## 8. Correction protocol

1. **Append first, redispatch second.** When a worker goes off track, append a
   correcting message to the existing worker before opening a new dispatch.
2. **Resume over new card.** Follow section 3: resume if the zone, context and agent
   state still qualify; otherwise open a new card with the reason recorded.
3. **After a stop, check the machine.** After cancelling or stopping a unit: run
   `pid sweep` to find orphan processes touching this repository, confirm the GPU
   clock was unlocked (`nvidia-smi -rgc` has run; an idle clock near 210 MHz after
   release is normal), record `CANCELLED`, and update `STATE.md`.

## 9. Three vetoes

1. **Number without evidence path.** A number with no JSON path and key is not
   evidence.
2. **Conclusion ahead of evidence.** A conclusion recorded before its supporting
   evidence is void and must be withdrawn.
3. **No beautified negative result.** FAIL rows stay in the ledger. A negative
   outcome is reported as such; it is not removed, relabelled, or rounded away.

## 10. Where each rule lives

Pointer table only; the prose lives in the named file.

| Rule | File |
|---|---|
| Action tiers L0–L3, task cards, gate definitions | `agent.md` section 5, section 6 |
| Thermal and clock discipline | `agent.md` section 7 |
| State-layer write rules and workflow | `state/README.md` |
| Zone leases and mutexes | `state/locks/README.md` |
| Layers, seating, secretaries, dispatch, handoff, correction, vetoes | this file |

## 11. Cold-start check

Recorded under `D-0027`. A fresh agent reads `agent.md` section 1 in order, reaches
this file, and answers four questions from the entry documents alone.

- **Which layer am I?** Apply the four rules in section 1, "How to tell which layer
  you are": direct user address with no card is requirement;
  `role: orchestration` scope is orchestration; worker or secretary scope prefix is
  execution; neither means unseated - stop and report. An execution unit has no
  seating right.
- **Which files may I change?** The active card's `owned` globs, inside the zone
  lease held for that write zone; `forbidden` globs and frozen documents are out of
  bounds. No lease or card means no write.
- **Do I seat anyone?** Only the orchestration layer seats execution units, after
  holding the lease and the card. Depth stops at three layers, two seating edges.
  Otherwise the unit does not seat anyone.
- **What does the handoff carry?** The seven fields in section 7: environment facts,
  settled decisions, numbers with JSON path and key, acceptance commands,
  prohibitions, task id, base_commit.

Files actually opened for this check: `agent.md` (section 1 read order, section 5
tier/layer note, section 9 handoff pointer), then this file (sections 1, 3, 5, 7 and
this section). No chat history, no later decision file outside the read order, and no
experiment result JSON was needed to answer the four questions.
