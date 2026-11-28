# agent.md — Repository control map

**Project:** COMP3057 Topic 6, word-level next-word prediction

**Student:** Wang Feiran (24262366), HKBU

**Repository:** `D:\Desktop\作业\COMP3057\3057Project`

**Last updated:** 2026-11-28T13:27+08:00

**freeze_status:** `frozen` | **owner:** main | **edit window:** `D-0027` only

This file states the rules shared by every zone. It deliberately does not repeat
zone inventories, old stage plans or historical changelogs.

## 1. Read order

1. `state/STATE.md`: live state, active processes, approvals and next action.
2. `state/ORCHESTRATION.md`: dispatch, seating, secretary, handoff-package,
   correction and veto rules.
3. `report/NEXT_AGENT_HANDOFF.md`: standalone handoff for a new context.
4. The target zone's `agent.md`, then the exact source or metrics JSON needed.
5. `report/PROJECT_RECOMMENDATIONS.md`: evidence review and priorities.

Do not read every document by default. `state/DECISIONS.md` and `state/agents.md`
are generated indexes; do not hand-edit them.

## 2. Zones and ownership

| Zone | Responsibility | Detail |
|---|---|---|
| `code/` | Package, CLIs, tests and audit tools | `code/agent.md` |
| `data/` | Primary corpus, candidates and provenance | `data/agent.md` |
| `runs/` | Append-only experiments and test ledger | `runs/agent.md` |
| `report/` | Reports, course documents and recommendations | `report/agent.md` |
| `state/` | Decisions, tasks, live state and registries | `state/README.md` |
| `archive/` | Superseded prototype; read-only | `archive/agent.md` |

Flow is `data -> code -> runs -> report`. Corpus membership changes need a data
decision. A new configuration, seed or corpus gets a new run directory. Never
edit a populated run or import from `archive/`.

## 3. Naming discipline

Three M1/M2 label sets exist. Formal result tables use only these neutral names:

| Name | Meaning |
|---|---|
| `basic` | LSTM without attention or copy |
| `attn` | Basic plus dual-view attention readout |
| `copy` | Basic plus pointer-copy head |
| `both` | Attention plus copy; never attention plus morphology |
| `m1` | Morphology word-family control |
| `m2` | Dual-head lemma/form model |
| `attn+morph` | Attention readout on the dual-head model |

The frozen proposal, v0 code and morphology round use different M1/M2 meanings.
Resolve aliases through `state/naming.yaml`; do not invent another variant name.

## 4. Measurement invariants

1. Persuasion (`pg105`) and Great Expectations (`pg1400`) never enter training,
   vocabulary construction or hyper-parameter selection.
2. The canonical vocabulary uses only the first 80% of the eight training books,
   `min_freq=3`, `<pad>=0`, `<unk>=1`; canonical context is 32 tokens.
3. Windows never cross book or split boundaries.
4. Canonical v0 results live in `runs/2026-11-24-four-variant/`; morphology
   results live in `runs/2026-11-26-morph/` and `runs/2026-11-26-attn-morph/`.
5. Report ALL and WORD metrics; non-punctuation `word_target` is the headline.
6. A document figure must name its source JSON and key. Never copy from chat.
7. One seed does not establish a robust improvement. Bootstrap over windows does
   not measure seed variance. Report unresolved differences honestly.
8. New defaults must not break canonical checkpoint reproduction.
9. Code, comments, identifiers and log strings are English.
10. `report/PROJECT_OVERVIEW.md` is historical planning material (`D-0009`), not
    current evidence. Submitted proposals and `M2_IMPLEMENTATION_REPORT.md` are
    not editable without an explicit document decision.

## 5. Action tiers and task cards

| Tier | Typical trigger | Requirement |
|---|---|---|
| L0 | One small local edit, no training or external effect | Main agent; G0 if committed |
| L1 | Two to four files or one bounded unit | Task card; G0 |
| L2 | Cross-zone work, deletion or parallel lines | Task card; G0/G1/G2 |
| L3 | Training, push/publish/release, irreversible action | Task card, all gates, explicit prior approval |

The stricter tier wins. A card in `state/tasks/T-####.md` declares `scope`,
`owned`, `forbidden`, `acceptance`, `outputs`, `budget`, `expiry`, `status` and
`base_commit`. Work only inside `owned`; run acceptance before claiming done.
Close by updating the ledger and `STATE.md`, then cite the decision in the commit.

Tier (L0–L3, by blast radius) and layer (who acts: requirement, orchestration,
execution) are orthogonal axes. The L0 whitelist and the seating rules are in
`state/ORCHESTRATION.md`.

## 6. Gates and generated facts

| Gate | Purpose |
|---|---|
| G0 | Pre-commit and CI: syntax, placeholders, binaries, ledger width, timestamps, freeze window, task bases, generated facts |
| G1 | G0 plus report-number and document-consistency checks |
| G2 | G1 plus clean tree and reachable remote; required before push |

Run with the project interpreter:

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"
& $py code\tools\agentops.py state-index
& $py code\tools\agentops.py sync-facts --check
& $py code\tools\agentops.py gate g0
& $py code\tools\agentops.py gate g1
& $py code\tools\agentops.py gate g2
```

Gates fail closed. `--no-verify` requires a decision. Document numbers in
GENERATED blocks come from `state/facts.yaml` and metrics JSON via `sync-facts`.
Recorded moments use `YYYY-MM-DDTHH:MM+08:00`; durations keep seconds.

## 7. Process and hardware discipline

Register training processes with `agentops.py pid register`; use `pid list` and
`pid sweep` after interruption. Cancellation means stopping the registered tree,
confirming GPU idleness, recording `CANCELLED`, and updating `STATE.md`.

Training is serial. The standing sequence (`D-0017`, `D-0018`) is:

1. The wrapper checks temperature immediately. The launch threshold follows the
   most recent active decision; currently it is strictly below 70 C (`D-0025`,
   superseding `D-0023`). A reading equal to the threshold does not pass. The
   threshold must not be frozen to one number in document prose: if it moves again,
   the active decision chain governs. Failed checks repeat every 60 seconds for at
   most 60 minutes.
2. The wrapper locks `nvidia-smi -lgc 1950,1950` only after cooldown passes.
3. It samples in-run temperatures every 10 seconds. Stop on 85 C sustained for ten
   minutes and record a thermal event.
4. The wrapper releases immediately with `nvidia-smi -rgc` in `finally`, including
   failures. An idle clock near 210 MHz after release is normal. `nvidia-smi -pl`
   is BIOS-unsupported.

The exact command template is in `report/NEXT_AGENT_HANDOFF.md`.

## 8. Git and remote

- Git: `D:\Desktop\作业\Git\cmd\git.exe` (not on PATH).
- Python: `D:\Anything\python\python.exe`; bare `python` lacks torch.
- Origin: `https://github.com/bumeidai100110/COMP3057_NextWordProject.git` (private).
- HTTPS uses `D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe`.
- `gh` is `C:\Program Files\GitHub CLI\gh.exe`; clear the ambient `GITHUB_TOKEN`
  before using it with this repository.
- Existing tags: `v0-baseline`, `v1-diagnostics`, `v2-morph-data`, `v3-model`,
  `v4-eval`, `v5-final`.
- Keep linear `main` history and English commit subjects. Never use destructive
  reset/clean. Push only with recorded L3 approval and a passing G2.

## 9. Verification and handoff

Zone-specific tests and CLI catalogs remain in the zone documents. For a new
agent, do not replay completed experiments: inspect `STATE.md`, the handoff, the
relevant decision and the source JSON first. Every edit updates the owning zone's
changelog only when that zone still maintains one; live status belongs in
`STATE.md`, not in a growing root history.

A handoff package carries seven fields: environment facts, settled decisions,
existing numbers (JSON path and key), acceptance commands, prohibitions, task id
and base_commit; the full list and definitions are in `state/ORCHESTRATION.md`.
