---
updated: 2026-11-28T13:27+08:00
phase: b3-data-arms-stopped
owner: main
gate: G2
gate_status: pass
freeze_status: frozen
next_action: the 20-book arm has no result (D-0024); the current launch gate is strictly below 70 C (D-0025), and the 85 C sustained ten-minute stop still applies. The diagnosis of the killed training processes and four ranked survival routes are recorded in D-0026: no training is approved this round, and the user must decide which route to adopt before any rerun.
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

## Pending approvals

| Action | Tier | State |
|---|---|---|
| `git push origin main`, local commits | L3, effect outside the repository | approved by the user at 2026-11-27T21:19+08:00; B0 and B1 go up in this push |
| training runs for batches B0-B4 of the model-improvement plan | L3, starts a training run | granted by the user at 2026-11-27T18:53+08:00; each batch still records its own run in the ledger |
| `git push origin main` for the B4, B3, governance, operations and handoff commits | L3, effect outside the repository | granted by the user's "完成后push" and recorded in `D-0018`; one normal push after commit and G2, with no force push or history rewrite; no standing approval for later commits |
| `git push origin main` for this round's governance and interruption-evidence commit | L3, effect outside the repository | approved by the user for the 2026-11-28 round; the push carries governance records and killed-run evidence only — the 20-book arm produced no result, so no experiment metrics, dump, bootstrap or gate output is included; no standing approval for later commits |

## Blockers

None.

## Open governance

`T-0001` was closed under `D-0027` / `T-0011`: its `D-0008` rollout was completed
long ago, its `2026-11-27` expiry lapsed without renewal, and the governance paths
transfer to `T-0011`. No open governance item remains from that card.

Open defect card: `T-0014` tracks the freeze-guard window detection defect - a
closure decision is counted as opening a window, so the guard never blocks a
frozen-document edit. It stays open until the shared gate tool is fixed under
separate approval; see `D-0030`. The remaining uncommitted work after this round is
the deferred push and `T-0014`.

## Leases

The `state` zone was leased to `orch-rules` under `T-0011` from
2026-11-28T13:27+08:00 until 2026-11-28T21:29+08:00, leased again under
`T-0012` from 2026-11-28T13:57+08:00 until 2026-11-28T17:57+08:00, and leased
again under `T-0013` from 2026-11-28T14:14+08:00 until 2026-11-28T18:14+08:00;
all three leases have been released. No lease is held.

## Recent commits

| Ref | Commit | Summary |
|---|---|---|
| `v5-final` | `9ad14b6` | Report freeze, documentation closure, ledger closure |
| protocol rollout | `0c3ecb9` | Protocol rollout under `D-0008` and `T-0001`: gates, task cards, process registry, leases, naming registry, fact injection |
| hardening | `34a9637` | `T-0002` under `D-0010` and `D-0011`: sweep enumeration backend, minute-precision stamps, G0 timestamp check |
| retier | `c6a3115` | `T-0003` under `D-0012`: L3 for a training start, an external effect or an irreversible action; L2 keeps its triggers and loses its approval |
| approval and push | `5ea53c1` | The L3 approval recorded, then pushed; remote `main` matched local and the CI run went green |
| local, unpushed | this commit | `actions/checkout` and `actions/setup-python` moved to their Node 24 majors, and this state file brought back in step |
| B0 | local, unpushed | `D-0014` and `T-0004`: per-target loss dumps, a paired bootstrap tool, and the interval now quoted next to the attention delta |
| B1 | local, unpushed | `D-0015` and `T-0005`: three attention repairs behind switches, three runs, three intervals; none ships and B2 stays closed |
| B3 phase 1 | `f8848d5` | `T-0007`: 57 titles resolved from the index, 56 verified, 40 selected; provenance restored after a regeneration overwrote it |
| B4 | `9feaa2f` | `D-0016` and `T-0006`: two piece-level inventories, both lose; 16k +45.6626%, 3k +35.1385% on Test-ID |
| analysis | `57c08d4`, `55f0cf9` | Loss by training frequency, vocabulary coverage and tokeniser behaviour; both feed the next experiment rather than a model change |
| governance | this commit | `D-0016`, `D-0017`, `T-0006`, `T-0007` and ledger `TRAIN-12`, `TRAIN-13`, `EVAL-19`, `DATA-07`: the B3 and B4 results enter the tables they belong in |
| operations and handoff | `df71330` | `D-0018` and `T-0008`: strict 55 C cooldown with automatic clock cleanup, six unit tests, 68.6244% control-document byte reduction, the project recommendations and the standalone handoff |
| governance closure | `ce0df06` | `D-0019` supersedes `D-0018` only to close its edit window, marks `T-0008` closed and records the implementation commit; no model or data change |
| delivered evidence | `ab15b90` | `D-0020` and `T-0009`: six paired bootstraps for `both`, a per-book Test-OOD split, `code/tools/loss_by_book.py` and ledger `EVAL-23` to `EVAL-25`; no training and no push |
| seed replication | this commit | `D-0022` and `T-0010` stages 1-2: `both` seeds 43 and 44 completed under the 1950 MHz lock, ledger `TRAIN-14` and `TRAIN-15`; the 20-book arm was killed at 04:21:46 and records an interruption, not a result |
| interruption record | this commit | `D-0023` and `D-0024`, `b3_resume.ps1`, ledger `TRAIN-16`, `TRAIN-18`, `TRAIN-20`, `TRAIN-21`, `TRAIN-23`, `TRAIN-24`: six externally killed 20-book attempts (0xC000013A); no 20-book result, 40-book arm never started; governance and evidence only, no experiment data |
| forensics record | local, unpushed | `D-0026` and ledger `DIAG-10` to `DIAG-12`: read-only diagnosis of the six external kills, excluded causes, evidence gaps, timeline alignment and four ranked survival routes; no training started. This round's changes are not committed; a push remains an unapproved L3 action |
| governance rules | this commit | `D-0027` and `T-0011`: the three-layer model, secretary role, seating and depth limits, L0 whitelist, seven-field handoff package, correction protocol and vetoes are written into `state/ORCHESTRATION.md` with thin `agent.md` pointers; `T-0001` closed. No training, no push |
| governance follow-up | this commit | `D-0030` and `T-0013`: missing G1 log citation, reconciled state snapshot and regenerated decision index enter the commit; protocol note refreshed; `T-0014` registered for the freeze-guard defect. No training, no push |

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

Remote CI on `5ea53c1` (`verify` run #3): Success, 12s total, job `gate-g0` 8s. It
carried one annotation - Node 20 is deprecated, `actions/checkout@v4` and
`actions/setup-python@v5` were forced onto Node 24 - which is why the local commit
above exists. Until it is pushed, the remote still runs the old pins and that
annotation stands.

B0 (`runs/2026-11-27-b0/`, ledger `EVAL-01`): both canonical checkpoints were
replayed on Test-ID without retraining and reproduce their recorded word-target
ppl to four decimals, 130.2244 and 125.0361. The paired bootstrap puts the
attention delta at -3.9841% with a 95% interval of [-4.6003, -3.3730], replicate
sd 0.3152, so the delta resolves above zero on this split. The interval is over
test windows, not seeds: attention is still n = 1 seed.

B1 (`runs/2026-11-27-b1/`, ledger `TRAIN-05` to `TRAIN-07` and `EVAL-02`): three
runs of seed 42, each repair behind its own switch, all wrapped in the thermal
logger with clocks locked at 1600-1800 MHz and released afterwards. Measured
against canonical `attn` on Test-ID word targets: temperature only -0.0127%
[-0.1161, +0.0875] unresolved; positional only +0.4093% [+0.0774, +0.7264]
resolved worse; both together +0.4968% [+0.1526, +0.8348] resolved worse. Peak
temperature 80.00 C, below the 85 C stop rule. Nothing ships, and B2 stays closed
(`D-0015`).

B4 (`runs/2026-11-27-b4-bpe/`, `runs/2026-11-27-b4-bpe3k/`, ledger `TRAIN-12`,
`TRAIN-13`, `EVAL-19`): two piece-level inventories on seed 42, sequential, clocks
locked at 1950 MHz and released after the second run. Against canonical `attn`
on the same Test-ID word targets: 16k arm 182.1309 (+45.6626% Test-ID,
+223.7263% Test-OOD, parameters 7,674,368, train expansion 1.0176); 3k arm
168.9719 (+35.1385%, +160.9696%, parameters 2,669,368, expansion 1.2040). Both
arms take unknown pieces to 0.0001 and coverage to 1.0000, and both lose. In-run
peaks 79.00 C and 78.00 C. Nothing ships (`D-0016`).

B3 phase 1 (`data/candidates/`, ledger `DATA-07`): 57 canonical titles resolved
from `GUTINDEX.ALL`, 56 verified against their own headers, 1 unavailable at
source, 12,251,329 tokens; 40 books from 19 authors selected at 8,891,179 tokens.
Format matches the corpus: no BOM, CRLF throughout, punctuation 0.1689 against
0.1637, non-ASCII 0.0002 maximum in both sets, no duplicate fingerprints. Phase 2
is not started: nothing is wired into `data/books`, the vocabulary is not frozen
at the new size and the leave-one-book-out evaluation does not exist (`T-0007`).

T-0008 (`D-0018`, ledger `THERMAL-02`): the thermal wrapper now fails closed unless
the GPU is strictly below 70 C (D-0025), polling at 0 and 60-second intervals with a
60-minute timeout. After a pass it locks 1950 MHz and releases in `finally`,
including a non-zero child exit. Six mocked unit tests pass without training or
real clock mutation. `agent.md`, `README.md` and `state/README.md` fall from
49,548 to 15,546 bytes (68.6244% reduction) while retaining the control protocol.
`report/PROJECT_RECOMMENDATIONS.md` corrects the delivered-variant reading to
`both` (122.8137 / 132.1327), separates measured facts from interpretation, and
`report/NEXT_AGENT_HANDOFF.md` is the standalone entry for the next context. No
model training was run by this task.

T-0009 (`D-0020`, ledger `EVAL-23` to `EVAL-25`, run
`runs/2026-11-28-both-intervals/`): `both` now carries a paired window interval
against every control. Test-ID `both` 122.8137 is −5.6907% against `basic`
[−6.3266, −5.0760], −1.7775% against `attn` [−2.3068, −1.1934] and −3.8010% against
`copy` [−4.3413, −3.2314]; Test-OOD `both` 132.1327 is −10.1824% / −4.7091% /
−2.9697% with intervals [−10.7547, −9.5848], [−5.0803, −4.3401] and
[−3.3239, −2.6255]. All six exclude zero, and all six are n = 1 training seed, so
they bound window resampling only. Per book on Test-OOD: Persuasion 83,690 words
`both` 125.5159 against `attn` 128.1192 and `copy` 132.1398; Great Expectations
186,695 words `both` 135.2110 against `attn` 143.6662 and `copy` 138.0262; the merged
−4.7091% against `attn` is a blend of −2.0319% and −5.8853%. No training, no clock
lock, no checkpoint change, no push.

B3 data arm (`runs/2026-11-28-b3-20books*`, ledger `TRAIN-16`, `TRAIN-18`,
`TRAIN-20`, `TRAIN-21`, `TRAIN-23`, `TRAIN-24`): the 20-book arm was killed
externally six times, each scheduled task ending with Last Result -1073741510
(0xC000013A, console closed). The three afternoon attempts under the `D-0023`
65 C gate: `TRAIN-21` started 11:58:49, completed epoch 01 (train 4.7028 /
val 4.4851 / val ppl 88.68 / word ppl 142.78 / 11m 0s), epoch 02 truncated at
batch 33,200/35,244 loss 4.5911, and the process was gone at 12:30; `TRAIN-23`
started 12:32:56 and died around 12:35, the log stopping at `[Thermal]
sampling started` (idle 56.0 C); `TRAIN-24` started 12:38:20 and died around
12:38, the log stopping at `[Thermal] sampling started` (idle 54.0 C). No
traceback, no `[exit] 0`, no thermal end record, no checkpoint, metrics, dump,
bootstrap or gate file was written; the B3 gate never ran and the 40-book arm
never started (`runs/2026-11-28-b3-40books` absent). Because the kills skipped
`finally`, the 1950 MHz lock was released manually with `nvidia-smi -rgc` after
each attempt; terminal GPU state was 1665 MHz, 54 C, 0% utilisation, 0 MiB.
Reserved ids that produced no artifacts and remain unused: `TRAIN-17`,
`TRAIN-22`, `EVAL-26`, `EVAL-27`, `EVAL-31`, `EVAL-32`, `EVAL-33`, `EVAL-34`.
`D-0024` stops the queue; this push contains governance and interruption
evidence only.

Tooling: `gh` 2.106.0 is installed at `C:\Program Files\GitHub CLI\gh.exe` and on
the machine PATH, so the Actions page can be read from the shell. It is not yet
usable for this repository: the ambient `GITHUB_TOKEN` belongs to another account
and every API call against this private repo returns 404. `gh` prefers that
environment variable over any stored login, so an owner login has to happen in a
session where `GITHUB_TOKEN` is cleared first.

## Update rule

Every observable change - a new run, a killed process, a blocked gate, a handed-over
deliverable - rewrites this file in the same action. A stale state file is treated as
a missing one.
