# LESSONS.md — Recorded experience (why a rule exists, what broke)

This file holds **experience**: the event that exposed a gap, the rule that
followed, and a pointer back to in-tree evidence. Standing rules live in
`agent.md`; pure technical facts live in `code/REFERENCE.md`. Each entry has:

- **Event** — what happened, one trigger-and-consequence sentence.
- **Rule** — what the project now requires because of it.
- **Evidence** — repo-root-relative path (`path#anchor`) or decision id (`D-00xx`).

Pointers were checked with `Test-Path`; where the tree holds no direct incident
record, that is stated explicitly instead of inventing one.

---

## L-01. Double-zero initialization left a mechanism branch dead and untested

- **Event:** On A11 attempt 02 both copy-context branches (`ctx_v`, `ctx_u`) came
  out of the constructor at zero norm; the branch was frozen, and the trained
  gate/alpha values masked it so the arm looked alive. The identity test passes at
  alpha=0 regardless of init, while the old gradient test seeded non-zero weights
  by hand, so the real intersection (constructor init + an optimizer step) was
  never exercised and the dead branch reached the gate.
- **Rule:** A mechanism-specific parameter present on the arm must move under the
  optimizer; an exactly-zero optimizer delta fails the preflight mechanism-liveness
  check rather than being accepted as a live branch.
- **Evidence:** `runs/2026-12-03-corpus-v2/a11-tied256-copyctx-s42.attempt02-nullarm/ATTEMPT02_NOTE.md`; `report/PIPELINE_AUTOMATION.md#§10`; `code/tools/preflight_arm.py#_dead_mechanism_params`; `code/tests/test_copy_ctx_key.py`.

## L-02. The gate checked one arm and the launcher started another

- **Event:** The A07 → A08 gate record preflighted A08, but the recorded launch
  was A14; the "launched" verdict was attached to a different arm than the one the
  gate inspected.
- **Rule:** The post-arm gate reads the queue head from the queue file and refuses
  when the head id does not match `--next`; a mismatch writes a MISMATCH verdict
  and exits non-zero instead of stamping a launch against an unchecked arm.
- **Evidence:** `state/gates/A07_tied256_interlyr_s42__A08_tied256_interlyr_s43.json#launch.arm_id`; `state/gates/A07_tied256_interlyr_s42__A08_tied256_interlyr_s43.MISMATCH.md`; `state/tasks/T-0026.md#1`.

## L-03. ABORTED and PAUSED are two different interruptions, not one status

- **Event:** A force-kill (`stop --now`, ABORTED) and an after-epoch controlled
  pause (exit 10, PAUSED) both leave the arm interrupted and resumable; before the
  terminal-state derivation was centralized, a paused arm could be derived or read
  as aborted/failed, misstating the queue.
- **Rule:** Terminal status comes from one derivation module: exit 10 is PAUSED
  (never aborted or failed, stays resumable); force-kill is ABORTED. The split is
  pinned by a regression test.
- **Evidence:** `code/tools/terminal_state.py`; `code/tests/test_status_snapshot.py#test_paused_terminal_is_paused_not_aborted`; `state/tasks/T-0026.md#Follow-up`.
- **Evidence note:** No prose incident record naming an aborted/paused swap was
  found. Searched: `state/audit.log`, `runs/tests/reconcile_state_report.json`,
  `state/tasks/`, `report/**`. The anchors are the derivation source and its
  regression test; the recorded exposure is the A08 exit-10 pause in the reconcile
  report.

## L-04. Four ways the machine can blank or sleep; early diagnoses each missed the real cause

- **Event:** A training epoch stalled when the machine entered Modern Standby
  because STANDBYIDLE matched VIDEOIDLE; the per-user screensaver (60 s) then
  blanked the display with no runtime holder assertion, and the lid-close action was
  also left active. Standby, display-idle, screensaver and lid were first treated
  as interchangeable causes until each was probed separately.
- **Rule:** Preflight fails closed on non-zero STANDBYIDLE / HIBERNATEIDLE /
  VIDEOIDLE, non-zero ScreenSaveActive / ScreenSaveTimeOut, and non-zero LIDACTION
  AC/DC; the keep-awake holder re-asserts `ES_CONTINUOUS | ES_SYSTEM_REQUIRED |
  ES_DISPLAY_REQUIRED` and checks that a DISPLAY holder is still held at runtime.
- **Evidence:** `state/thermal_incidents.json#environment_events`; `code/tools/power_policy.py`; `code/tools/keep_awake.py`.

## L-05. WDDM hides occupancy and power-limit telemetry; the sidecar must stay read-only

- **Event:** Under WDDM, `--query-compute-apps` counts graphical processes as
  compute (so "non-empty = occupied" is always true), `power.limit` reports
  `[N/A]`, and `nvidia-smi -pl` is refused at the BIOS layer; relying on these
  fields produced unreliable occupancy and power telemetry.
- **Rule:** The thermal sidecar reads temperature / utilisation / memory only and
  never issues a power-limit command; the launch gate runs on temperature alone,
  and the other channels are recorded as telemetry.
- **Evidence:** `report/TRAINING_PLAN_V2.md#341` (`power.limit` `[N/A]`); `report/TRAINING_PLAN_V2.md#345` (`--query-compute-apps` under WDDM); `state/decisions/D-0017.md` (`-pl` refused by BIOS); `code/tools/gpu_thermal_log.py#read_power_limit`.

## L-06. 1950 MHz ran cooler, but the standing lock is 1900 MHz on discipline, not temperature

- **Event:** The 1950 MHz record measured cooler than the 1900 MHz record (lower
  peak and mean temperature), yet the operator fixed the standing lock at 1900 MHz;
  choosing the cooler clock would have mixed a thermal observation with a
  standardization choice.
- **Rule:** The standing lock is 1900 MHz so epoch times stay comparable and the
  setup is a single reproducible one; a cooler clock is not a reason to relock, and
  any clock change goes through the thermal ladder record rather than an ad-hoc
  override.
- **Evidence:** `state/thermal_ladder.json#retired_reason` ("1950 measured cooler but 1900 chosen"); `README.md#Training-hardware-guard`.

## L-07. Three denominator families must be named before any rate or threshold is compared

- **Event:** OOV, coverage and copy rates were computed against different
  denominators (all training tokens, in-vocabulary tokens, subset tokens); mixing
  them flips a conclusion, because a numerator from one family divided by another
  family's denominator does not measure the same quantity.
- **Rule:** Every reported rate states its family, numerator, denominator and which
  samples are in or out of the denominator before any threshold or cross-run
  comparison is drawn.
- **Evidence:** `runs/DENOMINATORS.md`; `report/TRAINING_PLAN_V2.md#606`; `state/tasks/T-0025.md#5`.

## L-08. A single-arm `start` wrote no terminal state, so the queue drifted

- **Event:** The A08 pause exposed the same defect as A14: the start path never
  wrote the terminal state, so the queue kept the arm `running` after the process
  had exited; hand-written reconciler logic then had to repair the drift and could
  itself diverge from the queue file.
- **Rule:** Terminal state is written by the single terminal-state derivation after
  an arm exits; the queue reconciles from that record instead of inferring a
  still-running process from a missing terminal file.
- **Evidence:** `state/tasks/T-0026.md#Follow-up`; `runs/tests/reconcile_state_report.json` (A08 drift: queue `running`, expected PAUSED); `code/tools/terminal_state.py`.
