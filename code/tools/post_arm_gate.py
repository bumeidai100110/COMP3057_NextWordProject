"""Post-arm preparation gate: verdict on the finished arm before releasing the next.

Pipeline seat covered here: "previous arm finished -> analyze -> verdict ->
release / hold". This script neither writes training code nor trains; it reads
the previous arm's metrics, classifies the result against frozen thresholds,
runs the atomic test subset, replays the next arm's preflight through its CLI,
and only then starts the queue (under ``--apply``).

Execution order (any failure stops, writes the result JSON and exits non-zero):

  1. Hard gate  - metrics file present and parsable, best val loss finite,
     ``test_id`` / ``test_ood`` present, parameter count matches the arm spec
     anchor (``spec.expected_params``, owned by ``nwlm.arm_spec``), previous
     run_dir exists.
  2. Classify   - frozen val-perplexity thresholds decide the branch.
  3. pytest     - atomic test subset only, ``-p no:cacheprovider``.
  4. Preflight  - ``preflight_arm.py --arm <next>`` via subprocess; exit 0
     only. The gate sees the same CLI output a human would see.
  5. Launch     - dry-run records ``would_launch``; ``--apply`` re-reads the
     queue head and refuses (``head_mismatch``) when it is not the declared
     ``--next`` arm; otherwise it calls ``train_queue.start(source="gate")``
     and records its return payload.

Result artifact: ``state/gates/<prev>__<next>.json``.

Usage:
    python code/tools/post_arm_gate.py --prev A03_untied128_base_s42 --next A04_tied256_base_s43
    python code/tools/post_arm_gate.py --prev A03_untied128_base_s42 --next A04_tied256_base_s43 --apply --json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import train_queue  # noqa: E402

# --------------------------------------------------------------------------- frozen rules

# Val-perplexity anchors. A02 (original C0): untied@256, 16,693,526 params,
# val ppl 76.2272. A01 (original C1): tied@256, 9,479,190 params, val ppl
# 70.8240. These constants are the single source of the threshold rule; the
# report must not restate another set.
T128_VAL_PPL_ABOVE_C0 = 76.2272
T128_VAL_PPL_AT_OR_BELOW_C1 = 70.8240

#: Mechanism arms are judged against a 5% band over the A01 anchor, not against
#: the A03 three-branch table; above this ceiling the arm is mechanism-harmful.
MECHANISM_HARM_PPL_CEILING = round(T128_VAL_PPL_AT_OR_BELOW_C1 * 1.05, 4)

# Atomic test subset replayed before the next arm is released. Cache provider
# is disabled so the gate leaves no pytest state behind.
TEST_FILES = (
    "test_arm_spec.py",
    "test_preflight_arm.py",
    "test_training_queue.py",
)

PYTHON = os.environ.get("AGENTOPS_PYTHON") or r"D:\Anything\python\python.exe"
SUBPROCESS_TIMEOUT_S = 900

# Verdict labels.
VERDICT_PENDING = "pending"
VERDICT_HOLD = "hold"
VERDICT_TEST_FAILED = "test_failed"
VERDICT_PREFLIGHT_FAILED = "preflight_failed"
VERDICT_LAUNCH_REFUSED = "launch_refused"
VERDICT_HEAD_MISMATCH = "head_mismatch"
VERDICT_CLEARED = "cleared"
VERDICT_LAUNCHED = "launched"
VERDICT_ERROR = "error"

# Exit codes: green 0; every failure class has its own non-zero code.
EXIT_OK = 0
EXIT_HOLD = 2
EXIT_TEST_FAILED = 3
EXIT_PREFLIGHT_FAILED = 4
EXIT_LAUNCH_REFUSED = 5
EXIT_HEAD_MISMATCH = 6
EXIT_ERROR = 1

_EXIT_BY_VERDICT = {
    VERDICT_PENDING: EXIT_HOLD,
    VERDICT_HOLD: EXIT_HOLD,
    VERDICT_TEST_FAILED: EXIT_TEST_FAILED,
    VERDICT_PREFLIGHT_FAILED: EXIT_PREFLIGHT_FAILED,
    VERDICT_LAUNCH_REFUSED: EXIT_LAUNCH_REFUSED,
    VERDICT_HEAD_MISMATCH: EXIT_HEAD_MISMATCH,
    VERDICT_CLEARED: EXIT_OK,
    VERDICT_LAUNCHED: EXIT_OK,
}

# Branch table. Every branch keeps ``code_change: none``: the next arm's args
# do not need to change. Only the downgraded branch demands a report wording
# revision; A04 still runs unchanged.
BRANCHES: dict[str, dict[str, Any]] = {
    "tie_holds_under_more_params": {
        "conclusion": "tie benefit still holds under more parameters",
        "code_change": "none",
        "report_action": None,
    },
    "tie_holds_width_matters": {
        "conclusion": "tie holds but embedding width matters",
        "code_change": "none",
        "report_action": None,
    },
    "c1_conclusion_downgraded": {
        "conclusion": (
            "A01 conclusion downgraded to the joint effect of narrow embedding and shared matrix"
        ),
        "code_change": "none",
        "report_action": {
            "level": "required",
            "target": "report wording",
            "message": (
                "Revise the A01 claim: the tying advantage cannot be isolated "
                "from the narrow-embedding choice; report it as a joint effect "
                "of narrow embedding plus shared matrix."
            ),
            "note": "A04 args stay unchanged; the arm still runs.",
        },
    },
    "mechanism_arm": {
        "conclusion": (
            "non-A03 mechanism arm; judged against the mechanism-harm ppl "
            "ceiling rather than the A03 branch table"
        ),
        "code_change": "none",
        "report_action": None,
    },
}


# --------------------------------------------------------------------------- io helpers


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _load_queue_doc(queue_file: str | None) -> dict[str, Any]:
    if queue_file:
        return json.loads(Path(queue_file).read_text(encoding="utf-8"))
    return train_queue.load_queue()


def _load_metrics(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, f"metrics file unreadable: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"metrics file is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "metrics payload is not a JSON object"
    return payload, None


def _resolve_metrics_path(
    run_dir: Path, arm: dict[str, Any] | None
) -> Path | None:
    """Locate the metrics file by arm variant, with a legacy glob fallback.

    Variant-isolated arms write ``<variant>_metrics.json``; the legacy path is
    ``both_metrics.json``. A missing file returns ``None`` rather than a
    hard-coded path that does not exist on disk.
    """
    variant = "both"
    if arm is not None:
        _ids, _seed, variant, _extras = train_queue._split_args(arm.get("args", []))
    results = run_dir / "results"
    candidates: list[Path] = []
    if variant and variant != "both":
        candidates.append(results / f"{variant}_metrics.json")
    candidates.append(results / "both_metrics.json")
    if results.is_dir():
        candidates.extend(sorted(results.glob("*_metrics.json")))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _val_loss(metrics: dict[str, Any]) -> float | None:
    """Best validation loss. Tolerates the nested ``best.val_loss`` layout and
    the flat top-level ``best_val_loss`` key used by the current metrics file.
    """
    best = metrics.get("best")
    if isinstance(best, dict) and isinstance(best.get("val_loss"), (int, float)):
        return float(best["val_loss"])
    value = metrics.get("best_val_loss")
    return float(value) if isinstance(value, (int, float)) else None


def _val_ppl(metrics: dict[str, Any], loss: float | None) -> float | None:
    """Best validation perplexity. Reads a stored value when present, otherwise
    derives ``exp(loss)``; the metrics file records loss only.
    """
    best = metrics.get("best") if metrics else None
    if isinstance(best, dict):
        for key in ("val_ppl", "val_perplexity", "perplexity"):
            value = best.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    if loss is not None and math.isfinite(loss):
        return math.exp(loss)
    return None


def _parse_arm_spec(arm: dict[str, Any]) -> tuple[Any, list[str] | None]:
    """Resolve the arm spec through ``nwlm.arm_spec``.

    The parameter anchor lives in ``spec.expected_params``; this module must
    not keep a second copy. Returns ``(spec, None)`` or ``(None, problems)``.
    """
    from nwlm.arm_spec import ArmSpecError, parse_arm

    try:
        return parse_arm(arm), None
    except ArmSpecError as exc:
        return None, list(exc.problems)


# --------------------------------------------------------------------------- gate stages


def classify_branch(ppl: float) -> dict[str, Any]:
    """Map best val ppl to the frozen A03 threshold branch.

    Boundary placement:
      * ``ppl > 76.2272``  -> tie holds under more parameters;
      * ``70.8240 < ppl <= 76.2272`` -> tie holds but width matters;
      * ``ppl <= 70.8240`` -> A01 conclusion downgraded.
    """
    if ppl > T128_VAL_PPL_ABOVE_C0:
        key = "tie_holds_under_more_params"
    elif ppl > T128_VAL_PPL_AT_OR_BELOW_C1:
        key = "tie_holds_width_matters"
    else:
        key = "c1_conclusion_downgraded"
    spec = BRANCHES[key]
    return {
        "branch": key,
        "conclusion": spec["conclusion"],
        "code_change": spec["code_change"],
        "report_action": spec["report_action"],
        "proceed_ok": True,
    }


def classify_mechanism_arm() -> dict[str, Any]:
    """Branch record for a non-A03 mechanism arm.

    The only threshold for these arms is the mechanism-harm ceiling evaluated
    by the gate; the A03 three-branch table does not apply to their spec.
    """
    spec = BRANCHES["mechanism_arm"]
    return {
        "branch": "mechanism_arm",
        "conclusion": spec["conclusion"],
        "code_change": spec["code_change"],
        "report_action": spec["report_action"],
        "proceed_ok": True,
    }


def _is_t128_anchor(arm_id: str, spec: Any) -> bool:
    """True when the prev arm is the untied@128 A03 anchor.

    The A03 threshold table only holds for that spec; every other arm routes
    to the mechanism branch. The queue id is kept as the explicit anchor name
    so a hand-labeled A03 arm is recognized even before its args parse.
    """
    if arm_id == "A03_untied128_base_s42":
        return True
    if spec is None:
        return False
    return getattr(spec, "tied", True) is False and getattr(spec, "embed_dim", None) == 128


_EXIT_CODE_RE = re.compile(r"exit\s+(-?\d+)", re.IGNORECASE)

#: Wrapper exit codes that mean the arm ran to an end, not that it vanished.
TERMINAL_EXIT_CODES = {0, 10}


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _terminal_evidence(arm: dict[str, Any], run_dir: Path | None) -> tuple[bool, str]:
    """Whether the previous arm provably reached an end, plus the signal used.

    Three independent on-disk sources are checked. The caller's ``status`` field
    is only one of them: supervisor digests can omit it, and a missing status
    used to fall through to the freshness test, which kept a finished arm
    looking busy for a full hour of log freshness.
    """
    status = arm.get("status")
    if status in train_queue.DONE_STATUSES:
        return True, f"queue status={status}"
    if run_dir is None or not run_dir.is_dir():
        return False, ""

    finished = _read_json_object(run_dir / "thermal" / "finished.json")
    if finished is not None:
        finished_at = finished.get("finished_at")
        started_at = train_queue._read_started_at(run_dir)
        if isinstance(finished_at, str) and (started_at is None or finished_at > started_at):
            return True, f"thermal/finished.json finished_at={finished_at}"

    try:
        exit_text = (run_dir / "supervisor.exit.txt").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        exit_text = ""
    if exit_text:
        match = _EXIT_CODE_RE.search(exit_text)
        if match is not None and int(match.group(1)) in TERMINAL_EXIT_CODES:
            return True, f"supervisor.exit.txt exit {match.group(1)}"
    return False, ""


def _hard_gate(
    queue_doc: dict[str, Any], prev_id: str, root: Path
) -> tuple[dict[str, Any], dict[str, Any] | None, Any]:
    problems: list[str] = []
    stop_condition: int | None = None

    arm = train_queue._arm_by_id(queue_doc, prev_id)
    if arm is None:
        problems.append(f"arm {prev_id} not found in queue")
        hard = {
            "ok": False,
            "running": False,
            "running_pid": None,
            "terminal": False,
            "terminal_source": "",
            "problems": problems,
            "missing": None,
            "anchor_mismatch": False,
            "non_finite": False,
            "stop_condition": None,
            "run_dir": None,
            "metrics_path": None,
            "parameters": None,
            "expected_params": None,
            "best_val_loss": None,
            "prev_best_val_ppl": None,
        }
        return hard, None, None

    run_dir_rel = arm.get("run_dir")
    run_dir = root / run_dir_rel if run_dir_rel else None
    run_dir_exists = run_dir is not None and run_dir.is_dir()
    if not run_dir_exists:
        problems.append(f"run_dir does not exist: {run_dir_rel}")

    # Running detection: a terminal signal on disk always wins, because the
    # caller's arm digest may not carry ``status`` at all and fresh log lines
    # are not proof that a process is alive.
    active = train_queue.load_active()
    active_match = bool(active and active.get("arm_id") == prev_id)
    if run_dir_exists:
        pid = active.get("supervisor_pid") if active_match else train_queue._evidence_pid(run_dir)
    else:
        pid = None
    alive = pid is not None and train_queue._alive(pid)
    terminal, terminal_source = _terminal_evidence(arm, run_dir)

    if terminal:
        running = False
    elif active_match or alive:
        running = True
    else:
        # No live pid and no active record: only a short grace window is
        # allowed, for the case where the process just exited and its log
        # lines have not been flushed to disk yet.
        running = run_dir_exists and train_queue._fresh_evidence(run_dir)
        if running:
            terminal_source = "fresh evidence within grace window"

    metrics_path = _resolve_metrics_path(run_dir, arm) if run_dir else None
    metrics: dict[str, Any] | None = None
    metrics_missing: str | None = None
    if run_dir_exists:
        if metrics_path is not None:
            metrics, load_error = _load_metrics(metrics_path)
            if load_error:
                metrics_missing = load_error
                problems.append(load_error)
        else:
            metrics_missing = f"no metrics file under {run_dir_rel}/results"
            problems.append(metrics_missing)
    elif run_dir_rel:
        metrics_missing = f"results directory missing under {run_dir_rel}"
        problems.append(metrics_missing)

    loss = _val_loss(metrics) if metrics else None
    non_finite = False
    if metrics and loss is None:
        problems.append("best validation loss missing from metrics")
    elif loss is not None and not math.isfinite(loss):
        non_finite = True
        problems.append(f"best validation loss is not finite: {loss}")
        stop_condition = 1

    if metrics and not isinstance(metrics.get("test_id"), dict):
        problems.append("test_id split missing from metrics")
    if metrics and not isinstance(metrics.get("test_ood"), dict):
        problems.append("test_ood split missing from metrics")

    spec: Any = None
    spec_problems: list[str] | None = None
    if arm is not None:
        spec, spec_problems = _parse_arm_spec(arm)
    if spec_problems:
        problems.append("arm spec rejected: " + "; ".join(spec_problems))

    expected_params = getattr(spec, "expected_params", None)
    recorded_params = metrics.get("parameters") if metrics else None
    anchor_mismatch = False
    if recorded_params is None:
        problems.append("parameter count missing from metrics")
    elif expected_params is None:
        problems.append("expected_params anchor missing from arm spec")
    elif int(recorded_params) != int(expected_params):
        anchor_mismatch = True
        problems.append(
            f"parameter anchor mismatch: expected={expected_params} actual={recorded_params}"
        )
        stop_condition = 2

    ppl = _val_ppl(metrics, loss)
    hard = {
        "ok": not problems and not running,
        "running": running,
        "running_pid": pid,
        "terminal": terminal,
        "terminal_source": terminal_source,
        "problems": problems,
        "missing": metrics_missing,
        "anchor_mismatch": anchor_mismatch,
        "non_finite": non_finite,
        "stop_condition": stop_condition,
        "run_dir": str(run_dir) if run_dir else None,
        "metrics_path": str(metrics_path) if metrics_path else None,
        "parameters": recorded_params,
        "expected_params": expected_params,
        "best_val_loss": loss,
        "prev_best_val_ppl": ppl,
    }
    return hard, arm, spec


def _run_subprocess(
    cmd: list[str], cwd: Path, timeout: int = SUBPROCESS_TIMEOUT_S
) -> dict[str, Any]:
    started = time.time()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        code, out, err = completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as exc:
        code, out, err = 124, exc.stdout or "", f"timeout after {timeout}s"
    except OSError as exc:
        code, out, err = 127, "", str(exc)
    return {
        "ok": code == 0,
        "exit_code": code,
        "duration_s": round(time.time() - started, 4),
        "command": cmd,
        "stdout_tail": (out or "").strip().splitlines()[-20:],
        "stderr_tail": (err or "").strip().splitlines()[-20:],
    }


def _run_pytest() -> dict[str, Any]:
    tests_dir = _CODE_DIR / "tests"
    cmd = [
        PYTHON,
        "-m",
        "pytest",
        *[str(tests_dir / name) for name in TEST_FILES],
        "-p",
        "no:cacheprovider",
        "-q",
    ]
    return _run_subprocess(cmd, _CODE_DIR)


def _run_preflight(next_id: str) -> dict[str, Any]:
    cmd = [PYTHON, str(_TOOLS_DIR / "preflight_arm.py"), "--arm", next_id]
    return _run_subprocess(cmd, ROOT)


def _write_result(root: Path, result: dict[str, Any]) -> Path:
    out = root / "state" / "gates" / f"{result['prev']}__{result['next']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _base_result(prev: str, next_id: str, apply: bool) -> dict[str, Any]:
    return {
        "prev": prev,
        "next": next_id,
        "branch": None,
        "prev_best_val_ppl": None,
        "thresholds": {
            "above_c0": T128_VAL_PPL_ABOVE_C0,
            "at_or_below_c1": T128_VAL_PPL_AT_OR_BELOW_C1,
        },
        "code_change": None,
        "report_action": None,
        "conclusion": None,
        "proceed_ok": None,
        "stop_condition": None,
        "hard_gate": None,
        "pytest": None,
        "preflight": None,
        "verdict": None,
        "would_launch": False,
        "launched": False,
        "refused_reason": None,
        "launch": None,
        "mode": "apply" if apply else "dry_run",
        "generated_at": _now(),
    }


def run_gate(
    prev: str,
    next_id: str,
    apply: bool = False,
    queue_file: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Run the full gate and persist the result JSON. Returns the result dict."""
    root = root or ROOT
    result = _base_result(prev, next_id, apply)

    # Stage 1: hard gate. A live prev arm is pending, not a hold; on other
    # failures: no pytest, no preflight, no launch.
    queue_doc = _load_queue_doc(queue_file)
    hard, _arm, spec = _hard_gate(queue_doc, prev, root)
    result["hard_gate"] = hard

    if hard["running"]:
        result["verdict"] = VERDICT_PENDING
        result["refused_reason"] = f"prev={prev} still running; wait"
        _write_result(root, result)
        return result

    if not hard["ok"]:
        result["verdict"] = VERDICT_HOLD
        result["stop_condition"] = hard["stop_condition"]
        result["refused_reason"] = "; ".join(hard["problems"])
        _write_result(root, result)
        return result

    # Stage 2: threshold classification. The A03 branch table only applies to
    # the untied@128 anchor; every other arm is a mechanism arm judged against
    # the harm ceiling. All branches keep code_change=none.
    ppl = hard["prev_best_val_ppl"]
    if _is_t128_anchor(prev, spec):
        decision = classify_branch(ppl)
        result["stop_condition"] = None
    else:
        decision = classify_mechanism_arm()
        if ppl is not None and math.isfinite(ppl) and ppl > MECHANISM_HARM_PPL_CEILING:
            result["stop_condition"] = 3
            decision["proceed_ok"] = False
    result["branch"] = decision["branch"]
    result["conclusion"] = decision["conclusion"]
    result["code_change"] = decision["code_change"]
    result["report_action"] = decision["report_action"]
    result["proceed_ok"] = decision["proceed_ok"]
    result["prev_best_val_ppl"] = ppl

    if result["stop_condition"] == 3:
        result["verdict"] = VERDICT_HOLD
        result["refused_reason"] = (
            f"mechanism harm: val ppl {ppl:.4f} exceeds ceiling {MECHANISM_HARM_PPL_CEILING}"
        )
        _write_result(root, result)
        return result

    # Stage 3: atomic pytest subset. Failure rolls back to the code-change step.
    pytest_result = _run_pytest()
    result["pytest"] = pytest_result
    if not pytest_result["ok"]:
        result["verdict"] = VERDICT_TEST_FAILED
        result["refused_reason"] = (
            "pytest subset failed; roll back to the code-change step, fix the "
            "code, then re-run the tested stage"
        )
        _write_result(root, result)
        return result

    # Stage 4: next arm preflight through its CLI.
    preflight_result = _run_preflight(next_id)
    result["preflight"] = preflight_result
    if not preflight_result["ok"]:
        result["verdict"] = VERDICT_PREFLIGHT_FAILED
        result["refused_reason"] = (
            f"preflight exit code {preflight_result['exit_code']}; arm {next_id} not released"
        )
        _write_result(root, result)
        return result

    # Stage 5: launch decision. Dry-run only records intent; --apply starts the
    # queue through the existing back end (blocked-arm refusal is recorded there).
    # Before starting, re-read the queue file itself and bind the launch to the
    # declared next arm: a head that resolves to another arm is refused, and no
    # start call leaves this gate.
    result["would_launch"] = True
    if not apply:
        result["verdict"] = VERDICT_CLEARED
        _write_result(root, result)
        return result

    fresh_doc = _load_queue_doc(queue_file)
    head = train_queue.queue_head(fresh_doc)
    head_id = head["id"] if head is not None else None
    if head is not None and head_id != next_id:
        result["verdict"] = VERDICT_HEAD_MISMATCH
        result["refused_reason"] = (
            f"queue head {head_id} does not match declared next arm {next_id}; "
            "launch refused"
        )
        result["launch"] = {
            "ok": False,
            "reason": result["refused_reason"],
            "declared_next": next_id,
            "queue_head": head_id,
        }
        _write_result(root, result)
        return result

    started = train_queue.start(source="gate")
    result["launch"] = started
    if started.get("ok"):
        result["verdict"] = VERDICT_LAUNCHED
        result["launched"] = True
    else:
        result["verdict"] = VERDICT_LAUNCH_REFUSED
        result["refused_reason"] = started.get("reason") or "queue start refused"
    _write_result(root, result)
    return result


# --------------------------------------------------------------------------- cli


def _parse_cli(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-arm preparation gate")
    parser.add_argument("--prev", required=True, help="finished arm id")
    parser.add_argument("--next", required=True, dest="next_id", help="next arm id")
    parser.add_argument("--apply", action="store_true", help="start the queue after a green gate")
    parser.add_argument("--queue-file", default=None, help="override queue JSON path")
    parser.add_argument("--json", action="store_true", help="print result JSON to stdout")
    return parser.parse_args(argv)


def _print_human(result: dict[str, Any]) -> None:
    """Human-readable stage lines; always on by default for unattended runs."""
    hard = result.get("hard_gate") or {}
    if hard.get("running"):
        print(f"[gate] prev={result['prev']} still running; wait", flush=True)
    elif hard.get("ok"):
        print("[hard] ok", flush=True)
    else:
        print(f"[hard] hold: {result.get('refused_reason')}", flush=True)

    if result.get("branch"):
        ppl = result.get("prev_best_val_ppl")
        ppl_text = f"{ppl:.4f}" if isinstance(ppl, (int, float)) else "n/a"
        print(f"[branch] {result['branch']} ppl={ppl_text}", flush=True)

    pytest_result = result.get("pytest")
    if pytest_result is not None:
        state = "ok" if pytest_result["ok"] else f"exit {pytest_result['exit_code']}"
        print(f"[pytest] {state}", flush=True)

    preflight_result = result.get("preflight")
    if preflight_result is not None:
        state = "ok" if preflight_result["ok"] else f"exit {preflight_result['exit_code']}"
        print(f"[preflight] {state}", flush=True)

    stop = result.get("stop_condition")
    stop_text = f" stop_condition={stop}" if stop is not None else ""
    print(f"[verdict] {result.get('verdict')}{stop_text}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli(argv)
    try:
        result = run_gate(
            args.prev,
            args.next_id,
            apply=args.apply,
            queue_file=args.queue_file,
        )
    except Exception as exc:  # fail closed: persist an error record when possible
        result = _base_result(args.prev, args.next_id, args.apply)
        result["verdict"] = VERDICT_ERROR
        result["refused_reason"] = f"gate crashed: {exc}"
        with contextlib.suppress(OSError):
            _write_result(ROOT, result)

    if result.get("verdict"):
        _print_human(result)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return _EXIT_BY_VERDICT.get(result["verdict"], EXIT_ERROR)


if __name__ == "__main__":
    sys.exit(main())
