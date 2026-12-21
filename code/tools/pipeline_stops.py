"""First-class halt conditions for the unattended pipeline supervisor.

Six explicit stop rules live here so the supervisor loop stays thin and every
rule can be exercised in isolation. A hit is persisted to
``state/control/pipeline_halt.json`` and surfaced with exit code 3; the
supervisor must never idle silently past a hit.

Self-healing thresholds (one over-temperature pause, one resume failure, one
red test run) are deliberately NOT stop conditions: they belong to the
supervisor's retry policy, not to this module.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Exit code used for every persisted halt.
HALT_EXIT_CODE = 3

#: C1 tied@256 frozen val ppl anchor; the mechanism-harm ceiling is a 5% band
#: above it. The anchor is owned by ``post_arm_gate``; the band multiplier is
#: the stop-rule's own constant.
C1_VAL_PPL_ANCHOR = 70.8240
MECHANISM_HARM_PPL_CEILING = round(C1_VAL_PPL_ANCHOR * 1.05, 4)

#: Free disk headroom below which the next arm cannot be launched safely.
MIN_FREE_DISK_BYTES = 3 * 1024**3

#: CPU logits max abs diff tolerated when the alpha=0 identity path is checked.
IDENTITY_LOGITS_TOL = 1e-5

#: Thermal escalation floor the ledger derates toward before the final halt.
DERATED_MHZ = 1800

#: Consecutive gate holds / lease self-heal failures that exhaust the budget.
MAX_CONSECUTIVE_GATE_HOLDS = 2
MAX_LEASE_SELFHEAL_FAILURES = 2

#: Non-zero crash gets one self-heal resume; the second failure halts.
MAX_CRASH_SELFHEALS = 1

#: train.py graceful-stop exit code; a pause is resumable, not a crash.
EXIT_PAUSED = 10


@dataclass(frozen=True)
class StopHit:
    """One persisted halt decision. ``evidence`` is a numeric probe of the rule."""

    code: int
    reason: str
    arm_id: str
    evidence: float
    at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "reason": self.reason,
            "arm_id": self.arm_id,
            "evidence": self.evidence,
            "at": self.at,
        }


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _best_ppl(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    best = metrics.get("best")
    if isinstance(best, dict):
        for key in ("val_ppl", "val_perplexity", "perplexity"):
            value = best.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    value = metrics.get("best_val_ppl")
    if isinstance(value, (int, float)):
        return float(value)
    loss = metrics.get("best_val_loss")
    if isinstance(loss, (int, float)) and math.isfinite(float(loss)):
        return math.exp(float(loss))
    return None


def _best_loss(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    best = metrics.get("best")
    if isinstance(best, dict) and isinstance(best.get("val_loss"), (int, float)):
        return float(best["val_loss"])
    value = metrics.get("best_val_loss")
    return float(value) if isinstance(value, (int, float)) else None


# --------------------------------------------------------------------------- rules


def eval_nan_inf_or_crash(
    *,
    arm_id: str,
    metrics: dict[str, Any] | None,
    exit_code: int | None,
    crash_attempts: int,
) -> StopHit | None:
    """Condition 1: non-finite metrics, or a non-zero exit after one self-heal.

    A graceful pause (exit 10) is a resumable threshold, not a crash.
    """
    loss = _best_loss(metrics)
    ppl = _best_ppl(metrics)
    if loss is not None and not math.isfinite(loss):
        return StopHit(
            code=1,
            reason=f"best validation loss is not finite: {loss}",
            arm_id=arm_id,
            evidence=float(loss),
            at=_now(),
        )
    if ppl is not None and not math.isfinite(ppl):
        return StopHit(
            code=1,
            reason=f"best validation perplexity is not finite: {ppl}",
            arm_id=arm_id,
            evidence=float(ppl),
            at=_now(),
        )

    code = exit_code if exit_code is not None else 0
    if code != 0 and code != EXIT_PAUSED and crash_attempts > MAX_CRASH_SELFHEALS:
        return StopHit(
            code=1,
            reason=(
                f"arm exited non-zero ({code}) and self-heal resume #{crash_attempts} still failed"
            ),
            arm_id=arm_id,
            evidence=float(code),
            at=_now(),
        )
    return None


def eval_anchor_and_identity(
    *,
    arm_id: str,
    expected_params: int | None,
    recorded_params: int | None,
    identity_max_abs_diff: float | None,
    tie_identity_ok: bool | None,
) -> StopHit | None:
    """Condition 2: parameter anchor, alpha=0 identity, or tie identity failed.

    Inputs that are absent on disk are skipped rather than treated as failure;
    the gate's hard stage owns the on-disk anchor check, this mirrors it for the
    stop ledger.
    """
    if (
        expected_params is not None
        and recorded_params is not None
        and int(recorded_params) != int(expected_params)
    ):
        delta = abs(int(recorded_params) - int(expected_params))
        return StopHit(
            code=2,
            reason=(
                f"parameter anchor mismatch: recorded={recorded_params} expected={expected_params}"
            ),
            arm_id=arm_id,
            evidence=float(delta),
            at=_now(),
        )

    identity_diff = float(identity_max_abs_diff) if identity_max_abs_diff is not None else None
    if identity_diff is not None and (
        not math.isfinite(identity_diff) or identity_diff >= IDENTITY_LOGITS_TOL
    ):
        return StopHit(
            code=2,
            reason=(
                "alpha=0 identity path fails: CPU logits max abs diff "
                f"{identity_max_abs_diff} >= {IDENTITY_LOGITS_TOL}"
            ),
            arm_id=arm_id,
            evidence=identity_diff,
            at=_now(),
        )

    if tie_identity_ok is False:
        return StopHit(
            code=2,
            reason="tied arm: output storage is not the embedding identity",
            arm_id=arm_id,
            evidence=1.0,
            at=_now(),
        )
    return None


def eval_mechanism_harm(*, arm_id: str, tied: bool, ppl: float | None) -> StopHit | None:
    """Condition 3: a tied pillar above the 5% harm band over C1."""
    if tied and ppl is not None and math.isfinite(ppl) and ppl > MECHANISM_HARM_PPL_CEILING:
        return StopHit(
            code=3,
            reason=(
                f"tied arm val ppl {ppl:.4f} exceeds harm ceiling {MECHANISM_HARM_PPL_CEILING}"
            ),
            arm_id=arm_id,
            evidence=float(ppl),
            at=_now(),
        )
    return None


def eval_thermal_chain(
    *,
    arm_id: str,
    ladder: dict[str, Any],
    incidents: dict[str, Any],
) -> StopHit | None:
    """Condition 4: the escalation chain walked to its end.

    Reads the existing ledger only; this module never writes thermal policy.
    The chain is spent when the ledger flags halted, or when another incident
    landed after the derate to 1800 MHz.
    """
    escalation = incidents.get("escalation", {}) or {}
    count = int(incidents.get("count") or len(incidents.get("incidents", [])) or 0)

    if escalation.get("halted"):
        halt_reason = escalation.get("halt_reason") or "no reason recorded"
        return StopHit(
            code=4,
            reason=f"thermal ledger halted: {halt_reason}",
            arm_id=arm_id,
            evidence=float(count),
            at=_now(),
        )

    derated_to = escalation.get("derated_to")
    if derated_to == DERATED_MHZ and count >= 4:
        return StopHit(
            code=4,
            reason=(
                f"thermal chain exhausted: incident #{count} after derate to {DERATED_MHZ} MHz"
            ),
            arm_id=arm_id,
            evidence=float(count),
            at=_now(),
        )
    return None


def eval_resource(
    *,
    arm_id: str,
    free_bytes: int | None,
    lease_failures: int,
    gate_holds: int,
) -> StopHit | None:
    """Condition 5: disk headroom, repeated lease conflict, repeated gate hold."""
    if free_bytes is not None and free_bytes < MIN_FREE_DISK_BYTES:
        free_gb = free_bytes / 1024**3
        return StopHit(
            code=5,
            reason=f"free disk space {free_gb:.2f} GB below 3 GB floor",
            arm_id=arm_id,
            evidence=round(free_gb, 4),
            at=_now(),
        )
    if lease_failures >= MAX_LEASE_SELFHEAL_FAILURES:
        return StopHit(
            code=5,
            reason=f"run_dir lease conflict self-heal failed {lease_failures} times",
            arm_id=arm_id,
            evidence=float(lease_failures),
            at=_now(),
        )
    if gate_holds >= MAX_CONSECUTIVE_GATE_HOLDS:
        return StopHit(
            code=5,
            reason=f"gate held {gate_holds} consecutive times; next arm not released",
            arm_id=arm_id,
            evidence=float(gate_holds),
            at=_now(),
        )
    return None


def eval_conclusion_reversal(
    *,
    arm_id: str,
    tied_ppl: float | None,
    untied_ppl: float | None,
) -> StopHit | None:
    """Condition 6: same-width tied arm no longer beats its untied control."""
    if (
        tied_ppl is not None
        and untied_ppl is not None
        and math.isfinite(tied_ppl)
        and math.isfinite(untied_ppl)
        and tied_ppl >= untied_ppl
    ):
        delta = tied_ppl - untied_ppl
        return StopHit(
            code=6,
            reason=(
                f"conclusion reversal: tied val ppl {tied_ppl:.4f} is not below "
                f"untied {untied_ppl:.4f}"
            ),
            arm_id=arm_id,
            evidence=round(delta, 4),
            at=_now(),
        )
    return None


# --------------------------------------------------------------------------- entry point


def evaluate(context: dict[str, Any]) -> StopHit | None:
    """Run rules 1..6 in order; return the first hit, or None when all clear."""
    checks = (
        lambda: eval_nan_inf_or_crash(**context["crash"]),
        lambda: eval_anchor_and_identity(**context["anchor"]),
        lambda: eval_mechanism_harm(**context["harm"]),
        lambda: eval_thermal_chain(**context["thermal"]),
        lambda: eval_resource(**context["resource"]),
        lambda: eval_conclusion_reversal(**context["reversal"]),
    )
    for check in checks:
        hit = check()
        if hit is not None:
            return hit
    return None


def write_halt(halt_file: Path, hit: StopHit) -> Path:
    """Persist the halt record; one file, overwritten on a later halt."""
    halt_file.parent.mkdir(parents=True, exist_ok=True)
    halt_file.write_text(
        json.dumps(hit.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return halt_file
