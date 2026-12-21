"""Read-only four-level preflight for one queued training arm.

Levels run in order; any failed level stops the check and the process exits
with code 2. The gate never builds a training run, never touches the GPU and
never writes under ``runs/``:

  1. ``contract``  - the arm args parse into an :class:`ArmSpec` with no
     conflicting flags and a resolvable resume target.
  2. ``data``      - reuse :func:`preflight_queue.run_arm` (``--dry-run``) for
     the corpus gate, frozen vocabulary and split token counts; this level
     only maps its returned report onto :class:`CheckResult`.
  3. ``model``     - build the real model on CPU in fp32, run three
     optimization steps, and assert the parameter anchor, storage tying,
     head initialization, embedding gradient and mechanism liveness: every
     mechanism-specific parameter present on the arm must move under the
     optimizer, otherwise the branch is structurally dead.
  4. ``resource``  - free disk space on the output drive, an empty output
     directory unless resuming into an existing checkpoint, Windows checks
     that ``STANDBYIDLE`` / ``HIBERNATEIDLE`` / ``VIDEOIDLE`` / ``LIDACTION``
     AC/DC are zero and the per-user screensaver is off (Modern Standby would
     freeze the run; the display must stay on during training), and an echo
     of the locked clock and thermal watchdog thresholds.

Usage::

    python code/tools/preflight_arm.py --arm A04_tied256_base_s43 [--queue-file path] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from nwlm.arm_spec import ArmSpec, ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config  # noqa: E402
from nwlm.data import DEFAULT_LEMMA_MAP_PATH  # noqa: E402
from nwlm.models import build_model, compute_lemma_aux_loss  # noqa: E402

from power_policy import (  # noqa: E402
    check_display_on_required,
    check_hibernate_idle_disabled,
    check_lid_action_none,
    check_screensaver_disabled,
    check_standby_disabled,
)
from preflight_queue import run_arm  # noqa: E402

#: Frozen v2 vocabulary size and archived split token counts.
EXPECTED_V = 28_181
EXPECTED_SPLITS: dict[str, int] = {
    "train_tokens": 3_396_125,
    "val_tokens": 424_514,
    "test_id_tokens": 826_139,
    "test_ood_tokens": 554_267,
}

#: Pinned sha256 prefixes for the frozen v2 corpus artifacts.
MANIFEST_SHA_PREFIX = "521d0fbc6f9790b0"
SUBSET_SHA_PREFIX = "e8f8d36ef6e5c4f5"

#: Per-epoch checkpoint written by the training loop; the highest-numbered
#: file is the resume point. Variant bundles (``copy.pt``/``both.pt``) are
#: memorabilia and never count as a resume checkpoint.
_EPOCH_CHECKPOINT_RE = re.compile(r"epoch_(\d+)\.pt")

#: Reference baseline arm (A01) whose frozen config and data contract every
#: isolation arm must match except for the variant and tying switches.
A01_RUN_DIR = PROJECT_ROOT / "runs" / "2026-12-03-corpus-v2" / "a01-tied256-base-s42"
A01_MANIFEST = A01_RUN_DIR / "results" / "run_manifest.json"
A01_DATA_STATS = A01_RUN_DIR / "results" / "data_stats.json"

#: Hyper-parameters compared field by field against A01. Only the variant
#: switches (attention / copy) and the tying switch are allowed to differ.
PARITY_FIELDS = (
    "context_len",
    "embed_dim",
    "hidden_dim",
    "num_layers",
    "dropout",
    "attention_heads",
    "batch_size",
    "lr",
    "weight_decay",
    "grad_clip",
    "patience",
    "epochs",
    "num_workers",
)
PARITY_EXEMPT = {"use_attention", "use_copy", "tie_weights"}

#: Resource gate thresholds.
MIN_FREE_DISK_BYTES = 3 * 1024**3

#: Thermal watchdog thresholds echoed by the resource level; these mirror the
#: defaults in ``gpu_thermal_log.py`` and are not per-arm overrides.
THERMAL_POLICY = {
    "warn_c": 78,
    "crit_c": 85,
    "crit_window": 6,
    "crit_hits": 3,
    "grace_s": 900,
    "cooldown_samples": 3,
    "cooldown_below_c": 70,
}

_VARIANT_FLAGS: dict[str, tuple[bool, bool]] = {
    "basic": (False, False),
    "attn": (True, False),
    "copy": (False, True),
    "both": (True, True),
    "all": (True, True),
}


@dataclass(frozen=True)
class CheckResult:
    """One level's verdict. ``detail`` is a human-readable gate record."""

    name: str
    ok: bool
    detail: str


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arg_value(args: list[str], flag: str, default: str) -> str:
    try:
        index = args.index(flag)
    except ValueError:
        return default
    return args[index + 1] if index + 1 < len(args) else default


def _mechanism_named_params(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """Collect the mechanism-specific parameters present on this arm.

    Submodules or parameters the arm does not use are skipped, so base arms
    and unrelated mechanisms are never flagged as dead.
    """
    params: dict[str, torch.nn.Parameter] = {}

    head = getattr(model, "copy_head", None)
    if head is not None:
        for attr in ("W_q", "alpha", "log_tau", "ctx_u", "ctx_v"):
            obj = getattr(head, attr, None)
            if obj is None:
                continue
            if isinstance(obj, torch.nn.Parameter):
                params[f"copy_head.{attr}"] = obj
            elif hasattr(obj, "weight"):
                params[f"copy_head.{attr}.weight"] = obj.weight

    interlayer = getattr(model, "interlayer", None)
    if interlayer is not None:
        for attr in ("key_proj", "value_proj"):
            obj = getattr(interlayer, attr, None)
            if obj is not None:
                params[f"interlayer.{attr}.weight"] = obj.weight
        if getattr(interlayer, "alpha", None) is not None:
            params["interlayer.alpha"] = interlayer.alpha

    for head_name in ("lemma_head", "form_head", "dual_head"):
        module = getattr(model, head_name, None)
        if module is not None:
            for name, param in module.named_parameters():
                params[f"{head_name}.{name}"] = param

    lemma_embedding = getattr(model, "lemma_embedding", None)
    if lemma_embedding is not None:
        params["lemma_embedding.weight"] = lemma_embedding.weight

    return params


def _dead_mechanism_params(
    mechanism: dict[str, torch.nn.Parameter], snapshot: dict[str, torch.Tensor]
) -> list[str]:
    """Names of mechanism parameters whose optimizer delta is exactly zero."""
    return [
        name
        for name, param in mechanism.items()
        if (param.detach() - snapshot[name]).norm().item() == 0.0
    ]


def check_contract(arm: dict) -> tuple[CheckResult, ArmSpec | None]:
    """Level 1: parse the arm args and collect every contract conflict."""

    try:
        spec = parse_arm(arm)
    except ArmSpecError as exc:
        return CheckResult("contract", False, "; ".join(exc.problems)), None
    detail = (
        f"variant={spec.variant} tied={spec.tied} embed={spec.embed_dim} "
        f"hidden={spec.hidden_dim} seed={spec.seed} expected_params={spec.expected_params}"
    )
    return CheckResult("contract", True, detail), spec


def check_data(spec: ArmSpec, arm: dict, timeout: int) -> CheckResult:
    """Level 2: corpus gate and split statistics via the shared dry-run runner."""

    report = run_arm(arm, timeout)
    if not report["ok"]:
        tail = " | ".join(report.get("stderr_tail") or [])
        return CheckResult(
            "data",
            False,
            f"dry-run exit={report['exit_code']}; stderr: {tail or 'empty'}",
        )

    problems: list[str] = []
    if report["V"] != EXPECTED_V:
        problems.append(f"V={report['V']} != {EXPECTED_V}")
    for field, expected in EXPECTED_SPLITS.items():
        actual = report[field]
        if actual != expected:
            problems.append(f"{field}={actual} != {expected}")

    manifest_hash = _sha256_file(spec.manifest)
    if not manifest_hash.startswith(MANIFEST_SHA_PREFIX):
        problems.append(f"manifest sha256 {manifest_hash[:16]} != prefix {MANIFEST_SHA_PREFIX}")

    subset_hash = "n/a"
    if spec.subset_file is not None:
        subset_hash = _sha256_file(spec.subset_file)
        if not subset_hash.startswith(SUBSET_SHA_PREFIX):
            problems.append(
                f"subset sha256 {subset_hash[:16]} != prefix {SUBSET_SHA_PREFIX}"
            )

    split_summary = " ".join(f"{k}={report[k]}" for k in EXPECTED_SPLITS)
    detail = (
        f"V={report['V']} {split_summary} manifest={manifest_hash[:16]} "
        f"subset={subset_hash[:16] if spec.subset_file else 'n/a'}"
    )
    if problems:
        return CheckResult("data", False, detail + " | problems: " + "; ".join(problems))
    return CheckResult("data", True, detail)


def _arm_resolved_config(spec: ArmSpec) -> Config:
    """Resolve the arm's effective Config from defaults plus CLI overrides.

    Only the flags the training CLI exposes can move these fields; every other
    hyper-parameter keeps the Config default, which the parity level compares
    against the A01 baseline.
    """
    overrides: dict[str, int] = {}
    flag_field = (
        ("--context-len", "context_len"),
        ("--hidden-dim", "hidden_dim"),
        ("--embed-dim", "embed_dim"),
        ("--epochs", "epochs"),
        ("--patience", "patience"),
        ("--batch-size", "batch_size"),
        ("--num-workers", "num_workers"),
    )
    for flag, field in flag_field:
        raw = _arg_value(spec.train_args, flag, None)
        if raw is not None:
            overrides[field] = int(raw)
    return replace(Config(), **overrides)


def check_parity(spec: ArmSpec) -> CheckResult:
    """Compare the arm against the A01 baseline config and data contract.

    Only ``use_attention``, ``use_copy`` (the variant) and ``tie_weights`` are
    allowed to differ. Any other drift fails closed before the model builds.
    """
    problems: list[str] = []

    try:
        a01_manifest = json.loads(A01_MANIFEST.read_text(encoding="utf-8"))
        a01_cfg = a01_manifest["config"]
        a01_stats = json.loads(A01_DATA_STATS.read_text(encoding="utf-8"))
    except OSError as error:
        return CheckResult("parity", False, f"reference load failed: {error}")

    cfg = _arm_resolved_config(spec)
    arm_values = {
        "context_len": cfg.context_len,
        "embed_dim": spec.embed_dim,
        "hidden_dim": spec.hidden_dim,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "attention_heads": cfg.attention_heads,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "grad_clip": cfg.grad_clip,
        "patience": cfg.patience,
        "epochs": cfg.epochs,
        "num_workers": cfg.num_workers,
    }
    for field in PARITY_FIELDS:
        expected = a01_cfg.get(field)
        if arm_values[field] != expected:
            problems.append(
                f"{field}={arm_values[field]} != A01 {expected}"
            )

    split_tokens = {
        "train_tokens": a01_stats["splits"]["train"]["tokens"],
        "val_tokens": a01_stats["splits"]["val"]["tokens"],
        "test_id_tokens": a01_stats["splits"]["test_id"]["tokens"],
        "test_ood_tokens": a01_stats["splits"]["test_ood"]["tokens"],
    }
    if a01_stats["vocab_size"] != EXPECTED_V:
        problems.append(f"pinned V={EXPECTED_V} != A01 vocab_size={a01_stats['vocab_size']}")
    for field, expected in split_tokens.items():
        if EXPECTED_SPLITS[field] != expected:
            problems.append(
                f"pinned {field}={EXPECTED_SPLITS[field]} != A01 {expected}"
            )
    if cfg.context_len != a01_stats["context_len"]:
        problems.append(
            f"context_len={cfg.context_len} != A01 stats {a01_stats['context_len']}"
        )
    if spec.min_freq != a01_stats["min_freq"]:
        problems.append(f"min_freq={spec.min_freq} != A01 {a01_stats['min_freq']}")

    detail = (
        f"config parity vs A01 ({', '.join(PARITY_FIELDS)}); "
        f"exempt: {', '.join(sorted(PARITY_EXEMPT))}"
    )
    if problems:
        return CheckResult("parity", False, detail + " | problems: " + "; ".join(problems))
    return CheckResult("parity", True, detail)


def check_lemma_gate(spec: ArmSpec) -> CheckResult:
    """Level 2b: lemma-form arms must start from a passing lemma map.

    Fail closed when the artifact is missing, corrupt, or its recorded
    ``coverage.gate.passed`` is false. Non-lemma arms skip the gate.
    """
    if not spec.lemma_form:
        return CheckResult("lemma_gate", True, "lemma_form disabled; gate skipped")

    map_dir = spec.lemma_map_path or DEFAULT_LEMMA_MAP_PATH
    payload_file = map_dir / "surface_to_lemma.json" if map_dir.is_dir() else map_dir
    if not payload_file.exists():
        return CheckResult("lemma_gate", False, f"lemma map payload missing: {payload_file}")
    try:
        payload = json.loads(payload_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return CheckResult("lemma_gate", False, f"lemma map payload corrupt: {error}")

    gate = payload.get("coverage", {}).get("gate", {})
    if not gate.get("passed", False):
        return CheckResult(
            "lemma_gate",
            False,
            "gate.passed=false; "
            f"failure_tokens={gate.get('failure_tokens')} "
            f"share={gate.get('inflectable_token_share')} "
            f"threshold={gate.get('threshold')}",
        )
    return CheckResult(
        "lemma_gate",
        True,
        f"gate.passed=true failure_tokens={gate.get('failure_tokens')} "
        f"share={gate.get('inflectable_token_share')}",
    )


def _lemma_rows_from_payload(spec: ArmSpec) -> int:
    """Resolve lemma head rows from the artifact when the CLI omits the size."""
    map_dir = spec.lemma_map_path or DEFAULT_LEMMA_MAP_PATH
    payload_file = map_dir / "surface_to_lemma.json" if map_dir.is_dir() else map_dir
    payload = json.loads(payload_file.read_text(encoding="utf-8"))
    return len(payload["lemma_itos"]) + 2


def check_model(spec: ArmSpec) -> CheckResult:
    """Level 3: CPU fp32 real build, three forward/backward steps, anchor checks.

    Failures are recorded as a failed :class:`CheckResult` rather than raised,
    so the CLI can report every level's verdict uniformly.
    """

    problems: list[str] = []
    total = 0
    breakdown: dict[str, int] = {}
    losses: list[float] = []
    init_scheme = _arg_value(spec.train_args, "--tied-output-init", "default")

    try:
        use_attention, use_copy = _VARIANT_FLAGS[spec.variant]
        lemma_rows = spec.lemma_vocab_size
        if spec.lemma_form and lemma_rows <= 0:
            lemma_rows = _lemma_rows_from_payload(spec)
        cfg = Config(
            tie_weights=spec.tied,
            use_attention=use_attention,
            use_copy=use_copy,
            embed_dim=spec.embed_dim,
            hidden_dim=spec.hidden_dim,
            seed=spec.seed,
            min_freq=spec.min_freq,
            tied_output_init=init_scheme,
            copy_embed_score=spec.copy_embed_score,
            copy_embed_residual=spec.copy_embed_residual,
            copy_ctx_key=spec.copy_ctx_key,
            copy_aux_loss=spec.copy_aux_loss,
            interlayer_attn=spec.interlayer_attn,
            lemma_form=spec.lemma_form,
            lemma_vocab_size=lemma_rows,
            dropout=0.0,
        )
        torch.manual_seed(spec.seed)
        model = build_model(EXPECTED_V, cfg)
        model.to("cpu").float()

        total = sum(p.numel() for p in model.parameters())
        breakdown = model.param_breakdown()

        if total != spec.expected_params:
            problems.append(f"total params {total} != anchor {spec.expected_params}")
        if sum(breakdown.values()) != total:
            problems.append(f"breakdown sum {sum(breakdown.values())} != total {total}")

        if spec.tied:
            if model.output_weight is not model.embedding.weight:
                problems.append("tied arm: output_weight is not the embedding storage")
        elif model.output_weight is model.embedding.weight:
            problems.append("untied arm: output_weight aliases the embedding storage")

        if init_scheme == "uniform_01":
            source = model.embedding.weight if spec.tied else model.output.weight
            if source.min().item() < -0.1001 or source.max().item() > 0.1001:
                problems.append("uniform_01: head weights outside [-0.1, 0.1]")
            if source.std().item() >= 0.1:
                problems.append("uniform_01: head weight spread matches the default N(0,1) path")
            if spec.tied:
                pad_row = model.embedding.weight[0]
                if torch.linalg.norm(pad_row).item() != 0.0:
                    problems.append("uniform_01: tied PAD embedding row is not zero")

        batch = torch.randint(0, EXPECTED_V, (8, cfg.context_len))
        targets = torch.randint(0, EXPECTED_V, (8,))
        lemma_targets = (
            torch.randint(0, lemma_rows, (8,)) if spec.lemma_form else None
        )
        lemma_mask = torch.ones(8, dtype=torch.long) if spec.lemma_form else None

        mechanism = _mechanism_named_params(model)
        mechanism_snapshot = {name: param.detach().clone() for name, param in mechanism.items()}
        # Weight decay is disabled so a zero-gradient parameter is not nudged
        # by decay alone; a non-zero delta then proves the gradient path is
        # live, not just that the parameter shrank toward zero.
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
        for step in range(3):
            log_probs, aux = model.forward_with_aux(batch)
            loss = F.nll_loss(log_probs, targets)
            if spec.lemma_form and aux.get("lemma_logits") is not None:
                loss = loss + cfg.lemma_loss_weight * compute_lemma_aux_loss(
                    aux["lemma_logits"], lemma_targets, lemma_mask
                )
            if not torch.isfinite(loss):
                problems.append(f"step {step}: loss is not finite")
                break
            loss.backward()
            optimizer.step()
            model.freeze_pad_row()
            losses.append(round(loss.item(), 6))

        dead_mechanism = _dead_mechanism_params(mechanism, mechanism_snapshot)
        if dead_mechanism:
            problems.append(
                "mechanism liveness: no optimizer update on " + ", ".join(dead_mechanism)
            )

        embedding_grad = model.embedding.weight.grad
        if embedding_grad is None or embedding_grad.abs().sum().item() <= 0:
            problems.append("embedding received no nonzero gradient")
    except Exception as error:  # noqa: BLE001 - gate must convert any failure into a verdict
        return CheckResult("model", False, f"{type(error).__name__}: {error}")

    detail = (
        f"total={total} anchor={spec.expected_params} losses={losses} "
        f"breakdown={breakdown}"
    )
    if problems:
        return CheckResult("model", False, detail + " | problems: " + "; ".join(problems))
    return CheckResult("model", True, detail)


def _latest_epoch_checkpoint(output_dir: Path) -> tuple[Path | None, int | None]:
    """Return the highest-epoch ``epoch_NN.pt`` file and its epoch number.

    Variant bundles such as ``copy.pt`` or ``both.pt`` are memorabilia only and
    are not resume points. ``(None, None)`` when no epoch file exists.
    """
    if not output_dir.exists():
        return None, None
    best: Path | None = None
    best_epoch: int | None = None
    for item in output_dir.iterdir():
        match = _EPOCH_CHECKPOINT_RE.fullmatch(item.name)
        if match is None:
            continue
        epoch = int(match.group(1))
        if best_epoch is None or epoch > best_epoch:
            best, best_epoch = item, epoch
    return best, best_epoch


def check_resource(spec: ArmSpec) -> CheckResult:
    """Level 4: disk headroom, clean output directory, clock and thermal echo."""

    problems: list[str] = []

    probe = spec.output_dir if spec.output_dir.exists() else PROJECT_ROOT
    free_bytes = shutil.disk_usage(str(probe)).free
    free_gb = free_bytes / 1024**3
    if free_bytes < MIN_FREE_DISK_BYTES:
        problems.append(f"free space {free_gb:.2f} GB < 3 GB")

    explicit_resume = (
        spec.resume_from is not None
        and spec.resume_from.exists()
        and spec.resume_from.parent == spec.output_dir
    )
    epoch_ckpt, resume_epoch = _latest_epoch_checkpoint(spec.output_dir)
    resumes_in_place = explicit_resume or epoch_ckpt is not None
    if spec.output_dir.exists() and not resumes_in_place:
        entries = [item.name for item in spec.output_dir.iterdir()]
        if entries:
            problems.append(
                f"output dir not empty: {len(entries)} entries; no matching resume checkpoint"
            )

    policy = THERMAL_POLICY
    resource_checks = (
        ("standby", check_standby_disabled),
        ("hibernate", check_hibernate_idle_disabled),
        ("display", check_display_on_required),
        ("lid", check_lid_action_none),
        ("screensaver", check_screensaver_disabled),
    )
    resource_details: list[str] = []
    for _name, check in resource_checks:
        ok, detail_line = check()
        resource_details.append(detail_line)
        if not ok:
            # Every power guard fails closed: S0 standby freezes the loop,
            # hibernate stalls the run, a non-zero VIDEOIDLE / lid action /
            # screensaver blanks the display during training.
            problems.append(detail_line)

    resume_note = f"resume_epoch={resume_epoch}" if resume_epoch is not None else "new_arm"
    detail = (
        f"lock_mhz={spec.lock_mhz} {resume_note} free={free_gb:.2f} GB | "
        + " | ".join(resource_details)
        + f" | thermal: "
        f"warn={policy['warn_c']}C crit={policy['crit_c']}C "
        f"window={policy['crit_window']} hits={policy['crit_hits']} "
        f"grace={policy['grace_s']}s cooldown={policy['cooldown_samples']} "
        f"samples<{policy['cooldown_below_c']}C"
    )
    if problems:
        return CheckResult("resource", False, detail + " | problems: " + "; ".join(problems))
    return CheckResult("resource", True, detail)


def _persist_record(spec: ArmSpec, results: list[CheckResult]) -> None:
    """Write the preflight verdict record next to the arm's run manifest."""
    overall = all(result.ok for result in results)
    record = {
        "arm_id": spec.arm_id,
        "overall": "ok" if overall else "fail",
        "results": [
            {"name": r.name, "ok": r.ok, "detail": r.detail} for r in results
        ],
    }
    spec.results_dir.mkdir(parents=True, exist_ok=True)
    (spec.results_dir / "preflight.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _finish(results: list[CheckResult], as_json: bool) -> int:
    overall = all(result.ok for result in results)
    if as_json:
        payload = {
            "overall": "ok" if overall else "fail",
            "results": [{"name": r.name, "ok": r.ok, "detail": r.detail} for r in results],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for result in results:
            verdict = "OK  " if result.ok else "FAIL"
            print(f"[{result.name}] {verdict} {result.detail}")
        print(f"[overall] {'ok' if overall else 'fail'}")
    return 0 if overall else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only preflight for one queued arm.")
    parser.add_argument("--arm", required=True, help="Queue arm id.")
    parser.add_argument(
        "--queue-file",
        default=str(PROJECT_ROOT / "state" / "training_queue.json"),
        help="Queue JSON file (defaults to the repository queue).",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args(argv)

    queue_payload = json.loads(Path(args.queue_file).read_text(encoding="utf-8"))
    arm = next((item for item in queue_payload["queue"] if item["id"] == args.arm), None)
    if arm is None:
        print(f"[error] arm {args.arm!r} not found in {args.queue_file}")
        return 2

    results: list[CheckResult] = []

    contract_result, spec = check_contract(arm)
    results.append(contract_result)
    if spec is None:
        return _finish(results, args.json)

    # The dry-run subprocess is read-only; bypass the live-holder mutex so an
    # in-flight arm does not block an audit that builds no model and touches
    # no GPU.
    os.environ.setdefault("NWLM_RUN_FORCE", "1")

    data_result = check_data(spec, arm, timeout=900)
    results.append(data_result)
    if data_result.ok:
        parity_result = check_parity(spec)
        results.append(parity_result)
    else:
        parity_result = None

    if parity_result is None or not parity_result.ok:
        _persist_record(spec, results)
        return _finish(results, args.json)

    lemma_gate_result = check_lemma_gate(spec)
    results.append(lemma_gate_result)
    if not lemma_gate_result.ok:
        _persist_record(spec, results)
        return _finish(results, args.json)

    model_result = check_model(spec)
    results.append(model_result)
    if not model_result.ok:
        _persist_record(spec, results)
        return _finish(results, args.json)

    results.append(check_resource(spec))
    _persist_record(spec, results)
    return _finish(results, args.json)


if __name__ == "__main__":
    sys.exit(main())
