"""Single source of truth for one training arm's resolved specification.

``parse_arm`` is the only entry that reads the flat CLI arg list recorded in
the queue file. Every other component - preflight checks, run manifests,
launchers - consumes the frozen :class:`ArmSpec` instead of re-parsing strings,
so a flag conflict or a stale path is detected once, here, rather than
rediscovered independently by each consumer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nwlm.errors import ConfigError

# code/nwlm/arm_spec.py -> parents[2] == repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

VARIANTS = ("basic", "attn", "copy", "both", "all")
TIED_OUTPUT_INITS = ("default", "uniform_01")

# Flags that consume the following token as their value. Every other known
# flag is a store_true switch; an unknown dash token is recorded but never
# consumes the next token.
_VALUE_FLAGS = {
    "--variant",
    "--seed",
    "--embed-dim",
    "--hidden-dim",
    "--min-freq",
    "--subset-file",
    "--corpus-manifest",
    "--vocab-file",
    "--output-dir",
    "--results-dir",
    "--resume",
    "--tied-output-init",
    "--epochs",
    "--patience",
    "--batch-size",
    "--context-len",
    "--num-workers",
    "--early-stop-metric",
    "--attention-view",
    "--data-dir",
    "--attn-gate-l2",
    "--extra-train-ids",
    "--extra-data-dir",
    "--weight-drop",
    "--embedding-dropout",
    "--variational-dropout",
    "--ar-weight",
    "--tar-weight",
    "--copy-aux-loss",
    "--lemma-vocab-size",
    "--lemma-loss-weight",
    "--lemma-map-path",
}

# Store_true switches recognised by the contract parser. These consume no
# following token; an unlisted dash token is still recorded but never consumes
# the next argument.
_BOOL_FLAGS = {
    "--copy-embed-score",
    "--copy-embed-residual",
    "--copy-ctx-key",
    "--lemma-form",
}

# Flags recorded in the queue dict outside the flat arg list.
_DEFAULT_LOCK_MHZ = 1900


class ArmSpecError(ConfigError):
    """Arm args could not be resolved into a consistent :class:`ArmSpec`.

    ``problems`` lists every independent failure. The launcher fixes the whole
    arm in one pass instead of one rejection per round trip.
    """

    def __init__(self, problems: list[str]):
        self.problems: list[str] = list(problems)
        super().__init__("; ".join(self.problems))


#: Expected total trainable parameters per frozen architecture.
#: Key: ``(tied, width)`` where ``width`` is the resolved embedding width -
#: ``hidden_dim`` for a tied arm (tying aligns the embedding to the hidden
#: width), ``embed_dim`` for an untied arm. Counts were reconciled against the
#: shipped checkpoints and the v2 frozen vocabulary V=28,181.
ANCHORS: dict[tuple[bool, int], int] = {
    (True, 256): 9_479_190,
    (False, 256): 16_693_526,
    (False, 128): 12_659_734,
}

#: D2 residual copy arm anchor (tied @256): baseline 9,479,190 plus the
#: bias-free 256x256 query matrix (65,536), the log_tau scalar and the alpha
#: scalar. Mechanism arms normally declare this total per arm through
#: ``expected_params``; the constant documents the reconciled count.
RESIDUAL_EMBED_ANCHOR = 9_544_728

#: A11 contextual-key copy arm anchor (tied @256): D2 anchor 9,544,728 plus
#: the bias-free low-rank pair 256x32 down-projection and 32x256 up-projection
#: (16,384 parameters).
CTX_KEY_ANCHOR = 9_561_112

#: Mechanism identifiers recorded alongside each arm in the state registry.
MECHANISM_BASE = "base"
MECHANISM_COPY_EMBED = "copyembed"
MECHANISM_COPY_RESID = "copyresid"
MECHANISM_CTX_KEY = "copyctx"
MECHANISM_COPY_AUX = "copyaux"
MECHANISM_LEMMAFORM = "lemmaform"


def _mechanism(
    score: bool, residual: bool, ctx_key: bool, aux: float, lemma_form: bool = False
) -> str:
    """Registry mechanism label for the resolved copy switches."""

    if lemma_form:
        return MECHANISM_LEMMAFORM
    if aux > 0.0:
        return MECHANISM_COPY_AUX
    if ctx_key:
        return MECHANISM_CTX_KEY
    if residual:
        return MECHANISM_COPY_RESID
    if score:
        return MECHANISM_COPY_EMBED
    return MECHANISM_BASE


@dataclass(frozen=True)
class ArmSpec:
    """Resolved, validated view of one queue arm."""

    arm_id: str
    train_args: list[str]
    variant: str
    tied: bool
    embed_dim: int
    hidden_dim: int
    seed: int
    min_freq: int
    vocab_file: Path
    manifest: Path
    subset_file: Path | None
    output_dir: Path
    results_dir: Path
    resume_from: Path | None
    lock_mhz: int
    expected_params: int
    copy_embed_score: bool
    copy_embed_residual: bool
    copy_ctx_key: bool
    copy_aux_loss: float
    interlayer_attn: bool
    lemma_form: bool
    lemma_vocab_size: int
    lemma_loss_weight: float
    lemma_map_path: Path | None

    @property
    def mechanism(self) -> str:
        return _mechanism(
            self.copy_embed_score,
            self.copy_embed_residual,
            self.copy_ctx_key,
            self.copy_aux_loss,
            self.lemma_form,
        )


def _resolve(raw: str) -> Path:
    """Resolve a CLI path against the repository root when it is relative."""

    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_int(
    occurrences: dict[str, list[str]], flag: str, default: int, problems: list[str]
) -> int:
    values = occurrences.get(flag)
    if not values:
        return default
    try:
        return int(values[0])
    except ValueError:
        problems.append(f"{flag} expects an integer, got {values[0]!r}")
        return default


def _read_float(
    occurrences: dict[str, list[str]], flag: str, default: float, problems: list[str]
) -> float:
    values = occurrences.get(flag)
    if not values:
        return default
    try:
        return float(values[0])
    except ValueError:
        problems.append(f"{flag} expects a number, got {values[0]!r}")
        return default


def _read_str(occurrences: dict[str, list[str]], flag: str, default: str | None) -> str | None:
    values = occurrences.get(flag)
    return values[0] if values else default


def parse_arm(arm: dict) -> ArmSpec:
    """Parse and validate one queue arm dict into an :class:`ArmSpec`.

    Raises :class:`ArmSpecError` collecting every detected conflict, unknown
    flag, missing required path or unresumable checkpoint.
    """

    problems: list[str] = []
    arm_id = str(arm.get("id", "?"))
    raw_args = arm.get("args")
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ArmSpecError([f"arm {arm_id!r}: args must be a list of strings"])

    occurrences: dict[str, list[str]] = {}
    order: list[str] = []
    index = 0
    while index < len(raw_args):
        token = raw_args[index]
        if not token.startswith("--"):
            problems.append(f"arm {arm_id!r}: unexpected token {token!r} at position {index}")
            index += 1
            continue
        flag = token
        if flag in _VALUE_FLAGS:
            if index + 1 >= len(raw_args):
                problems.append(f"arm {arm_id!r}: flag {flag} is missing its value")
                index += 1
                continue
            occurrences.setdefault(flag, []).append(raw_args[index + 1])
            if flag not in order:
                order.append(flag)
            index += 2
        else:
            occurrences.setdefault(flag, []).append("true")
            if flag not in order:
                order.append(flag)
            index += 1

    # A value flag repeated with a different value is a conflicting spec; a
    # repeated identical value is idempotent and accepted.
    for flag, values in occurrences.items():
        if flag in _VALUE_FLAGS and len(values) > 1 and len(set(values)) > 1:
            problems.append(
                f"arm {arm_id!r}: flag {flag} appears with conflicting values {values}"
            )

    variant = occurrences.get("--variant", ["all"])[0]
    if variant not in VARIANTS:
        problems.append(f"arm {arm_id!r}: unknown variant {variant!r}; expected one of {VARIANTS}")

    tied = "--tie-weights" in occurrences
    copy_embed_score = "--copy-embed-score" in occurrences
    copy_embed_residual = "--copy-embed-residual" in occurrences
    copy_ctx_key = "--copy-ctx-key" in occurrences
    interlayer_attn = "--interlayer-attn" in occurrences
    lemma_form = "--lemma-form" in occurrences
    lemma_vocab_size = _read_int(occurrences, "--lemma-vocab-size", 0, problems)
    lemma_loss_weight = _read_float(occurrences, "--lemma-loss-weight", 0.5, problems)
    lemma_map_raw = _read_str(occurrences, "--lemma-map-path", None)
    lemma_map_path = _resolve(lemma_map_raw) if lemma_map_raw else None
    if lemma_form and not tied:
        problems.append("--lemma-form requires --tie-weights")
    if lemma_loss_weight < 0.0:
        problems.append(f"--lemma-loss-weight={lemma_loss_weight} must be >= 0")
    if not lemma_form and lemma_vocab_size != 0:
        problems.append("--lemma-vocab-size is only meaningful with --lemma-form")
    # The three copy-score switches cannot coexist: one replaces the MLP copy
    # score, one adds an embedding residual on top of it, one adds a low-rank
    # contextual key term.
    copy_active = [
        flag
        for flag, on in (
            ("--copy-embed-score", copy_embed_score),
            ("--copy-embed-residual", copy_embed_residual),
            ("--copy-ctx-key", copy_ctx_key),
        )
        if on
    ]
    if len(copy_active) > 1:
        problems.append(f"{' and '.join(copy_active)} are mutually exclusive")
    # All three read keys from the shared matrix; an untied arm carrying any
    # one is a contract conflict before the model is built.
    if copy_embed_score and not tied:
        problems.append("--copy-embed-score requires --tie-weights")
    if copy_embed_residual and not tied:
        problems.append("--copy-embed-residual requires --tie-weights")
    if copy_ctx_key and not tied:
        problems.append("--copy-ctx-key requires --tie-weights")
    copy_aux_loss = _read_float(occurrences, "--copy-aux-loss", 0.0, problems)
    if copy_aux_loss < 0.0:
        problems.append(f"--copy-aux-loss={copy_aux_loss} must be >= 0")
    # A12 is A11 plus the auxiliary loss: the aux term may only ride on the
    # ctx-key copy head, never on a plain or residual head.
    if copy_aux_loss > 0.0 and not copy_ctx_key:
        problems.append("--copy-aux-loss > 0 requires --copy-ctx-key")
    raw_embed_dim = _read_int(occurrences, "--embed-dim", 128, problems)
    hidden_dim = _read_int(occurrences, "--hidden-dim", 256, problems)
    seed = _read_int(occurrences, "--seed", 42, problems)
    min_freq = _read_int(occurrences, "--min-freq", 3, problems)

    tied_output_init = occurrences.get("--tied-output-init", ["default"])[0]
    if tied_output_init not in TIED_OUTPUT_INITS:
        problems.append(
            f"arm {arm_id!r}: unknown tied-output-init {tied_output_init!r}; "
            f"expected one of {TIED_OUTPUT_INITS}"
        )

    required_paths = {
        "--vocab-file": "vocab_file",
        "--corpus-manifest": "manifest",
        "--output-dir": "output_dir",
        "--results-dir": "results_dir",
    }
    resolved: dict[str, Path] = {}
    for flag, field in required_paths.items():
        values = occurrences.get(flag)
        if not values:
            problems.append(f"arm {arm_id!r}: required flag {flag} is missing")
        else:
            resolved[field] = _resolve(values[0])

    subset_values = occurrences.get("--subset-file")
    subset_file = _resolve(subset_values[0]) if subset_values else None

    resume_values = occurrences.get("--resume")
    resume_from = _resolve(resume_values[0]) if resume_values else None
    if resume_from is not None and not resume_from.exists():
        problems.append(f"arm {arm_id!r}: --resume points to a missing file: {resume_from}")

    # Under tying the resolved embedding width is aligned to hidden_dim; an
    # omitted --embed-dim takes the hidden width, so a raw embed/hidden mismatch
    # is a recording note, not a launch conflict.

    if resume_from is not None and variant == "all":
        problems.append(f"arm {arm_id!r}: --resume requires an explicit --variant, not 'all'")

    # A tied arm resolves its embedding width to the hidden width; the raw
    # embed override is ignored under tying.
    embed_dim = hidden_dim if tied else raw_embed_dim
    anchor_key = (tied, embed_dim)
    # Mechanism arms change the parameter count without changing (tied, width),
    # so they declare their own anchor; the width table stays the fallback.
    # A11 changes the parameter count without changing (tied, width), so its
    # own anchor is the default when the arm omits the declared total; the
    # width table stays the fallback for plain mechanism-free arms. A12 adds
    # only a loss term, so it reuses the A11 anchor unchanged.
    mechanism_anchor = CTX_KEY_ANCHOR if copy_ctx_key else None
    declared_anchor = arm.get("expected_params")
    if lemma_form and declared_anchor is None:
        problems.append(
            f"arm {arm_id!r}: lemma-form arm must declare expected_params; "
            "the anchor depends on the lemma head row count."
        )
    if declared_anchor is not None:
        try:
            expected_params = int(declared_anchor)
        except (TypeError, ValueError):
            problems.append(
                f"arm {arm_id!r}: expected_params is not an integer: {declared_anchor!r}"
            )
            expected_params = mechanism_anchor or ANCHORS.get(anchor_key)
    else:
        expected_params = mechanism_anchor or (None if lemma_form else ANCHORS.get(anchor_key))
    if expected_params is None:
        problems.append(
            f"arm {arm_id!r}: no parameter anchor for (tied={tied}, width={embed_dim}); "
            f"known anchors: {sorted(ANCHORS)}"
        )

    lock_mhz_raw = arm.get("lock_mhz", _DEFAULT_LOCK_MHZ)
    try:
        lock_mhz = int(lock_mhz_raw)
    except (TypeError, ValueError):
        problems.append(f"arm {arm_id!r}: lock_mhz is not an integer: {lock_mhz_raw!r}")
        lock_mhz = _DEFAULT_LOCK_MHZ

    if problems:
        raise ArmSpecError(problems)

    canonical_args: list[str] = []
    for flag in order:
        canonical_args.append(flag)
        if flag in _VALUE_FLAGS:
            canonical_args.append(occurrences[flag][0])
    if resume_from is not None:
        # Normalize the resume entry to its absolute canonical form.
        canonical_args = [
            str(resume_from) if arg == resume_values[0] else arg for arg in canonical_args
        ]

    return ArmSpec(
        arm_id=arm_id,
        train_args=canonical_args,
        variant=variant,
        tied=tied,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        seed=seed,
        min_freq=min_freq,
        vocab_file=resolved["vocab_file"],
        manifest=resolved["manifest"],
        subset_file=subset_file,
        output_dir=resolved["output_dir"],
        results_dir=resolved["results_dir"],
        resume_from=resume_from,
        lock_mhz=lock_mhz,
        expected_params=expected_params,
        copy_embed_score=copy_embed_score,
        copy_embed_residual=copy_embed_residual,
        copy_ctx_key=copy_ctx_key,
        copy_aux_loss=copy_aux_loss,
        interlayer_attn=interlayer_attn,
        lemma_form=lemma_form,
        lemma_vocab_size=lemma_vocab_size,
        lemma_loss_weight=lemma_loss_weight,
        lemma_map_path=lemma_map_path,
    )


def describe(spec: ArmSpec) -> dict:
    """JSON-safe echo of the resolved spec for logs and contract records."""

    return {
        "arm_id": spec.arm_id,
        "train_args": list(spec.train_args),
        "variant": spec.variant,
        "tied": spec.tied,
        "embed_dim": spec.embed_dim,
        "hidden_dim": spec.hidden_dim,
        "seed": spec.seed,
        "min_freq": spec.min_freq,
        "vocab_file": str(spec.vocab_file),
        "manifest": str(spec.manifest),
        "subset_file": str(spec.subset_file) if spec.subset_file else None,
        "output_dir": str(spec.output_dir),
        "results_dir": str(spec.results_dir),
        "resume_from": str(spec.resume_from) if spec.resume_from else None,
        "lock_mhz": spec.lock_mhz,
        "expected_params": spec.expected_params,
        "copy_embed_score": spec.copy_embed_score,
        "copy_embed_residual": spec.copy_embed_residual,
        "copy_ctx_key": spec.copy_ctx_key,
        "copy_aux_loss": spec.copy_aux_loss,
        "mechanism": spec.mechanism,
        "interlayer_attn": spec.interlayer_attn,
        "lemma_form": spec.lemma_form,
        "lemma_vocab_size": spec.lemma_vocab_size,
        "lemma_loss_weight": spec.lemma_loss_weight,
        "lemma_map_path": str(spec.lemma_map_path) if spec.lemma_map_path else None,
    }
