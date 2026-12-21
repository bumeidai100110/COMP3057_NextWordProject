"""Golden baseline freeze / verify for behavior-preserving refactors.

Before any structural refactor, this tool freezes reproducible signals for every
shipped variant (basic / attn / copy / both):

1. A 50-step per-step loss sequence on a synthetic fixed-order batch stream.
2. The forward log-probability tensor of a fixed synthetic input on a fresh model.
3. The forward log-probability tensor of the same fixed input through every
   retained historical checkpoint that loads as an ``nwlm`` model.

``freeze`` writes the tensors and a metadata record under
``code/tests/golden/``. ``verify`` recomputes the same signals with the current
code and reports the maximum absolute deviation against the frozen tensors.

Usage::

    python code/tools/golden_baseline.py freeze
    python code/tools/golden_baseline.py verify

No training epoch is run; the synthetic sequence and the checkpoint forwards
run on CPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch  # noqa: E402
from nwlm.config import Config  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import set_seed  # noqa: E402

GOLDEN_DIR = CODE_ROOT / "tests" / "golden"
META_FILE = GOLDEN_DIR / "meta.json"
INPUT_FILE = GOLDEN_DIR / "fixed_input.pt"

# Existing shipped variants. Flags mirror ``training.apply_variant``.
VARIANT_FLAGS: dict[str, tuple[bool, bool]] = {
    "basic": (False, False),
    "attn": (True, False),
    "copy": (False, True),
    "both": (True, True),
}

CHECKPOINTS: dict[str, Path] = {
    "baseline_untied_both": REPO_ROOT
    / "runs"
    / "2026-11-28-b3-20books-retry6"
    / "checkpoints"
    / "both.pt",
    "a1_tied_both": REPO_ROOT / "runs" / "2026-12-02-arch-a1-tie" / "checkpoints" / "both.pt",
    "m2_basic": REPO_ROOT / "runs" / "2026-11-26-morph" / "checkpoints" / "m2.pt",
}

SYNTH_VOCAB = 16
SYNTH_HIDDEN = 8
SYNTH_EMBED = 8
SYNTH_LAYERS = 2
BATCH = 4
CONTEXT = 6
STEPS = 50
FIXED_SEED = 42
FIXED_BATCHES = 8


def _git_head() -> tuple[str, bool]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        head = result.stdout.strip() if result.returncode == 0 else "unknown"
        dirty_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        dirty = bool(dirty_result.stdout.strip()) if dirty_result.returncode == 0 else True
        return head, dirty
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", True


def _synthetic_cfg(variant: str) -> Config:
    use_attention, use_copy = VARIANT_FLAGS[variant]
    return Config(
        use_attention=use_attention,
        use_copy=use_copy,
        embed_dim=SYNTH_EMBED,
        hidden_dim=SYNTH_HIDDEN,
        num_layers=SYNTH_LAYERS,
        dropout=0.0,
        batch_size=BATCH,
        context_len=CONTEXT,
        seed=FIXED_SEED,
        num_workers=0,
        attention_heads=2,
    )


def _fixed_input(vocab_size: int, base: torch.Tensor) -> torch.Tensor:
    return base.clone() % vocab_size


def _synthetic_batches(vocab_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic pre-built batches; iteration order is fixed, no shuffle."""
    generator = torch.Generator().manual_seed(FIXED_SEED)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(FIXED_BATCHES):
        context = torch.randint(0, vocab_size, (BATCH, CONTEXT), generator=generator)
        target = torch.randint(0, vocab_size, (BATCH,), generator=generator)
        batches.append((context, target))
    return batches


def _loss_sequence(cfg: Config) -> list[float]:
    set_seed(FIXED_SEED)
    model = build_model(SYNTH_VOCAB, cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batches = _synthetic_batches(SYNTH_VOCAB)
    losses: list[float] = []
    for step in range(STEPS):
        context, target = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        log_probs = model(context)
        loss = torch.nn.functional.nll_loss(log_probs, target)
        loss.backward()
        optimizer.step()
        model.freeze_pad_row()
        losses.append(float(loss.detach()))
    return losses


def _forward(cfg: Config) -> torch.Tensor:
    set_seed(FIXED_SEED)
    model = build_model(SYNTH_VOCAB, cfg)
    model.eval()
    base = torch.arange(BATCH * CONTEXT).reshape(BATCH, CONTEXT) % SYNTH_VOCAB
    with torch.no_grad():
        log_probs, _ = model.forward_with_aux(base)
    return log_probs.detach().cpu()


def _load_checkpoint(
    tag: str, path: Path, base: torch.Tensor
) -> tuple[torch.Tensor, dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved_cfg = Config.from_dict(payload["config"])
    vocab_size = len(payload["vocab_stoi"])
    model = build_model(vocab_size, saved_cfg)
    missing, unexpected = model.load_state_dict(payload["model_state_dict"], strict=False)
    model.eval()
    inputs = _fixed_input(vocab_size, base)
    with torch.no_grad():
        log_probs, _ = model.forward_with_aux(inputs)
    record: dict[str, object] = {
        "missing": sorted(missing),
        "unexpected": sorted(unexpected),
        "vocab_size": vocab_size,
    }
    return log_probs.detach().cpu(), record


def _toolchain() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "unknown",
        "cudnn": str(torch.backends.cudnn.version()),
        "cuda_available": str(torch.cuda.is_available()),
    }


def freeze() -> int:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    head, dirty = _git_head()

    variant_losses: dict[str, list[float]] = {}
    variant_forwards: dict[str, torch.Tensor] = {}
    for variant in VARIANT_FLAGS:
        cfg = _synthetic_cfg(variant)
        variant_losses[variant] = _loss_sequence(cfg)
        variant_forwards[variant] = _forward(cfg)

    base = torch.arange(BATCH * CONTEXT).reshape(BATCH, CONTEXT) % SYNTH_VOCAB
    torch.save(base, INPUT_FILE)

    for variant, losses in variant_losses.items():
        (GOLDEN_DIR / f"loss_{variant}.f32").write_bytes(
            torch.tensor(losses, dtype=torch.float32).numpy().tobytes()
        )
    for variant, forward in variant_forwards.items():
        (GOLDEN_DIR / f"forward_{variant}.f32").write_bytes(
            forward.numpy().astype("float32").tobytes()
        )

    checkpoint_forwards: dict[str, torch.Tensor] = {}
    checkpoint_records: dict[str, dict[str, object]] = {}
    for tag, path in CHECKPOINTS.items():
        if not path.exists():
            checkpoint_records[tag] = {"status": "missing", "path": str(path)}
            continue
        forward, record = _load_checkpoint(tag, path, base)
        checkpoint_forwards[tag] = forward
        checkpoint_records[tag] = {"status": "loaded", **record}
        (GOLDEN_DIR / f"checkpoint_{tag}.f32").write_bytes(
            forward.numpy().astype("float32").tobytes()
        )

    meta = {
        "git_head": head,
        "dirty": dirty,
        "toolchain": _toolchain(),
        "fixed_seed": FIXED_SEED,
        "steps": STEPS,
        "variants": list(VARIANT_FLAGS),
        "synthetic": {
            "vocab": SYNTH_VOCAB,
            "hidden": SYNTH_HIDDEN,
            "embed": SYNTH_EMBED,
            "layers": SYNTH_LAYERS,
            "batch": BATCH,
            "context": CONTEXT,
        },
        "checkpoints": {
            tag: {"path": str(path), **checkpoint_records.get(tag, {})}
            for tag, path in CHECKPOINTS.items()
        },
    }
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[freeze] wrote {len(variant_losses)} variant loss/forward signals and "
        f"{len(checkpoint_forwards)} checkpoint forwards to {GOLDEN_DIR}"
    )
    return 0


def _load_frozen_tensor(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    raw = path.read_bytes()
    return torch.frombuffer(raw, dtype=torch.float32).clone().reshape(shape)


def _max_abs(recomputed: torch.Tensor, frozen: torch.Tensor) -> float:
    if recomputed.shape != frozen.shape:
        raise ValueError(
            f"shape mismatch: recomputed {tuple(recomputed.shape)} vs frozen {tuple(frozen.shape)}"
        )
    return float((recomputed - frozen).abs().max().item())


def verify() -> int:
    if not META_FILE.exists():
        print("[verify] no golden meta file; run `freeze` first.", file=sys.stderr)
        return 2
    json.loads(META_FILE.read_text(encoding="utf-8"))

    failures: list[str] = []
    reports: list[dict[str, object]] = []

    for variant in VARIANT_FLAGS:
        cfg = _synthetic_cfg(variant)
        losses_now = _loss_sequence(cfg)
        frozen_losses = (
            _load_frozen_tensor(GOLDEN_DIR / f"loss_{variant}.f32", (STEPS,)).numpy().tolist()
        )
        loss_diff = max(abs(a - b) for a, b in zip(losses_now, frozen_losses, strict=True))
        reports.append({"signal": f"loss_{variant}", "max_abs": loss_diff})
        if loss_diff > 0.0:
            failures.append(f"loss_{variant} max abs {loss_diff:.6e}")

        forward_now = _forward(cfg)
        frozen_forward = _load_frozen_tensor(
            GOLDEN_DIR / f"forward_{variant}.f32", tuple(forward_now.shape)
        )
        forward_diff = _max_abs(forward_now, frozen_forward)
        reports.append({"signal": f"forward_{variant}", "max_abs": forward_diff})
        if forward_diff > 0.0:
            failures.append(f"forward_{variant} max abs {forward_diff:.6e}")

    base = torch.load(INPUT_FILE, map_location="cpu", weights_only=False)
    for tag, path in CHECKPOINTS.items():
        frozen_path = GOLDEN_DIR / f"checkpoint_{tag}.f32"
        if not path.exists() or not frozen_path.exists():
            reports.append(
                {"signal": f"checkpoint_{tag}", "max_abs": None, "note": "missing in freeze"}
            )
            continue
        forward_now, record = _load_checkpoint(tag, path, base)
        frozen = _load_frozen_tensor(frozen_path, tuple(forward_now.shape))
        diff = _max_abs(forward_now, frozen)
        reports.append(
            {
                "signal": f"checkpoint_{tag}",
                "max_abs": diff,
                "missing": record["missing"],
                "unexpected": record["unexpected"],
            }
        )
        if diff > 0.0:
            failures.append(f"checkpoint_{tag} max abs {diff:.6e}")

    print(json.dumps({"reports": reports, "failures": failures}, indent=2))
    if failures:
        print(f"[verify] FAIL: {len(failures)} signal(s) drifted.", file=sys.stderr)
        return 1
    print("[verify] PASS: all golden signals match (max abs 0.0e+00).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden baseline freeze / verify.")
    parser.add_argument("command", choices=["freeze", "verify"])
    args = parser.parse_args()
    if args.command == "freeze":
        return freeze()
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
