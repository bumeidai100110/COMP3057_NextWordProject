"""CLI: train the M2 dual-head model and the M1 word-family control (stage 3).

Protocol matches the Stage-1 basic run: AdamW, ``weight_decay=1e-4``, gradient
clipping at 5.0, dropout 0.3, seed 42, early stopping on the word-target
surface validation loss. The next-word task definition itself is unchanged;
M2 adds lemma and form auxiliary heads, M1 adds an L2 family pull-together
penalty.

Usage (absolute project interpreter; the PATH ``python`` has no torch)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' train_morph.py --variant m2
  & 'D:\\Anything\\python\\python.exe' train_morph.py --variant m1

The M1 family beta is selected on the validation split only: a short calibration
runs a small candidate grid on training slices and picks the lowest validation
word loss. The Test-ID / Test-OOD splits are never touched for hyper-parameter
selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, CANONICAL_RUN, Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    NextWordDataset,
    make_loader,
    prepare_data,
    punctuation_ids,
)
from nwlm.morph_model import (  # noqa: E402
    FORM_INDEX,
    LEMMA_ROW_OFFSET,
    DualHeadLM,
    FamilyRegularizedLM,
    lambda_at_epoch,
    load_morph_tables,
    warm_start_from_basic,
)
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import (  # noqa: E402
    count_parameters,
    ensure_dir,
    get_device,
    save_json,
    set_seed,
)

DEFAULT_MORPH_DIR = _CODE_DIR.parent / "runs" / "2026-11-26-morph"
DEFAULT_DATA_DIR = DEFAULT_MORPH_DIR / "data"
DEFAULT_CHECKPOINT_DIR = DEFAULT_MORPH_DIR / "checkpoints"
DEFAULT_RESULTS_DIR = DEFAULT_MORPH_DIR / "results"
DEFAULT_WARM_START = CANONICAL_RUN / "checkpoints" / "basic.pt"

TABLE_FILES = (
    "lemma_vocab.json",
    "surface_map.json",
    "form_table.json",
    "morph_stats.json",
    "oov_analysis.json",
)

M1_BETA_CANDIDATES = (0.0, 1e-3, 1e-2)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over masked samples; returns zero when the mask is empty."""
    if not bool(mask.any()):
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    return F.cross_entropy(logits[mask], target[mask])


def _warm_start_flat(model: FamilyRegularizedLM, ckpt_path: Path) -> dict:
    """Copy matching backbone / surface rows from the basic checkpoint into M1.

    Returns the same provenance shape as the M2 warm-start helper; M1 has no
    lemma rows to initialise, so ``lemma_rows_initialized`` is 0.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    basic_state = checkpoint["model_state_dict"]
    model_state = model.state_dict()
    loaded_keys: list[str] = []
    unexpected_keys: list[str] = []
    for key, tensor in basic_state.items():
        if key in model_state and model_state[key].shape == tensor.shape:
            with torch.no_grad():
                model_state[key].copy_(tensor)
            loaded_keys.append(key)
        else:
            unexpected_keys.append(key)
    missing_keys = [key for key in model_state if key not in basic_state]
    return {
        "source": str(ckpt_path),
        "loaded_keys": loaded_keys,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "lemma_rows_initialized": 0,
        "fallback_used": 0,
        "fallback_lemmas": [],
    }


def _build_index_arrays(vocab_size: int, tables) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-surface lemma-id and form-index lookup arrays with -1 default."""
    lemma_target = torch.full((vocab_size,), -1, dtype=torch.long)
    form_target = torch.full((vocab_size,), -1, dtype=torch.long)
    for surface_id, (_lemma_id, form) in tables.surface_to_lemma_form.items():
        if surface_id >= vocab_size:
            # Defensive: the frozen tables were built against the full
            # Stage-1 vocabulary; truncated smoke vocabularies skip these ids.
            continue
        lemma_target[surface_id] = _lemma_id
        form_target[surface_id] = FORM_INDEX[form]
    return lemma_target, form_target


def _run_epoch(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    tables,
    lemma_target_arr: torch.Tensor,
    form_target_arr: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    cfg: Config,
    variant: str,
    lam: float,
    family_beta: float,
    mapped_tensor: torch.Tensor,
    punct_tensor: torch.Tensor | None,
    train: bool,
) -> dict:
    """Run one epoch over a loader, returning averaged loss components.

    Args:
        model: Model under training or evaluation.
        loader: DataLoader yielding ``(context, target)`` batches.
        device: Torch device.
        tables: Validated morphology tables.
        lemma_target_arr: Per-surface lemma-id lookup array.
        form_target_arr: Per-surface form-index lookup array.
        optimizer: Optimizer; ``None`` disables the backward/step path.
        cfg: Resolved configuration.
        variant: ``"m1"`` or ``"m2"``.
        lam: Current epoch form-loss weight.
        family_beta: M1 family penalty coefficient.
        mapped_tensor: Tensor of surface ids that appear in the lemma table.
        punct_tensor: Tensor of punctuation ids for the word-only subset.
        train: When True, run the training step path; otherwise eval mode.

    Returns:
        Dictionary of averaged scalar components for the epoch.
    """
    model.train(train)
    totals: dict[str, float] = {
        "surface_nll": 0.0,
        "lemma_nll": 0.0,
        "form_ce": 0.0,
        "family_penalty": 0.0,
        "surface_top1": 0.0,
        "lemma_top1": 0.0,
        "form_accuracy": 0.0,
    }
    samples = 0
    mapped_samples = 0
    word_samples = 0
    word_loss_sum = 0.0

    for context, target in loader:
        context = context.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        if variant == "m2":
            teacher_lemma = lemma_target_arr[target].clamp(min=0)
            surface_logits, lemma_logits, form_logits = model(
                context, lemma_ids=teacher_lemma
            )
            log_probs = F.log_softmax(surface_logits, dim=-1)
            surface_nll = F.nll_loss(log_probs, target)

            mapped = torch.isin(target, mapped_tensor)
            lemma_target_batch = lemma_target_arr[target] + LEMMA_ROW_OFFSET
            lemma_nll = _masked_ce(lemma_logits, lemma_target_batch, mapped)
            form_ce = _masked_ce(form_logits, form_target_arr[target], mapped)
            loss = surface_nll + lemma_nll + lam * form_ce
            family_penalty = torch.zeros((), device=device)
        else:
            log_probs = model(context)
            surface_nll = F.nll_loss(log_probs, target)
            family_penalty = model.family_penalty()
            loss = surface_nll + family_beta * family_penalty
            lemma_nll = torch.zeros((), device=device)
            form_ce = torch.zeros((), device=device)
            mapped = torch.isin(target, mapped_tensor)

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        batch_size = target.size(0)
        totals["surface_nll"] += surface_nll.item() * batch_size
        totals["lemma_nll"] += float(lemma_nll) * batch_size
        totals["form_ce"] += float(form_ce) * batch_size
        totals["family_penalty"] += float(family_penalty) * batch_size

        with torch.no_grad():
            surface_pred = log_probs.argmax(dim=-1)
            totals["surface_top1"] += int((surface_pred == target).sum().item())

            if variant == "m2" and bool(mapped.any()):
                lemma_pred = lemma_logits.argmax(dim=-1)  # type: ignore[name-defined]
                form_pred = form_logits.argmax(dim=-1)  # type: ignore[name-defined]
                totals["lemma_top1"] += int(
                    (lemma_pred[mapped] == lemma_target_batch[mapped]).sum().item()
                )
                totals["form_accuracy"] += int(
                    (form_pred[mapped] == form_target_arr[target][mapped]).sum().item()
                )
                mapped_samples += int(mapped.sum().item())

            if punct_tensor is not None:
                is_word = ~torch.isin(target, punct_tensor)
                if bool(is_word.any()):
                    word_loss_sum += F.nll_loss(
                        log_probs[is_word], target[is_word]
                    ).item() * int(is_word.sum().item())
                    word_samples += int(is_word.sum().item())
            else:
                word_samples += batch_size

        samples += batch_size

    return {
        "surface_nll": totals["surface_nll"] / max(samples, 1),
        "lemma_nll": totals["lemma_nll"] / max(samples, 1),
        "form_ce": totals["form_ce"] / max(samples, 1),
        "family_penalty": totals["family_penalty"] / max(samples, 1),
        "surface_top1": totals["surface_top1"] / max(samples, 1),
        "lemma_top1": totals["lemma_top1"] / max(mapped_samples, 1),
        "form_accuracy": totals["form_accuracy"] / max(mapped_samples, 1),
        "word_loss": word_loss_sum / max(word_samples, 1),
        "samples": samples,
        "mapped_samples": mapped_samples,
    }


def _train_variant(
    cfg: Config,
    data,
    tables,
    variant: str,
    family_beta: float,
    warm_start: bool,
    warm_start_path: Path,
    epochs: int,
    patience: int,
    device: torch.device,
    verbose: bool,
) -> dict:
    """Train one morphology variant and return history, model and warm-start info.

    Args:
        cfg: Resolved configuration reused from the Stage-1 pipeline.
        data: Prepared data bundle.
        tables: Validated morphology tables.
        variant: ``"m1"`` or ``"m2"``.
        family_beta: M1 family penalty coefficient (ignored for M2).
        warm_start: Whether to populate weights from the basic checkpoint.
        warm_start_path: Baseline checkpoint path.
        epochs: Maximum epoch count.
        patience: Early-stopping patience on the word-target surface loss.
        device: Torch device.
        verbose: Whether to print per-epoch progress.

    Returns:
        Dictionary with ``model``, ``history``, ``best_state`` and
        ``warm_start`` provenance.
    """
    if variant == "m2":
        model = DualHeadLM(data.vocab.vocab_size, tables.lemma_size, cfg).to(device)
    else:
        vocab_size = data.vocab.vocab_size
        groups = [
            [sid for sid in tables.lemma_to_surface_ids[lemma_id] if sid < vocab_size]
            for lemma_id in range(tables.lemma_size)
        ]
        model = FamilyRegularizedLM(vocab_size, cfg, groups).to(device)

    warm_info: dict
    if warm_start:
        if variant == "m2":
            warm_info = warm_start_from_basic(
                model, warm_start_path, tables, seed=cfg.seed
            )
        else:
            warm_info = _warm_start_flat(model, warm_start_path)
    else:
        warm_info = {
            "source": None,
            "loaded_keys": [],
            "missing_keys": [],
            "unexpected_keys": [],
            "lemma_rows_initialized": 0,
            "fallback_used": 0,
            "fallback_lemmas": [],
        }

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    train_dataset = NextWordDataset(data.train_segments, cfg.context_len, return_raw=False)
    val_dataset = NextWordDataset(data.val_segments, cfg.context_len, return_raw=False)
    train_loader = make_loader(
        train_dataset, cfg.batch_size, shuffle=True, seed=cfg.seed,
        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = make_loader(
        val_dataset, cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
    )

    lemma_target_arr, form_target_arr = _build_index_arrays(
        data.vocab.vocab_size, tables
    )
    lemma_target_arr = lemma_target_arr.to(device)
    form_target_arr = form_target_arr.to(device)
    mapped_tensor = torch.tensor(
        sorted(
            sid
            for sid in tables.surface_to_lemma_form
            if sid < data.vocab.vocab_size
        ),
        device=device,
    )
    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = (
        torch.tensor(sorted(punct_ids), device=device) if punct_ids else None
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: list[dict] = []
    runtime_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        lam = lambda_at_epoch(epoch)
        train_result = _run_epoch(
            model, train_loader, device, tables, lemma_target_arr, form_target_arr,
            optimizer, cfg, variant, lam, family_beta, mapped_tensor, punct_tensor,
            train=True,
        )
        with torch.no_grad():
            val_result = _run_epoch(
                model, val_loader, device, tables, lemma_target_arr, form_target_arr,
                None, cfg, variant, lam, family_beta, mapped_tensor, punct_tensor,
                train=False,
            )

        tracked_loss = val_result["word_loss"]
        is_best = tracked_loss < best_val_loss
        if is_best:
            best_val_loss = tracked_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        history.append(
            {
                "epoch": epoch,
                "lambda": lam,
                "train_loss": train_result["surface_nll"],
                "train_lemma_nll": train_result["lemma_nll"],
                "train_form_ce": train_result["form_ce"],
                "train_family_penalty": train_result["family_penalty"],
                "val_loss": val_result["surface_nll"],
                "val_lemma_nll": val_result["lemma_nll"],
                "val_form_ce": val_result["form_ce"],
                "val_word_loss": val_result["word_loss"],
                "val_word_ppl": torch.exp(torch.tensor(val_result["word_loss"])).item(),
                "val_surface_top1": val_result["surface_top1"],
                "val_lemma_top1": val_result["lemma_top1"],
                "val_form_accuracy": val_result["form_accuracy"],
                "best": is_best,
                "lr": cfg.lr,
            }
        )

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | train {train_result['surface_nll']:.4f} | "
                f"val {val_result['surface_nll']:.4f} | word loss {val_result['word_loss']:.4f} | "
                f"lemma NLL {val_result['lemma_nll']:.4f} | form CE {val_result['form_ce']:.4f} | "
                f"lambda {lam:.3f}"
            )

        if patience_counter >= patience:
            if verbose:
                print(f"[Early stopping] No improvement for {patience} epochs.")
            break

    runtime_seconds = time.perf_counter() - runtime_start

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "history": history,
        "best_state": best_state,
        "warm_start": warm_info,
        "runtime_seconds": runtime_seconds,
    }


def _plot_history(history: list[dict], path: Path) -> None:
    """Plot surface loss curves and the lambda schedule on dual axes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, ax_loss = plt.subplots(figsize=(8, 4))
    ax_loss.plot(epochs, [row["train_loss"] for row in history], label="train surface NLL")
    ax_loss.plot(epochs, [row["val_loss"] for row in history], label="val surface NLL")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("surface NLL")
    ax_loss.legend(loc="upper left")
    ax_lambda = ax_loss.twinx()
    ax_lambda.plot(
        epochs, [row["lambda"] for row in history], color="gray", linestyle="--",
        label="lambda",
    )
    ax_lambda.set_ylabel("lambda")
    ax_lambda.set_ylim(0.0, 1.1)
    ax_loss.set_title("Training loss and morphology loss weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M2 dual-head and M1 control models.")
    parser.add_argument("--variant", choices=["m1", "m2"], required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-len", type=int, default=32)
    parser.add_argument(
        "--readout",
        choices=["flat", "attn"],
        default="flat",
        help="Readout between the LSTM backbone and the M2 heads. 'flat' "
        "preserves the original last-step hidden state; 'attn' routes through "
        "the dual-view attention readout.",
    )
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_WARM_START)
    parser.add_argument(
        "--family-beta", type=float, default=None,
        help="M1 family penalty coefficient. Default: validation-set calibration.",
    )
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--calibration-epochs", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    cfg = Config(
        data_dir=BOOKS_DIR,
        output_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        context_len=args.context_len,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        smoke_test=args.smoke_test,
        morph_readout=args.readout,
    )
    if args.smoke_test:
        cfg = replace(
            cfg, epochs=1, batch_size=32, patience=1,
            max_train_tokens=20_000, max_eval_tokens=5_000,
        )

    set_seed(cfg.seed)
    device = get_device()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    data = prepare_data(cfg, verbose=args.verbose)
    tables = load_morph_tables(args.data_dir)

    family_beta = args.family_beta
    calibration: dict = {"selected": None, "candidates": [], "note": ""}

    if args.variant == "m1" and family_beta is None:
        # Validation-only calibration: short training runs scored on the
        # validation word-target surface NLL. The test splits are not consulted.
        calibration["note"] = (
            "Family beta chosen by short training runs scored on the "
            "validation word-target surface NLL; Test-ID / Test-OOD splits "
            "were not used for selection."
        )
        best_beta = 0.0
        best_val_loss = float("inf")
        for candidate in M1_BETA_CANDIDATES:
            set_seed(cfg.seed)
            probe = _train_variant(
                cfg, data, tables, "m1", candidate,
                warm_start=not args.no_warm_start,
                warm_start_path=args.warm_start,
                epochs=args.calibration_epochs, patience=args.calibration_epochs,
                device=device, verbose=False,
            )
            val_loss = (
                probe["history"][-1]["val_word_loss"] if probe["history"] else float("inf")
            )
            calibration["candidates"].append({"beta": candidate, "val_word_loss": val_loss})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_beta = candidate
        family_beta = best_beta
        calibration["selected"] = best_beta
        if args.verbose:
            print(f"[Calibration] selected family beta={family_beta}")

    set_seed(cfg.seed)
    result = _train_variant(
        cfg, data, tables, args.variant, family_beta,
        warm_start=not args.no_warm_start,
        warm_start_path=args.warm_start,
        epochs=cfg.epochs, patience=cfg.patience,
        device=device, verbose=args.verbose,
    )

    model = result["model"]
    history = result["history"]
    best_epoch = next((row["epoch"] for row in reversed(history) if row["best"]), None)
    best_val_loss = next(
        (row["val_word_loss"] for row in reversed(history) if row["best"]),
        float("inf"),
    )

    table_sha256 = {name: _sha256_file(args.data_dir / name) for name in TABLE_FILES}
    provenance = collect_provenance(seed=cfg.seed, device=str(device))

    loss_components = [
        {
            "epoch": row["epoch"],
            "lemma_nll": row["train_lemma_nll"],
            "form_ce": row["train_form_ce"],
            "family_penalty": row["train_family_penalty"],
        }
        for row in history
    ]

    metrics = {
        "variant": args.variant,
        "config": cfg.to_dict(),
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "early_stop_metric": cfg.early_stop_metric,
        "lambda_history": [row["lambda"] for row in history],
        "loss_components": loss_components,
        "warm_start": result["warm_start"],
        "provenance": provenance,
        "table_sha256": table_sha256,
        "runtime_seconds": result["runtime_seconds"],
        "checkpoint_path": str(Path(cfg.output_dir) / f"{args.variant}.pt"),
        "family_beta": family_beta,
        "calibration": calibration,
        "val_summary": {
            "best_val_word_ppl": next(
                (row["val_word_ppl"] for row in reversed(history) if row["best"]), None
            ),
            "val_surface_top1": history[-1]["val_surface_top1"] if history else None,
            "val_lemma_top1": history[-1]["val_lemma_top1"] if history else None,
            "val_form_accuracy": history[-1]["val_form_accuracy"] if history else None,
        },
    }

    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)
    checkpoint_path = Path(cfg.output_dir) / f"{args.variant}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "variant": args.variant,
            "vocab_itos": data.vocab.itos,
            "vocab_stoi": data.vocab.stoi,
            "tables": {
                "lemma_size": tables.lemma_size,
                "surface_to_lemma_form": {
                    str(k): list(v) for k, v in tables.surface_to_lemma_form.items()
                },
                "lemma_to_surface_ids": {
                    str(k): v for k, v in tables.lemma_to_surface_ids.items()
                },
            },
            "history": history,
            "metrics": metrics,
            "warm_start": result["warm_start"],
        },
        checkpoint_path,
    )

    save_json(metrics, Path(cfg.results_dir) / f"{args.variant}_metrics.json")
    save_json(history, Path(cfg.results_dir) / f"{args.variant}_history.json")
    _plot_history(history, Path(cfg.results_dir) / f"{args.variant}_training.png")

    print(f"[Save] Checkpoint: {checkpoint_path}")
    print(f"[Save] Metrics: {Path(cfg.results_dir) / f'{args.variant}_metrics.json'}")
    print(
        f"[Result] best epoch={best_epoch} | best val word loss={best_val_loss:.4f} | "
        f"params={count_parameters(model):,} | runtime={result['runtime_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
