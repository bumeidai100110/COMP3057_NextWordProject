"""Backfill Test-ID / Test-OOD metrics from a finished arm checkpoint.

Pure inference: no training step, no optimizer, no hyperparameter change. The
model configuration and data pipeline are restored from the checkpoint (cross
checked against the run manifest), the saved best snapshot is loaded with
strict key matching, and the same evaluation path the training loop calls at
the end of an arm is reused verbatim.

The tool is idempotent: if the metrics file already exists it exits without
touching it. A failed run never leaves a half-written JSON: serialization goes
to a sibling temporary file and is renamed into place atomically.

Usage::

    python code/tools/eval_from_checkpoint.py --run-dir <arm run directory>
    python code/tools/eval_from_checkpoint.py --run-dir <dir> --checkpoint epoch_08.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import torch  # noqa: E402

from gpu_thermal_log import (  # noqa: E402
    read_gpu,
    release_clock,
    resolve_nvidia_smi,
)
from nwlm.config import Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    DataBundle,
    NextWordDataset,
    make_loader,
    prepare_data,
    prepare_data_v2,
)
from nwlm.models import build_model  # noqa: E402
from nwlm.training import evaluate_variant  # noqa: E402
from nwlm.utils import count_parameters, get_device, load_json  # noqa: E402

#: SM clock above this margin means a training-time lock may still be held;
#: idle RTX 4080 Laptop clocks sit near the 300-400 MHz base band.
IDLE_CLOCK_MAX_MHZ = 450.0

FINISHED_BY = "eval_from_checkpoint"
EXIT_REASON = "training_completed_then_disconnected_during_eval"


def _atomic_save_json(payload: dict[str, Any], path: Path) -> None:
    """Serialize to a sibling temp file, then rename into place atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp_path, path)


def _list_checkpoints(checkpoint_dir: Path) -> list[Path]:
    return sorted(checkpoint_dir.glob("epoch_*.pt"))


def _select_checkpoint(checkpoint_dir: Path, explicit: str | None) -> Path:
    """Pick the checkpoint whose recorded ``best_val_loss`` is smallest.

    The epoch payloads each carry the best snapshot and its tracked loss up to
    that epoch, so the minimum recorded loss identifies the arm's best epoch.
    """
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = checkpoint_dir / candidate
        if not candidate.exists():
            raise FileNotFoundError(f"checkpoint not found: {candidate}")
        return candidate

    candidates = _list_checkpoints(checkpoint_dir)
    if not candidates:
        raise FileNotFoundError(f"no epoch_*.pt checkpoint under {checkpoint_dir}")

    best_path: Path | None = None
    best_loss = float("inf")
    for path in candidates:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        loss = float(payload.get("best_val_loss", float("inf")))
        if loss < best_loss:
            best_path, best_loss = path, loss
    assert best_path is not None
    return best_path


def _restore_config(payload: dict[str, Any], run_dir: Path) -> Config:
    """Rebuild the frozen Config from the checkpoint config snapshot.

    The run manifest config is the same snapshot written at launch; it is read
    only as a cross-check, never as a source of overrides.
    """
    manifest_path = run_dir / "results" / "run_manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        manifest_config = manifest.get("config")
        if isinstance(manifest_config, dict):
            for key, value in manifest_config.items():
                if key in payload["config"] and payload["config"][key] != value:
                    print(
                        f"[Warn] checkpoint config {key}={payload['config'][key]!r} "
                        f"differs from run manifest {value!r}; checkpoint wins."
                    )
    return Config.from_dict(payload["config"])


def _prepare_bundle(cfg: Config, verbose: bool) -> DataBundle:
    if cfg.subset_file is not None or cfg.corpus_manifest is not None:
        return prepare_data_v2(cfg, verbose=verbose)
    return prepare_data(cfg, download=False, verbose=verbose)


def _eval_loaders(
    data: DataBundle, cfg: Config, device: torch.device
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    pin_memory = device.type == "cuda"
    test_id_loader = make_loader(
        NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True),
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    test_ood_loader = make_loader(
        NextWordDataset(data.test_ood_segments, cfg.context_len, return_raw=True),
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    return test_id_loader, test_ood_loader


def _asgd_trigger_epoch(history: list[dict[str, Any]]) -> int | None:
    for entry in history:
        if entry.get("asgd_triggered"):
            return int(entry["epoch"])
    return None


def _clock_bookkeeping() -> dict[str, Any]:
    """Sample the SM clock; release a held lock only when still above idle.

    Power limits are never touched: this path only inspects and, if needed,
    resets the clock request back to the driver default.
    """
    smi = resolve_nvidia_smi()
    if smi is None:
        return {"released": True, "action": "no-smi", "sample": None}
    sample = read_gpu(smi)
    clock = sample.get("clock_mhz") if sample else None
    if clock is not None and clock > IDLE_CLOCK_MAX_MHZ:
        try:
            release_clock(smi)
            return {"released": True, "action": "released", "sample": sample}
        except RuntimeError as error:
            return {"released": False, "action": "release-failed", "sample": sample, "error": str(error)}
    return {"released": True, "action": "already-idle", "sample": sample}


def _write_finished(
    run_dir: Path, payload: dict[str, Any], checkpoint_name: str, metrics: dict[str, Any]
) -> Path:
    thermal_dir = run_dir / "thermal"
    finished_path = thermal_dir / "finished.json"
    if finished_path.exists():
        return finished_path

    clock = _clock_bookkeeping()
    record = {
        "exit_code": 0,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "finished_by": FINISHED_BY,
        "checkpoint": checkpoint_name,
        "best_val_loss": float(payload["best_val_loss"]),
        "exit_reason": EXIT_REASON,
        "backfilled": True,
        "clock_released": bool(clock["released"]),
        "clock_released_by": "nvidia-smi -rgc",
        "clock_action": clock["action"],
        "clock_check": clock["sample"],
        "note": (
            "Backfilled after the post-training evaluation disconnect; this file "
            "was not written by the original training process."
        ),
    }
    _atomic_save_json(record, finished_path)
    return finished_path


def run_evaluation(
    run_dir: str | Path,
    checkpoint: str | None = None,
    metrics_name: str = "both_metrics.json",
    data: DataBundle | None = None,
    write_finished: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Restore the best checkpoint, run the shared evaluation path, persist metrics.

    ``data`` may be injected for tests; in production the bundle is rebuilt
    from the frozen v2 vocabulary and manifest recorded in the checkpoint.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    checkpoint_dir = run_dir / "checkpoints"
    metrics_path = results_dir / metrics_name

    if metrics_path.exists():
        print("metrics already present, skipping")
        return load_json(metrics_path)

    checkpoint_path = _select_checkpoint(checkpoint_dir, checkpoint)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = _restore_config(payload, run_dir)
    variant = payload.get("variant") or cfg.variant_name
    device = get_device()

    if data is None:
        data = _prepare_bundle(cfg, verbose)

    model = build_model(data.vocab.vocab_size, cfg).to(device)
    model.load_state_dict(payload["best_state_dict"], strict=True)
    model.freeze_pad_row()
    model.eval()

    test_id_loader, test_ood_loader = _eval_loaders(data, cfg, device)
    evaluated = evaluate_variant(
        model, data, cfg, device, test_id_loader, test_ood_loader, verbose=verbose
    )

    metrics: dict[str, Any] = {
        "variant": variant,
        "config": cfg.to_resolved_dict(),
        "parameters": count_parameters(model),
        "best_val_loss": float(payload["best_val_loss"]),
        "best_val_metric": cfg.early_stop_metric,
        "asgd_trigger_epoch": _asgd_trigger_epoch(payload.get("history") or []),
        "paused": False,
        **evaluated,
        "data": data.stats,
    }
    _atomic_save_json(metrics, metrics_path)

    if verbose:
        test_id = metrics["test_id"]
        test_ood = metrics["test_ood"]
        word_id = test_id["subsets"]["word_target"]
        word_ood = test_ood["subsets"]["word_target"]
        print(f"[Save] Metrics: {metrics_path}")
        print(
            f"[Result] Test-ID  PPL {test_id['perplexity']:.4f} | "
            f"words-only PPL {word_id.get('perplexity', 0.0):.4f} | "
            f"Top-1 {test_id['top1']:.4f} | Top-5 {test_id['top5']:.4f}"
        )
        print(
            f"[Result] Test-OOD PPL {test_ood['perplexity']:.4f} | "
            f"words-only PPL {word_ood.get('perplexity', 0.0):.4f} | "
            f"Top-1 {test_ood['top1']:.4f} | Top-5 {test_ood['top5']:.4f}"
        )
        diagnostics = metrics.get("copy_diagnostics") or {}
        if diagnostics:
            print(f"[Result] mean p_generate {diagnostics['mean_p_generate']:.4f}")
        best_state = payload["best_state_dict"]
        if "copy_head.alpha" in best_state:
            print(
                f"[Checkpoint] copy_head.alpha {best_state['copy_head.alpha'].item():.4f} | "
                f"copy_head.log_tau {best_state['copy_head.log_tau'].item():.4f}"
            )

    if write_finished:
        finished_path = _write_finished(run_dir, payload, checkpoint_path.name, metrics)
        if verbose:
            print(f"[Save] Finished: {finished_path}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Arm run directory.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint file name (inside checkpoints/) or path. Defaults to the "
        "epoch checkpoint with the smallest recorded best_val_loss.",
    )
    parser.add_argument(
        "--metrics-name",
        default="both_metrics.json",
        help="Metrics file name under results/ (default: both_metrics.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_evaluation(
        args.run_dir,
        checkpoint=args.checkpoint,
        metrics_name=args.metrics_name,
        verbose=True,
    )


if __name__ == "__main__":
    main()
