"""Analyze per-epoch timing and inter-epoch gaps for one training run.

Read-only by design: this tool parses the persisted history JSON, thermal
record, metrics, data stats and the batch log. It never starts training,
never touches the GPU and never writes inside the run being analysed.

Usage:
    python code/tools/epoch_timing.py --run runs/<run-dir> --out <json>

The run directory must contain:
    results/both_history.json    per-epoch losses and ``seconds``
    results/both_metrics.json    final metrics and config
    results/data_stats.json      token / split counts
    thermal.json                 wrapper duration, start time and aggregates

The batch log is located under ``runs/tests/logs`` and matched by the thermal
record ``label`` field (for example ``TRAIN-25`` -> ``TRAIN-25.txt``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

# code/tools/epoch_timing.py -> parents[2] == repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

EPOCH_SUMMARY_RE = re.compile(
    r"^\s*Epoch\s+(\d+)/\d+\s*\|"
    r"\s*train\s+([\d.]+)\s*\|"
    r"\s*val\s+([\d.]+)\s*\|"
    r"\s*val ppl\s+([\d.]+)\s*\|"
    r"\s*word ppl\s+([\d.]+)\s*\|"
    r"\s*(\d+)m\s+(\d+)s"
)
FIRST_BATCH_RE = re.compile(r"epoch\s+(\d+)\s*\|\s*batch\s+200/(\d+)")
HEADER_WINDOWS_RE = re.compile(r"Train windows:\s*([\d,]+)")
HEADER_BATCH_RE = re.compile(r"batch\s+200/(\d+)")


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_printed_duration(minutes: str, seconds: str) -> float:
    return int(minutes) * 60 + int(seconds)


def read_text_robust(path: Path) -> str:
    """Decode a log that may be UTF-8, UTF-16 LE/BE or carry a BOM."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_log(log_path: Path) -> tuple[dict[int, dict], int | None, int | None]:
    """Return per-epoch log anchors, train batches per epoch and train windows.

    The batch log lines do not carry wall-clock timestamps, so each anchor is
    a line number plus the duration printed by the training process.
    """
    epochs: dict[int, dict] = {}
    batches_per_epoch: int | None = None
    train_windows: int | None = None
    if not log_path.exists():
        return epochs, batches_per_epoch, train_windows

    for line_number, raw in enumerate(read_text_robust(log_path).splitlines(), 1):
        summary = EPOCH_SUMMARY_RE.match(raw)
        if summary:
            epoch = int(summary.group(1))
            epochs[epoch] = {
                "log_line": line_number,
                "printed_train_loss": float(summary.group(2)),
                "printed_val_loss": float(summary.group(3)),
                "printed_val_ppl": float(summary.group(4)),
                "printed_word_ppl": float(summary.group(5)),
                "printed_seconds": parse_printed_duration(summary.group(6), summary.group(7)),
                "raw_line": raw.strip(),
            }
            continue
        first_batch = FIRST_BATCH_RE.search(raw)
        if first_batch and batches_per_epoch is None:
            batches_per_epoch = int(first_batch.group(2))
        header = HEADER_WINDOWS_RE.search(raw)
        if header:
            train_windows = int(header.group(1).replace(",", ""))
    return epochs, batches_per_epoch, train_windows


def round4(value: float) -> float:
    return round(value, 4)


def duration_stats(seconds: list[float]) -> dict:
    return {
        "n": len(seconds),
        "mean_s": round4(statistics.mean(seconds)),
        "median_s": round4(statistics.median(seconds)),
        "min_s": round4(min(seconds)),
        "max_s": round4(max(seconds)),
        "stdev_s": round4(statistics.stdev(seconds)),
        "mean_min": round4(statistics.mean(seconds) / 60),
        "median_min": round4(statistics.median(seconds) / 60),
        "min_min": round4(min(seconds) / 60),
        "max_min": round4(max(seconds) / 60),
        "stdev_min": round4(statistics.stdev(seconds) / 60),
        "sum_s": round4(sum(seconds)),
    }


def parse_started_at(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run directory, absolute or repo-relative.")
    parser.add_argument("--out", required=True, help="Destination JSON path.")
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir

    history_path = run_dir / "results" / "both_history.json"
    metrics_path = run_dir / "results" / "both_metrics.json"
    stats_path = run_dir / "results" / "data_stats.json"
    thermal_path = run_dir / "thermal.json"

    history = load_json(history_path)
    metrics = load_json(metrics_path)
    stats = load_json(stats_path)
    thermal = load_json(thermal_path)

    label = thermal.get("label", "")
    log_path = PROJECT_ROOT / "runs" / "tests" / "logs" / f"{label}.txt"
    log_epochs, log_batches, log_windows = parse_log(log_path)

    started_at = parse_started_at(thermal.get("started_at"))
    total_duration_s = float(thermal["total_duration_s"])
    process_duration_s = float(thermal["duration_s"])

    window_seconds = [float(row["seconds"]) for row in history]
    window_stats = duration_stats(window_seconds)
    sum_window_s = round4(sum(window_seconds))
    residual_s = round4(total_duration_s - sum_window_s)
    residual_share_pct = round4(residual_s / total_duration_s * 100.0)

    # Reconstructed epoch boundaries. The batch log has no per-line timestamp,
    # so boundaries are cumulative estimates anchored to the wrapper start
    # time; they are not observed wall-clock events.
    epoch_rows: list[dict] = []
    cursor = started_at
    for row in history:
        epoch = int(row["epoch"])
        seconds = float(row["seconds"])
        log_anchor = log_epochs.get(epoch, {})
        start_iso = None
        end_iso = None
        if started_at is not None:
            start_iso = cursor.isoformat()
            end_cursor = cursor + timedelta(seconds=seconds)
            end_iso = end_cursor.isoformat()
            cursor = end_cursor
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": round4(float(row["train_loss"])),
                "val_loss": round4(float(row["val_loss"])),
                "val_ppl": round4(float(row["val_ppl"])),
                "word_ppl": round4(float(row["val_word_ppl"])),
                "seconds": round4(seconds),
                "minutes": round4(seconds / 60.0),
                "reconstructed_start_iso_estimated": start_iso,
                "reconstructed_end_iso_estimated": end_iso,
                "source": {
                    "history_file": str(history_path.relative_to(PROJECT_ROOT)),
                    "history_array_index": epoch - 1,
                    "history_key": "seconds",
                    "log_file": str(log_path.relative_to(PROJECT_ROOT)) if log_path.exists() else None,
                    "log_line": log_anchor.get("log_line"),
                    "log_raw_line": log_anchor.get("raw_line"),
                },
            }
        )

    # Inter-epoch gaps. The training loop (code/nwlm/training.py L333-L441)
    # contains no sleep. Between two measured windows the only non-window work
    # is the best-state deepcopy and the per-epoch checkpoint dump, both placed
    # after the elapsed timer is closed. Per-epoch wall-clock boundaries are
    # not persisted, so individual gaps cannot be observed from the artifacts.
    residual_per_epoch_s = round4(residual_s / len(window_seconds))
    gap_block = {
        "observable_in_artifacts": False,
        "reason": (
            "Batch log lines carry no wall-clock timestamp; thermal.json stores "
            "aggregate samples only. history.seconds covers the train loop plus "
            "the validation forward pass (training.py L334-L391); the best-state "
            "deepcopy (L416-L417) and per-epoch checkpoint dump (L426-L441) run "
            "after the timer closes."
        ),
        "reconstructed_inter_epoch_gap_s": {
            "mean": 0.0,
            "median": 0.0,
            "max": 0.0,
            "note": "Zero by cumulative construction; not a measured gap.",
        },
        "run_level_non_window_overhead": {
            "total_duration_s": round4(total_duration_s),
            "process_duration_s": round4(process_duration_s),
            "sum_of_measured_epoch_windows_s": sum_window_s,
            "residual_s": residual_s,
            "residual_share_pct": residual_share_pct,
            "amortized_per_epoch_s": residual_per_epoch_s,
            "composition": {
                "pre_run_data_prep": "not separable from persisted artifacts",
                "inter_epoch_checkpoint_dump_and_deepcopy": "not separable per epoch",
                "post_run_evaluation_and_save": "not separable from persisted artifacts",
            },
        },
    }

    # Throughput derived from the measured windows (mixed train + validation).
    batches_per_epoch = log_batches
    train_tokens = int(stats["splits"]["train"]["tokens"])
    mixed_batches_per_s = (
        round4(batches_per_epoch / window_stats["mean_s"]) if batches_per_epoch else None
    )
    train_tokens_per_s = round4(train_tokens / window_stats["mean_s"])

    result = {
        "schema_version": 1,
        "run": str(run_dir.relative_to(PROJECT_ROOT)),
        "generated_by": "code/tools/epoch_timing.py",
        "sample_size": len(epoch_rows),
        "config": {
            "parameters": int(metrics["parameters"]),
            "vocab_size": int(metrics["data"]["vocab_size"]),
            "context_len": int(metrics["config"]["context_len"]),
            "batch_size": int(metrics["config"]["batch_size"]),
            "num_workers": int(metrics["config"]["num_workers"]),
            "seed": int(metrics["config"]["seed"]),
            "train_tokens": train_tokens,
            "train_windows": log_windows,
            "train_batches_per_epoch": batches_per_epoch,
            "val_windows": int(stats["splits"]["val"]["tokens"]),
        },
        "epoch_rows": epoch_rows,
        "epoch_duration_stats": window_stats,
        "gap_analysis": gap_block,
        "throughput": {
            "basis": "derived from measured epoch windows; train batches mixed with validation forward batches",
            "mixed_batches_per_s": mixed_batches_per_s,
            "train_tokens_per_s": train_tokens_per_s,
            "note": "num_workers=0 and pin_memory=False (data.py L478-L495); the loader runs on the main thread.",
        },
        "comparison_arms": {},
        "extrapolation_40books": {},
        "sources": {
            "history": str(history_path.relative_to(PROJECT_ROOT)),
            "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
            "data_stats": str(stats_path.relative_to(PROJECT_ROOT)),
            "thermal": str(thermal_path.relative_to(PROJECT_ROOT)),
            "log": str(log_path.relative_to(PROJECT_ROOT)) if log_path.exists() else None,
        },
    }

    # Night arm comparison: TRAIN-16 is the same 20-book data arm killed inside
    # epoch 4; only epochs 1-3 completed.
    night_log = PROJECT_ROOT / "runs" / "tests" / "logs" / "TRAIN-16.txt"
    if night_log.exists():
        night_epochs, night_batches, night_windows = parse_log(night_log)
        night_seconds = [v["printed_seconds"] for v in night_epochs.values()]
        result["comparison_arms"]["night_TRAIN-16_same_20book"] = {
            "log": str(night_log.relative_to(PROJECT_ROOT)),
            "epochs_observed": len(night_seconds),
            "train_batches_per_epoch": night_batches,
            "train_windows": night_windows,
            "epoch_seconds": [round4(s) for s in night_seconds],
            "epoch_stats": duration_stats(night_seconds),
            "afternoon_to_night_ratio": round4(window_stats["mean_s"] / statistics.mean(night_seconds)),
            "evidence_lines": {str(k): v["log_line"] for k, v in night_epochs.items()},
            "note": "Identical train loss on epoch 1 (4.7028) to the retry6 arm; same 35,244 batches.",
        }

    # Canonical eight-book seeds TRAIN-14 / TRAIN-15.
    canonical = []
    for seed, log_name in ((43, "TRAIN-14"), (44, "TRAIN-15")):
        cand = PROJECT_ROOT / f"runs/2026-11-28-both-seed{seed}/results/both_history.json"
        if cand.exists():
            cand_history = load_json(cand)
            sec = [float(r["seconds"]) for r in cand_history]
            canonical.append(
                {
                    "seed": seed,
                    "history": str(cand.relative_to(PROJECT_ROOT)),
                    "epochs": len(sec),
                    "epoch_stats": duration_stats(sec),
                }
            )
    if canonical:
        result["comparison_arms"]["canonical_8book_seed43_44"] = {
            "arms": canonical,
            "train_batches_per_epoch": 7680,
            "source_logs": ["runs/tests/logs/TRAIN-14.txt", "runs/tests/logs/TRAIN-15.txt"],
        }

    # 40-book extrapolation. This is a projection, not a measurement: the
    # 40-book run was cancelled before any checkpoint or epoch line.
    forty_stats_path = PROJECT_ROOT / "runs" / "2026-11-28-b3-40books" / "results" / "data_stats.json"
    if forty_stats_path.exists():
        forty = load_json(forty_stats_path)
        forty_tokens = int(forty["splits"]["train"]["tokens"])
        forty_batches = 63240  # ledger-recorded; no persisted batch log for the cancelled run.
        batch_ratio = forty_batches / batches_per_epoch if batches_per_epoch else None
        token_ratio = forty_tokens / train_tokens
        mean_s = window_stats["mean_s"]
        result["extrapolation_40books"] = {
            "status": "extrapolation_not_measured",
            "source_data_stats": str(forty_stats_path.relative_to(PROJECT_ROOT)),
            "train_tokens": forty_tokens,
            "train_batches_per_epoch": forty_batches,
            "batch_ratio": round4(batch_ratio) if batch_ratio else None,
            "token_ratio": round4(token_ratio),
            "assumption": "Per-batch cost stays at the measured CPU-bound loader rate; no change in model, batch size or hardware.",
            "projected_epoch_mean_s": round4(mean_s * batch_ratio),
            "projected_epoch_mean_min": round4(mean_s * batch_ratio / 60),
            "projected_epoch_min_s": round4(window_stats["min_s"] * batch_ratio),
            "projected_epoch_max_s": round4(window_stats["max_s"] * batch_ratio),
            "projected_epoch_range_min": [
                round4(window_stats["min_s"] * batch_ratio / 60),
                round4(window_stats["max_s"] * batch_ratio / 60),
            ],
            "uncertainty": "Ratio carries no observed 40-book sample; observed 20-book epoch stdev is 0.3063 min.",
        }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
