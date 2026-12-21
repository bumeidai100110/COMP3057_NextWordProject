"""CLI: 38-book union vocabulary scale scan (statistics only, no training).

Reads the canonical corpus through :mod:`nwlm.vocab_scan`, first verifying the
zero-line reproduction (eight base books, ``min_freq=3`` must give the recorded
10,624 types), then evaluates the six vocabulary tiers and the deterministic
4M-token book subset. All outputs land under the run directory.

Usage::

    python code/tools/vocab_scan.py --run-dir runs/2026-12-03-vocab-curation
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm import vocab_scan as vs  # noqa: E402
from nwlm.config import TRAIN_RATIO, VAL_RATIO  # noqa: E402

GIT_EXE = r"D:\Desktop\作业\Git\cmd\git.exe"
DEFAULT_RUN_DIR = ROOT / "runs" / "2026-12-03-vocab-curation"
SCHEMA_VERSION = 1


class Tee:
    """Mirror stdout/stderr to the run log file while keeping the console."""

    def __init__(self, *streams: object) -> None:
        self._streams = list(streams)

    def write(self, data: str) -> None:
        for stream in self._streams:
            try:
                stream.write(data)
                stream.flush()
            except ValueError:
                # Underlying stream already closed at interpreter shutdown.
                pass

    def flush(self) -> None:
        for stream in self._streams:
            try:
                stream.flush()
            except ValueError:
                pass


def restore_stdio(log_handle: object) -> None:
    """Restore the real stdio streams, then close the log handle."""

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_handle.close()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict[str, object]:
    result: dict[str, object] = {"available": False, "commit": "unknown", "dirty": None}
    candidates = [GIT_EXE, "git"]
    for executable in candidates:
        try:
            head = subprocess.run(
                [executable, "-C", str(ROOT), "rev-parse", "HEAD"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if head.returncode == 0:
                result["available"] = True
                result["commit"] = head.stdout.strip()
                status = subprocess.run(
                    [executable, "-C", str(ROOT), "status", "--porcelain"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                result["dirty"] = bool(status.stdout.strip())
                break
        except (OSError, subprocess.TimeoutExpired):
            continue
    return result


def toolchain() -> dict[str, object]:
    info: dict[str, object] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import numpy

        info["numpy_version"] = numpy.__version__
    except ImportError:
        info["numpy_version"] = "not-installed"
    try:
        import torch

        info["torch_version"] = torch.__version__
    except ImportError:
        info["torch_version"] = "not-installed"
    return info


def iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def integrity_drift(
    initial: dict[str, object], final: dict[str, object]
) -> list[tuple[object, str, object, object]]:
    """Compare observed sha256/bytes/mtime_ns between two integrity snapshots."""

    before_by_id = {
        book["ebook_id"]: book["observed"] for book in initial["books"]
    }
    drifts: list[tuple[object, str, object, object]] = []
    for book in final["books"]:
        before = before_by_id[book["ebook_id"]]
        after = book["observed"]
        for field in ("sha256", "bytes", "mtime_ns"):
            if before[field] != after[field]:
                drifts.append((book["ebook_id"], field, before[field], after[field]))
    return drifts


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def input_file_hashes(records: list[vs.BookRecord]) -> dict[str, dict[str, object]]:
    files: dict[str, dict[str, object]] = {}
    for record in records:
        rel = record.path.relative_to(ROOT).as_posix()
        files[rel] = {"sha256": sha256_file(record.path), "bytes": record.path.stat().st_size}
    if vs.MANIFEST_CSV.exists():
        files[vs.MANIFEST_CSV.relative_to(ROOT).as_posix()] = {
            "sha256": sha256_file(vs.MANIFEST_CSV),
            "bytes": vs.MANIFEST_CSV.stat().st_size,
        }
    if vs.CURATED_JSON.exists():
        files[vs.CURATED_JSON.relative_to(ROOT).as_posix()] = {
            "sha256": sha256_file(vs.CURATED_JSON),
            "bytes": vs.CURATED_JSON.stat().st_size,
        }
    return files


def write_per_book_csv(path: Path, records: list[vs.BookRecord], selected_ids: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "ebook_id",
                "title",
                "author",
                "source",
                "role",
                "full_tokens",
                "train_tokens",
                "test_id_tokens",
                "test_ood_tokens",
                "in_subset_4m",
            ]
        )
        for record in records:
            is_test = record.role == "test_ood"
            test_ood_tokens = record.full_token_count if is_test else 0
            train_tokens = 0 if is_test else record.train_token_count
            test_id_tokens = 0 if is_test else record.test_id_token_count
            writer.writerow(
                [
                    record.ebook_id,
                    record.title,
                    record.author,
                    record.source,
                    record.role,
                    record.full_token_count,
                    train_tokens,
                    test_id_tokens,
                    test_ood_tokens,
                    record.ebook_id in selected_ids,
                ]
            )


def write_scan_csv(path: Path, tiers: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "tier",
        "min_freq",
        "max_total_types",
        "vocab_size",
        "kept_types",
        "test_id_tokens",
        "test_id_oov",
        "test_id_oov_rate",
        "test_ood_tokens",
        "test_ood_oov",
        "test_ood_oov_rate",
        "train_tokens",
        "train_covered_tokens",
        "train_token_coverage",
        "D_real_types",
        "D_per_vocab_size",
        "D_per_real_types",
        "D_with_specials",
        "D_with_specials_per_vocab_size",
        "subset_vocab_types_covered",
        "mass_expectation_D_per_V",
        "mass_upper_bound_1sigma",
        "mass_upper_bound_3sigma",
        "mass_upper_bound_1sigma_specials",
        "mass_upper_bound_3sigma_specials",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for tier in tiers:
            row = {
                "tier": tier["tier"],
                "min_freq": tier["min_freq"],
                "max_total_types": tier["max_total_types"],
                "vocab_size": tier["vocab_size"],
                "kept_types": tier["kept_types"],
                "test_id_tokens": tier["test_id"]["tokens"],
                "test_id_oov": tier["test_id"]["oov"],
                "test_id_oov_rate": tier["test_id"]["oov_rate"],
                "test_ood_tokens": tier["test_ood"]["tokens"],
                "test_ood_oov": tier["test_ood"]["oov"],
                "test_ood_oov_rate": tier["test_ood"]["oov_rate"],
                "train_tokens": tier["train_stream"]["tokens"],
                "train_covered_tokens": tier["train_stream"]["covered_tokens"],
                "train_token_coverage": tier["train_stream"]["token_coverage"],
                "D_real_types": tier["subset_unseen"]["D_real_types"],
                "D_per_vocab_size": tier["subset_unseen"]["D_per_vocab_size"],
                "D_per_real_types": tier["subset_unseen"]["D_per_real_types"],
                "D_with_specials": tier["subset_unseen"]["D_with_specials"],
                "D_with_specials_per_vocab_size": tier["subset_unseen"][
                    "D_with_specials_per_vocab_size"
                ],
                "subset_vocab_types_covered": tier["subset_unseen"][
                    "subset_vocab_types_covered"
                ],
                "mass_expectation_D_per_V": tier["softmax_mass"]["expectation_D_per_V"],
                "mass_upper_bound_1sigma": tier["softmax_mass"]["upper_bound_1sigma"],
                "mass_upper_bound_3sigma": tier["softmax_mass"]["upper_bound_3sigma"],
                "mass_upper_bound_1sigma_specials": tier["softmax_mass"][
                    "upper_bound_1sigma_specials"
                ],
                "mass_upper_bound_3sigma_specials": tier["softmax_mass"][
                    "upper_bound_3sigma_specials"
                ],
            }
            writer.writerow([row[column] for column in columns])


def write_code_snapshot(run_dir: Path) -> dict[str, object]:
    """Copy executed source files and write the snapshot manifest with sha256."""

    snapshot_dir = run_dir / "code_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        ROOT / "code" / "tools" / "vocab_scan.py",
        ROOT / "code" / "nwlm" / "vocab_scan.py",
        ROOT / "code" / "nwlm" / "data.py",
        ROOT / "code" / "nwlm" / "config.py",
        ROOT / "code" / "tests" / "test_vocab_scan_held_out.py",
    ]
    files: dict[str, dict[str, object]] = {}
    for source in sources:
        rel = source.relative_to(ROOT / "code").as_posix()
        dest = snapshot_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
        files[rel] = {"sha256": sha256_file(source), "bytes": source.stat().st_size}
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "git_commit": git_info()["commit"],
        "toolchain": toolchain(),
        "command_line": [sys.executable, sys.argv[0], *sys.argv[1:]],
        "files": files,
    }
    (snapshot_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--budget-tokens", type=int, default=4_000_000)
    parser.add_argument(
        "--reference-vocab-size", type=int, default=vs.REFERENCE_VOCAB_SIZE
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    log_handle = (run_dir / "logs" / "run.log").open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_handle)
    sys.stderr = Tee(sys.__stderr__, log_handle)

    print(f"[VocabScan] run_dir={run_dir}")
    print(f"[VocabScan] train_ratio={TRAIN_RATIO} val_ratio={VAL_RATIO}")

    records = vs.load_corpus()
    print(
        f"[VocabScan] loaded {len(records)} books: "
        f"{sum(r.role == 'base_train' for r in records)} base, "
        f"{sum(r.role == 'extra_train' for r in records)} extra, "
        f"{sum(r.role == 'test_ood' for r in records)} test"
    )
    integrity_initial = vs.held_out_integrity(records)
    print(f"[HeldOut] integrity recorded for ids {integrity_initial['held_out_ids']}")

    # --- Zero-line: eight base books, min_freq=3 must reproduce 10,624. -------
    base_records = [r for r in records if r.role == "base_train"]
    base_counter = vs.build_train_counter(base_records)
    ref_kept = vs.build_kept(base_counter, 3, None)
    ref_vocab_size = len(vs.SPECIAL_TOKENS) + len(ref_kept)
    ref_split_totals = {
        "train": sum(r.train_token_count for r in base_records),
        "test_id": sum(r.test_id_token_count for r in base_records),
        "test_ood": sum(
            r.full_token_count for r in records if r.role == "test_ood"
        ),
    }
    reference_pass = ref_vocab_size == args.reference_vocab_size
    reference: dict[str, object] = {
        "expected_vocab_size": args.reference_vocab_size,
        "actual_vocab_size": ref_vocab_size,
        "passes": reference_pass,
        "min_freq": 3,
        "stream": "eight base books, train slices only, config.BOOKS order",
        "split_totals_computed": ref_split_totals,
        "split_totals_recorded": vs.REFERENCE_SPLIT_TOKENS,
        "split_totals_match": ref_split_totals == vs.REFERENCE_SPLIT_TOKENS,
    }
    print(
        f"[ZeroLine] vocab_size={ref_vocab_size:,} "
        f"expected={args.reference_vocab_size:,} passes={reference_pass}"
    )
    print(f"[ZeroLine] split totals computed={ref_split_totals}")
    print(f"[ZeroLine] split totals recorded={vs.REFERENCE_SPLIT_TOKENS}")

    if not reference_pass:
        write_json(run_dir / "results" / "reference_check.json", reference)
        print(
            "[ZeroLine] FAIL: vocabulary size does not match the recorded "
            "reference. Stopping before the six-tier scan; inspect cleaning, "
            "tokenising, splitting and the min_freq boundary."
        )
        restore_stdio(log_handle)
        return 1

    # --- Full 38-book union stream and deterministic 4M subset. -------------
    full_counter = vs.build_train_counter(records)
    selected, subset_rows, excess = vs.select_subset(records, args.budget_tokens)
    selected_ids = {r.ebook_id for r in selected}
    subset_counter: Counter = Counter()
    for record in selected:
        subset_counter.update(record.train_tokens)

    full_train_tokens = sum(r.train_token_count for r in vs.train_records(records))
    subset_tokens = sum(r.train_token_count for r in selected)
    print(
        f"[Subset] budget={args.budget_tokens:,} selected={len(selected)} books "
        f"subset_tokens={subset_tokens:,} excess={excess:,} "
        f"token_share={vs.round4(subset_tokens / full_train_tokens)}"
    )

    tiers = [
        vs.evaluate_tier(spec, full_counter, records, subset_counter)
        for spec in vs.TIER_SPECS
    ]

    subset_info: dict[str, object] = {
        "budget_tokens": args.budget_tokens,
        "selection_rule": (
            "38 training books sorted by ebook_id ascending; whole-book "
            "accumulation of train-slice tokens; the book that first pushes the "
            "running total to >= budget_tokens is included, then selection "
            "stops. No randomness, no sampling, no partial book."
        ),
        "selected_ids": [r.ebook_id for r in selected],
        "books": subset_rows,
        "subset_tokens": subset_tokens,
        "excess_tokens": excess,
        "full_train_tokens": full_train_tokens,
        "subset_token_share_of_train_stream": vs.round4(
            subset_tokens / full_train_tokens
        ),
        "subset_distinct_raw_types": len(subset_counter),
        "per_tier": {
            tier["tier"]: {
                "D_real_types": tier["subset_unseen"]["D_real_types"],
                "D_per_vocab_size": tier["subset_unseen"]["D_per_vocab_size"],
                "D_per_real_types": tier["subset_unseen"]["D_per_real_types"],
                "D_with_specials": tier["subset_unseen"]["D_with_specials"],
                "D_with_specials_per_vocab_size": tier["subset_unseen"][
                    "D_with_specials_per_vocab_size"
                ],
                "subset_vocab_types_covered": tier["subset_unseen"][
                    "subset_vocab_types_covered"
                ],
                "softmax_mass": tier["softmax_mass"],
            }
            for tier in tiers
        },
    }

    methodology: dict[str, object] = {
        "cleaning": "nwlm.data.clean_gutenberg_text",
        "tokenising": "nwlm.data.tokenize; TOKEN_RE splits punctuation into "
        "independent tokens; every match is lowercased",
        "split": (
            "per book: train = tokens[:int(len(tokens) * TRAIN_RATIO)]; "
            "Test-ID = tokens[int(len(tokens) * (TRAIN_RATIO + VAL_RATIO)):] "
            "for the eight base books; Test-OOD = full tokens of the two test "
            "books. Books are split individually, never after concatenation."
        ),
        "vocabulary": (
            "Counter over the 38-book train stream; keep count >= min_freq; "
            "itos = ['<pad>', '<unk>'] + kept; kept follows Counter.most_common() "
            "(frequency descending; ties by first appearance in the fixed "
            "stream). Tier 6 applies a deterministic hard cutoff to 16,000 total "
            "classes (15,998 real types) on the min_freq=5 list, cutting ties by "
            "most_common order."
        ),
        "oov_rule": "OOV = token absent from stoi; encode maps it to <unk>, matching nwlm.data._oov_stats.",
        "token_stream_order": {
            "base_books_config_order": vs.BASE_IDS,
            "extra_books_ascending_id": sorted(vs.EXTRA_IDS),
            "test_books": vs.TEST_IDS,
        },
        "softmax_mass": {
            "sigma": vs.round4(vs.LOGIT_STD),
            "weight_bound": vs.round4(vs.WEIGHT_BOUND),
            "weight_element_std": vs.round4(vs.WEIGHT_STD),
            "fan_in": vs.HIDDEN_DIM,
            "measured_untied_logit_std": vs.MEASURED_UNTIED_LOGIT_STD,
            "theoretical_to_measured_ratio": vs.round4(
                vs.LOGIT_STD / vs.MEASURED_UNTIED_LOGIT_STD
            ),
            "formula_expectation": "E[sum_{i in S} p_i] = D / V under exchangeable symmetric init.",
            "formula_upper_bound": (
                "mass_S <= D*e^b / (D*e^b + (V-D)*e^-b), with b = k*sigma; "
                "reported for k=1 and k=3. Analytic bound, no sampling."
            ),
        },
    }

    scan_payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": iso_now(),
        "methodology": methodology,
        "reference_zero_line": reference,
        "corpus": {
            "base_ids": vs.BASE_IDS,
            "extra_ids": sorted(vs.EXTRA_IDS),
            "test_ids": vs.TEST_IDS,
            "full_train_tokens": full_train_tokens,
        },
        "tiers": tiers,
        "subset": subset_info,
    }

    write_json(run_dir / "results" / "vocab_scan.json", scan_payload)
    write_scan_csv(run_dir / "results" / "vocab_scan.csv", tiers)
    write_per_book_csv(run_dir / "results" / "per_book_tokens.csv", records, selected_ids)
    write_json(run_dir / "results" / "subset_4m.json", subset_info)

    # End-of-run held-out recheck: abort if any test book changed mid-run.
    integrity_final = vs.held_out_integrity(records)
    drifts = integrity_drift(integrity_initial, integrity_final)
    if drifts:
        raise RuntimeError(f"held-out file changed during the run; aborting: {drifts}")

    snapshot = write_code_snapshot(run_dir)

    root_manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": iso_now(),
        "git": git_info(),
        "toolchain": toolchain(),
        "command_line": [sys.executable, sys.argv[0], *sys.argv[1:]],
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "input_files": input_file_hashes(records),
        "methodology": methodology,
        "reference_zero_line": reference,
        "tier_parameters": vs.TIER_SPECS,
        "subset_rule": subset_info["selection_rule"],
        "held_out_integrity": integrity_final,
        "code_snapshot": {
            "snapshot_dir": "code_snapshot",
            "files": snapshot["files"],
        },
    }
    write_json(run_dir / "manifest.json", root_manifest)

    print("[Scan] tier summary:")
    for tier in tiers:
        print(
            f"  {tier['tier']:<22} V={tier['vocab_size']:>6,} "
            f"Test-ID OOV={tier['test_id']['oov_rate']:.4f} "
            f"Test-OOD OOV={tier['test_ood']['oov_rate']:.4f} "
            f"coverage={tier['train_stream']['token_coverage']:.4f} "
            f"D={tier['subset_unseen']['D_real_types']:,} "
            f"D/V={tier['subset_unseen']['D_per_vocab_size']:.4f} "
            f"mass1s={tier['softmax_mass']['upper_bound_1sigma']:.4f} "
            f"mass3s={tier['softmax_mass']['upper_bound_3sigma']:.4f}"
        )
    print(f"[Scan] artifacts written under {run_dir}")
    restore_stdio(log_handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
