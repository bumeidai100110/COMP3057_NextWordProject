"""Stage-1 diagnostics regression tests.

This test reads the JSON artifacts written by the diagnostics builders and
asserts that the recorded baselines still hold. It never trains, re-evaluates,
or writes into the canonical run. Every assertion prints its name and measured
value; a failed assertion records a diff detail and ends the process with
exit code 1.

Run (absolute interpreter required; the PATH ``python`` has no torch):

  & 'D:\\Anything\\python\\python.exe' code\\tests\\test_diagnostics.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
_DIAG_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "diagnostics"
_CANONICAL_RESULTS = _REPO_ROOT / "runs" / "2026-11-24-four-variant" / "results"
_REREVAL_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "reeval"

PROVENANCE_KEYS = {
    "git_commit",
    "git_dirty",
    "python_version",
    "torch_version",
    "device",
    "seed",
}
VARIANTS = ("basic", "attn", "copy", "both")

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one assertion.

    Args:
        name: Assertion identifier printed in the result line.
        ok: Whether the assertion held.
        detail: Measured value or diff shown next to the line.
    """
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load_json(path: Path) -> dict:
    """Load and parse a JSON file, raising with a clear message on failure."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    # --- A. Every diagnostics JSON parses and carries a provenance block. ---
    diag_files = (
        "corpus_vocab.json",
        "vocab_composition.json",
        "punct_word_split.json",
        "reeval_regression.json",
    )
    loaded: dict[str, dict] = {}
    for filename in diag_files:
        path = _DIAG_DIR / filename
        try:
            payload = load_json(path)
            loaded[filename] = payload
            check(f"json_parse::{filename}", path.exists(), str(path))
        except (OSError, json.JSONDecodeError) as error:
            check(f"json_parse::{filename}", False, repr(error))
            continue

        provenance = payload.get("provenance")
        check(
            f"provenance_present::{filename}",
            isinstance(provenance, dict) and bool(provenance),
            "provenance block must be a non-empty object",
        )
        if isinstance(provenance, dict):
            extra = set(provenance) - PROVENANCE_KEYS - {"git_available"}
            check(
                f"provenance_keys::{filename}",
                not extra,
                f"unexpected keys: {sorted(extra)}",
            )
            check(
                f"provenance_commit::{filename}",
                provenance.get("git_commit") == "322dd05",
                f"git_commit={provenance.get('git_commit')}",
            )

    corpus = loaded.get("corpus_vocab.json", {})
    composition = loaded.get("vocab_composition.json", {})
    punct = loaded.get("punct_word_split.json", {})
    regression = loaded.get("reeval_regression.json", {})

    # --- B. Corpus / vocabulary headline counts. ---
    checks_by_name = {entry["name"]: entry for entry in corpus.get("checks", [])}
    expected_counts = {
        "train_tokens": 983_219,
        "train_word_tokens": 820_151,
        "train_punct_tokens": 163_068,
        "train_punct_ratio": 0.1659,
        "min_freq": 3,
        "context_len": 32,
        "test_id_targets": 122_650,
        "test_ood_oov": 14_709,
    }
    for name, expected in expected_counts.items():
        entry = checks_by_name.get(name)
        actual = entry["actual"] if entry else None
        check(
            f"corpus_count::{name}",
            entry is not None and actual == expected,
            f"expected={expected} actual={actual}",
        )

    specials = {item["token"]: item["id"] for item in corpus.get("specials", [])}
    check(
        "special_tokens",
        specials.get("<pad>") == 0 and specials.get("<unk>") == 1,
        f"specials={specials}",
    )

    datasets = corpus.get("dataset_samples", {})
    check(
        "dataset_samples::test_id",
        datasets.get("test_id") == 122_650,
        f"test_id={datasets.get('test_id')}",
    )
    check(
        "dataset_samples::test_ood",
        datasets.get("test_ood") == 325_122,
        f"test_ood={datasets.get('test_ood')}",
    )

    # --- C. Vocabulary composition and boundary words. ---
    counts = composition.get("counts", {})
    check(
        "composition_counts",
        counts.get("word_types") == 10_611
        and counts.get("punct_types") == 11
        and counts.get("special_types") == 2
        and counts.get("total") == 10_624,
        f"counts={counts}",
    )

    expected_oov = {"156", "lvi", "luckiest", "retains"}
    boundary = composition.get("boundary_words", {})
    for word, record in boundary.items():
        if word in expected_oov:
            check(
                f"boundary_oov::{word}",
                record["in_vocab"] is False and record["id"] is None,
                f"record={record}",
            )
        else:
            check(
                f"boundary_in_vocab::{word}",
                record["in_vocab"] is True
                and isinstance(record["id"], int)
                and isinstance(record["frequency"], int)
                and record["frequency"] >= 0,
                f"record={record}",
            )

    # --- D. Punctuation / word split evidence. ---
    totals = punct.get("word_target_totals", {})
    check(
        "word_target_total::test_id",
        totals.get("test_id", {}).get("n") == 102_174,
        f"n={totals.get('test_id', {}).get('n')}",
    )
    check(
        "word_target_total::test_ood",
        totals.get("test_ood", {}).get("n") == 270_385,
        f"n={totals.get('test_ood', {}).get('n')}",
    )

    punct_basic = punct.get("basic_test_id_punct", {})
    check(
        "punct_subset::n",
        punct_basic.get("n") == 20_476,
        f"n={punct_basic.get('n')}",
    )
    check(
        "punct_subset::top1_share",
        abs(punct_basic.get("top1_hit_share", 0.0) - 0.3726) <= 1e-3,
        f"share={punct_basic.get('top1_hit_share')}",
    )

    retained = {entry["metric"]: entry["verdict"] for entry in punct.get("baseline_checks", [])}
    check(
        "punct_check::word_loss",
        retained.get("word_loss_nats") == "PASS",
        f"verdict={retained.get('word_loss_nats')}",
    )
    check(
        "punct_check::word_perplexity",
        retained.get("word_perplexity") == "PASS",
        f"verdict={retained.get('word_perplexity')}",
    )
    check(
        "punct_check::punct_loss_retained_fail",
        retained.get("punct_loss_nats") == "FAIL",
        "The 2.0083 vs 2.0081 nats mismatch must stay recorded, not be rounded away.",
    )
    check(
        "punct_check::punct_top1",
        retained.get("punct_top1") == "PASS",
        f"verdict={retained.get('punct_top1')}",
    )
    check(
        "punct_check::punct_top1_share",
        retained.get("punct_top1_share") == "PASS",
        f"verdict={retained.get('punct_top1_share')}",
    )

    # --- E. Re-evaluation regression against the canonical metrics. ---
    check(
        "regression::failure_list_empty",
        regression.get("failures", []) == [],
        f"failures={regression.get('failures')}",
    )

    for variant in VARIANTS:
        block = regression["variants"][variant]
        check(
            f"regression::parameters::{variant}",
            block["parameters"]["verdict"] == "PASS",
            f"old={block['parameters']['old']} new={block['parameters']['new']}",
        )
        for split in ("test_id", "test_ood"):
            word = block[split]["word_target"]
            for field in ("n", "loss", "perplexity", "top1", "top5"):
                check(
                    f"regression::{variant}.{split}.{field}",
                    word[field]["verdict"] == "PASS",
                    f"old={word[field].get('old')} new={word[field].get('new')}",
                )
        coverage = block["freq_coverage"]
        check(
            f"regression::coverage::{variant}",
            coverage["covered"] == 122_650 and coverage["total"] == 122_650,
            f"coverage={coverage}",
        )

    for row in regression.get("brief_baselines", []):
        check(
            f"brief_baseline::{row['variant']}.{row['metric']}",
            row["verdict"] == "PASS",
            f"expected={row['expected']} actual={row['actual']}",
        )

    check(
        "regression::vocab_message_logged",
        regression.get("vocab_verification", {}).get("message_found") is True,
        "Expected stdout message: vocabulary verified against checkpoint",
    )

    # --- F. Canonical run directory must carry no working-tree changes. ---
    git_result = subprocess.run(
        ["git", "status", "--short", "--", "runs/2026-11-24-four-variant"],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    canonical_dirty = git_result.stdout.strip()
    check(
        "canonical_run::untouched",
        canonical_dirty == "",
        f"git status output={canonical_dirty!r}",
    )

    # --- G. Parameters agree between old and new metrics files. ---
    for variant in VARIANTS:
        old = load_json(_CANONICAL_RESULTS / f"{variant}_metrics.json")
        new = load_json(_REREVAL_DIR / f"{variant}_metrics.json")
        check(
            f"parameters_crosscheck::{variant}",
            old["parameters"] == new["parameters"],
            f"old={old['parameters']} new={new['parameters']}",
        )

    print("=" * 78)
    if failures:
        print(f"DIAGNOSTIC TEST FAILED: {len(failures)} assertion(s): {failures}")
        return 1
    print("ALL DIAGNOSTIC ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
