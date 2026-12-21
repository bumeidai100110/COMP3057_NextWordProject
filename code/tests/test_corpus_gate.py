"""Fail-closed corpus gate tests (v2 40-book manifest arm).

Covers manifest validation, training-id blockers, subset schema validation,
author overlap reporting, the corpus contract check, and an end-to-end
``train.py --subset-file`` refusal that leaves no ``code_snapshot/`` behind.
All CPU; no training is started.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

REPO_ROOT = _CODE_DIR.parent

from nwlm.corpus_gate import (  # noqa: E402
    CorpusGateError,
    author_overlap_report,
    check_corpus_contract,
    check_training_ids,
    load_subset,
)


def _write_manifest(path: Path) -> Path:
    """Write a 40-book manifest matching the v2 schema."""
    books = [
        {
            "ebook_id": 145,
            "text_id": "pg145",
            "title": "Middlemarch",
            "author": "George Eliot",
            "role": "test",
            "tier": "extra",
            "tokens": 1200,
            "bytes": 2400,
            "sha256": "a" * 64,
            "path": "data/candidates/_cache/pg145.txt",
        },
        {
            "ebook_id": 153,
            "text_id": "pg153",
            "title": "Jude the Obscure",
            "author": "Thomas Hardy",
            "role": "test",
            "tier": "extra",
            "tokens": 1100,
            "bytes": 2200,
            "sha256": "b" * 64,
            "path": "data/candidates/_cache/pg153.txt",
        },
        {
            "ebook_id": 550,
            "text_id": "pg550",
            "title": "Silas Marner",
            "author": "George Eliot",
            "role": "train",
            "tier": "base",
            "tokens": 900,
            "bytes": 1800,
            "sha256": "c" * 64,
            "path": "data/books/pg550.txt",
        },
        {
            "ebook_id": 800,
            "text_id": "pg800",
            "title": "Far from the Madding Crowd",
            "author": "Thomas Hardy",
            "role": "train",
            "tier": "base",
            "tokens": 950,
            "bytes": 1900,
            "sha256": "d" * 64,
            "path": "data/books/pg800.txt",
        },
    ]
    next_id = 1000
    while len(books) < 40:
        books.append(
            {
                "ebook_id": next_id,
                "text_id": f"pg{next_id}",
                "title": f"Book {next_id}",
                "author": f"Author {next_id}",
                "role": "train",
                "tier": "base",
                "tokens": 500,
                "bytes": 1000,
                "sha256": "e" * 64,
                "path": f"data/books/pg{next_id}.txt",
            }
        )
        next_id += 1
    path.write_text(
        json.dumps({"schema_version": "2.0", "books": books}), encoding="utf-8"
    )
    return path


class TrainingIdGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest = _write_manifest(self.tmp / "manifest.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unknown_id_is_blocked_and_named(self) -> None:
        blockers = check_training_ids([999999], manifest_path=self.manifest)
        self.assertTrue(blockers)
        self.assertTrue(any("999999" in blocker for blocker in blockers))

    def test_test_role_id_is_blocked_with_title_author_and_reason(self) -> None:
        blockers = check_training_ids([145], manifest_path=self.manifest)
        self.assertTrue(blockers)
        text = "\n".join(blockers)
        self.assertIn("145", text)
        self.assertIn("Middlemarch", text)
        self.assertIn("test", text.lower())

    def test_train_ids_listed_in_manifest_pass(self) -> None:
        self.assertEqual(
            check_training_ids([550, 800], manifest_path=self.manifest), []
        )

    def test_missing_manifest_fails_closed(self) -> None:
        blockers = check_training_ids(
            [550], manifest_path=self.tmp / "does-not-exist.json"
        )
        self.assertTrue(blockers, "a missing manifest must block, not pass")

    def test_corrupt_manifest_fails_closed(self) -> None:
        bad = self.tmp / "corrupt.json"
        bad.write_text("{ this is not valid json", encoding="utf-8")
        blockers = check_training_ids([550], manifest_path=bad)
        self.assertTrue(blockers, "a corrupt manifest must block, not pass")

    def test_author_overlap_records_shared_authors_without_blocking(self) -> None:
        report = author_overlap_report([550, 800], manifest_path=self.manifest)
        self.assertIn("George Eliot", report["test_authors"])
        self.assertIn("Thomas Hardy", report["test_authors"])
        by_author = {entry["author"]: entry for entry in report["overlap"]}
        self.assertIn(145, by_author["George Eliot"]["test_ids"])
        self.assertIn(550, by_author["George Eliot"]["train_ids"])
        self.assertIn(153, by_author["Thomas Hardy"]["test_ids"])
        self.assertIn(800, by_author["Thomas Hardy"]["train_ids"])
        # The report is informational only: the same ids must still pass the gate.
        self.assertEqual(
            check_training_ids([550, 800], manifest_path=self.manifest), []
        )


class SubsetSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, payload: dict) -> Path:
        path = self.tmp / "subset.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_load_subset_rejects_bad_schema(self) -> None:
        cases = [
            {"manifest_sha256": "x"},  # missing ids
            {"ids": []},  # empty ids
            {"ids": [550, 550]},  # duplicate ids
            {"ids": ["550"]},  # non-integer id
        ]
        for payload in cases:
            with self.assertRaises(CorpusGateError):
                load_subset(self._write(payload))

    def test_load_subset_warns_without_sha256_but_does_not_block(self) -> None:
        subset = load_subset(self._write({"ids": [550]}))
        self.assertEqual(subset["ids"], [550])


class CorpusContractTests(unittest.TestCase):
    def test_mismatched_contract_blocks(self) -> None:
        # The pipeline now declares the v2 contract; any other required
        # contract must still be refused rather than silently passed. The
        # required value is injected explicitly so the test does not depend on
        # the archived v1 constant.
        blockers = check_corpus_contract(required="v1-8base-vocab")
        self.assertTrue(blockers, "a contract mismatch must block")
        self.assertIn("v2", "\n".join(blockers))

    def test_matching_contract_passes(self) -> None:
        self.assertEqual(check_corpus_contract(required="v2"), [])


class SubsetEndToEndTests(unittest.TestCase):
    """Subprocess launch of train.py --subset-file, refused before snapshot."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest = _write_manifest(self.tmp / "manifest.json")
        self.run_dir = (
            REPO_ROOT / "runs" / "tests" / f"corpus-gate-e2e-{uuid.uuid4().hex[:8]}"
        )

    def tearDown(self) -> None:
        if self.run_dir.exists():
            subprocess.run(
                ["pwsh", "-NoProfile", "-Command", f"Remove-Item -Recurse -Force '{self.run_dir}'"],
                capture_output=True,
                text=True,
            )
        self._tmp.cleanup()

    def test_subset_with_unknown_id_exits_two_without_snapshot(self) -> None:
        subset = self.tmp / "subset.json"
        subset.write_text(
            json.dumps({"ids": [999999], "manifest_sha256": "f" * 64}),
            encoding="utf-8",
        )
        results_dir = self.run_dir / "results"
        output_dir = self.run_dir / "checkpoints"

        env = dict(os.environ)
        env["COMP3057_CORPUS_MANIFEST"] = str(self.manifest)
        # Bypass the startup lease lock held by the test agent itself; the
        # corpus gate under test is what must decide the refusal here.
        env["NWLM_RUN_FORCE"] = "1"

        proc = subprocess.run(
            [
                sys.executable,
                str(_CODE_DIR / "train.py"),
                "--subset-file",
                str(subset),
                "--variant",
                "both",
                "--output-dir",
                str(output_dir),
                "--results-dir",
                str(results_dir),
                "--data-dir",
                str(REPO_ROOT / "data" / "books"),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

        self.assertEqual(proc.returncode, 2, msg=f"stderr:\n{proc.stderr}")
        # The unknown id must be named, and it must surface before any later
        # blocker: check_training_ids runs first in the gate chain.
        self.assertIn("999999", proc.stderr)
        contract_pos = (
            proc.stderr.index("corpus contract")
            if "corpus contract" in proc.stderr
            else len(proc.stderr)
        )
        self.assertLess(proc.stderr.index("999999"), contract_pos)
        self.assertFalse(
            (self.run_dir / "code_snapshot").exists(),
            "a refused run must not write code_snapshot/",
        )


if __name__ == "__main__":
    unittest.main()
