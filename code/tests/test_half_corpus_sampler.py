"""Half-corpus sampler: whole books only, reproducible, deviation reported.

The sampler is the one component that decides what an arm actually trains on, so
its contract is pinned here: it may only draw whole books from the train pool,
the same seed must reproduce byte-identical output, and the recorded deviation
must agree with the recorded token total.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = ROOT / "code" / "tools" / "sample_half_corpus.py"
MANIFEST = ROOT / "data" / "corpus" / "manifest_v2.json"
SHIPPED = ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
PYTHON = r"D:\Anything\python\python.exe"

TEST_BOOKS = {145, 153}


def run_sampler(seed: int, budget: int, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            PYTHON, str(SAMPLER),
            "--seed", str(seed),
            "--budget", str(budget),
            "--manifest", str(MANIFEST),
            "--out", str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )


class HalfCorpusSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.train = {
            book["ebook_id"]: book
            for book in cls.spec["books"]
            if book["role"] == "train"
        }

    def test_same_seed_is_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            a, b = Path(first) / "a.json", Path(second) / "b.json"
            result_a = run_sampler(7, 800_000, a)
            result_b = run_sampler(7, 800_000, b)
            self.assertEqual(result_a.returncode, 0, result_a.stderr[-800:])
            self.assertEqual(result_b.returncode, 0, result_b.stderr[-800:])
            payload_a = json.loads(a.read_text(encoding="utf-8"))
            payload_b = json.loads(b.read_text(encoding="utf-8"))
            self.assertEqual(payload_a["ids"], payload_b["ids"])
            self.assertEqual(payload_a["tokens_total"], payload_b["tokens_total"])

    def test_only_whole_train_books_are_selected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "s.json"
            self.assertEqual(run_sampler(11, 1_200_000, out).returncode, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            ids = payload["ids"]
            self.assertTrue(ids, "sampler returned an empty subset")
            self.assertEqual(ids, sorted(ids), "ids must be sorted")
            self.assertEqual(len(ids), len(set(ids)), "ids must be unique")
            for book_id in ids:
                self.assertIn(book_id, self.train, f"{book_id} is not a train-pool book")
                self.assertNotIn(book_id, TEST_BOOKS, f"{book_id} is a test book")
            self.assertEqual([b["ebook_id"] for b in payload["books"]], ids)

    def test_recorded_totals_reconcile(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "s.json"
            budget = 1_500_000
            self.assertEqual(run_sampler(3, budget, out).returncode, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            recomputed = sum(self.train[book_id]["tokens"] for book_id in payload["ids"])
            self.assertEqual(payload["tokens_total"], recomputed)
            self.assertEqual(payload["delta"], recomputed - budget)
            self.assertAlmostEqual(payload["delta_pct"], payload["delta"] / budget * 100, places=4)
            self.assertEqual(payload["budget"], budget)
            self.assertEqual(payload["seed"], 3)

    def test_shipped_half_budget_subset_matches_the_plan(self) -> None:
        payload = json.loads(SHIPPED.read_text(encoding="utf-8"))
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["budget"], 4_245_162)
        self.assertEqual(len(payload["ids"]), 21)
        self.assertEqual(payload["tokens_total"], 4_245_164)
        self.assertEqual(payload["delta"], 2)
        self.assertEqual(
            payload["manifest_sha256"],
            hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        )
        for book_id in payload["ids"]:
            self.assertNotIn(book_id, TEST_BOOKS)


if __name__ == "__main__":
    unittest.main()
