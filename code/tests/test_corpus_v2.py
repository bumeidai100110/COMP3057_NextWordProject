"""v2 corpus pipeline tests.

The first five cases build a small synthetic manifest (five train books, one
test book) inside a temporary directory, so they never touch the real 40-book
corpus. The sixth case is an end-to-end ``train.py --dry-run`` against the real
manifest and the frozen mf=3 vocabulary; it only reads files and does not train.
"""

from __future__ import annotations

import json
import os
import re
import shutil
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

from nwlm.config import Config  # noqa: E402
from nwlm.corpus import Corpus  # noqa: E402
from nwlm.data import (  # noqa: E402
    Vocabulary,
    prepare_data_v2,
)
from nwlm.errors import DataError  # noqa: E402

TRAIN_IDS = [1001, 1002, 1003, 1004, 1005]
TEST_ID = 2001
SENTINEL = "zzqsentinel"

REAL_MANIFEST = REPO_ROOT / "data" / "corpus" / "manifest_v2.json"
REAL_SUBSET = REPO_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
REAL_VOCAB = REPO_ROOT / "data" / "corpus" / "vocab_mf4.json"
REPORT_PATH = (
    REPO_ROOT / "runs" / "2026-12-03-corpus-vocab" / "vocab_report.json"
)

_BASE = [
    "the", "old", "man", "and", "the", "sea",
    "chapter", "one", "house", "window",
]


def _book_text(ebook_id: int) -> str:
    words = _BASE * 4 + [f"mark{ebook_id}"] * 3
    return " ".join(words)


def _write_synthetic_corpus(tmp: Path) -> Path:
    """Write five train books and one test book; return the manifest path."""
    books = []
    for ebook_id in TRAIN_IDS:
        (tmp / f"pg{ebook_id}.txt").write_text(
            _book_text(ebook_id), encoding="utf-8"
        )
        books.append(
            {
                "ebook_id": ebook_id,
                "text_id": f"pg{ebook_id}",
                "title": f"Train {ebook_id}",
                "author": f"Author {ebook_id}",
                "role": "train",
                "tier": "base",
                "tokens": 0,
                "bytes": 0,
                "sha256": "",
                "path": f"pg{ebook_id}.txt",
            }
        )
    (tmp / f"pg{TEST_ID}.txt").write_text(
        " ".join(_BASE * 2 + [SENTINEL] * 5), encoding="utf-8"
    )
    books.append(
        {
            "ebook_id": TEST_ID,
            "text_id": f"pg{TEST_ID}",
            "title": "Test Book",
            "author": "Test Author",
            "role": "test",
            "tier": "extra",
            "tokens": 0,
            "bytes": 0,
            "sha256": "",
            "path": f"pg{TEST_ID}.txt",
        }
    )
    manifest = {"schema_version": "2.0", "counts": {}, "books": books}
    manifest_path = tmp / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return manifest_path


def _freeze_synthetic_vocab(corpus: Corpus, tmp: Path, min_freq: int = 1) -> Path:
    tokens: list[str] = []
    for book in corpus.train_books:
        tokens.extend(corpus.read_tokens(book))
    vocab = Vocabulary(tokens, min_freq=min_freq)
    payload = {
        "schema_version": "1.0",
        "min_freq": min_freq,
        "V": vocab.vocab_size,
        "corpus_tokens": len(tokens),
        "corpus_books": len(corpus.train_books),
        "manifest_sha256": corpus.manifest_sha256,
        "manifest_path": "manifest.json",
        "itos": vocab.itos,
        "token_counts": vocab.token_counts.tolist(),
        "stoi_hash": "synthetic",
        "generated_at": "2026-12-03T10:00:00+08:00",
    }
    out = tmp / "vocab.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out


def _make_config(
    manifest_path: Path,
    vocab_path: Path,
    subset_file: Path | None = None,
) -> Config:
    return Config(
        corpus_manifest=manifest_path,
        vocab_file=vocab_path,
        subset_file=subset_file,
        min_freq=1,
    )


class SyntheticCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.manifest_path = _write_synthetic_corpus(self.tmp)
        self.corpus = Corpus.load(self.manifest_path, root=self.tmp)
        self.vocab_path = _freeze_synthetic_vocab(self.corpus, self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _prepare(self, subset_file: Path | None = None):
        cfg = _make_config(self.manifest_path, self.vocab_path, subset_file)
        return prepare_data_v2(cfg, verbose=False, root=self.tmp)

    def test_train_stream_excludes_test_book_tokens(self) -> None:
        data = self._prepare()
        for segment in (
            *data.train_segments,
            *data.val_segments,
            *data.test_id_segments,
        ):
            self.assertNotIn(SENTINEL, segment.raw)
        self.assertIn(SENTINEL, [t for s in data.test_ood_segments for t in s.raw])

    def test_split_positioning_and_test_id_covers_all_train_books(self) -> None:
        data = self._prepare()
        by_id = {segment.book_id: segment for segment in data.train_segments}
        val_by_id = {segment.book_id: segment for segment in data.val_segments}

        for ebook_id in TRAIN_IDS:
            full = self.corpus.read_tokens(self.corpus.book(ebook_id))
            train_end = int(len(full) * 0.8)
            val_end = int(len(full) * 0.9)
            self.assertEqual(by_id[ebook_id].raw, full[:train_end])
            self.assertEqual(val_by_id[ebook_id].raw, full[train_end:val_end])
            # No positional overlap: train then val reproduce the first 90%.
            self.assertEqual(by_id[ebook_id].raw + val_by_id[ebook_id].raw, full[:val_end])

        test_id_ids = {segment.book_id for segment in data.test_id_segments}
        self.assertEqual(test_id_ids, set(TRAIN_IDS))

    def test_subset_restricts_train_val_but_keeps_test_id(self) -> None:
        full = self._prepare()

        subset = self.tmp / "subset.json"
        subset.write_text(
            json.dumps({"ids": [1001, 1002], "manifest_sha256": self.corpus.manifest_sha256}),
            encoding="utf-8",
        )
        selected = self._prepare(subset_file=subset)

        self.assertEqual(
            {s.book_id for s in selected.train_segments}, {1001, 1002}
        )
        self.assertEqual(
            {s.book_id for s in selected.val_segments}, {1001, 1002}
        )

        full_test_id = [t for s in full.test_id_segments for t in s.raw]
        selected_test_id = [t for s in selected.test_id_segments for t in s.raw]
        self.assertEqual(selected_test_id, full_test_id)

    def test_vocab_excludes_test_book_tokens(self) -> None:
        data = self._prepare()
        self.assertNotIn(SENTINEL, data.vocab.stoi)

    def test_frozen_vocab_fail_closed(self) -> None:
        # Missing frozen file: refuse to start, no silent rebuild.
        missing = self.tmp / "missing-vocab.json"
        cfg = Config(
            corpus_manifest=self.manifest_path,
            vocab_file=missing,
            min_freq=1,
        )
        with self.assertRaises(DataError):
            prepare_data_v2(cfg, verbose=False)

        # Wrong manifest sha256: refuse to start.
        bad = self.tmp / "bad-vocab.json"
        bad.write_text(
            json.dumps(
                {
                    "min_freq": 1,
                    "V": 1,
                    "manifest_sha256": "0" * 64,
                    "itos": ["<pad>", "<unk>"],
                    "token_counts": [0, 0],
                }
            ),
            encoding="utf-8",
        )
        cfg = Config(
            corpus_manifest=self.manifest_path,
            vocab_file=bad,
            min_freq=1,
        )
        with self.assertRaises(DataError):
            prepare_data_v2(cfg, verbose=False)


class DryRunEndToEndTests(unittest.TestCase):
    """Subprocess dry-run against the real 40-book manifest (read-only)."""

    def test_dry_run_reports_five_statistics(self) -> None:
        run_dir = REPO_ROOT / "runs" / "tests" / f"dry-run-{uuid.uuid4().hex[:8]}"
        try:
            env = dict(os.environ)
            env["NWLM_RUN_FORCE"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_CODE_DIR / "train.py"),
                    "--dry-run",
                    "--subset-file",
                    str(REAL_SUBSET),
                    "--corpus-manifest",
                    str(REAL_MANIFEST),
                    "--vocab-file",
                    str(REAL_VOCAB),
                    "--min-freq",
                    "4",
                    "--output-dir",
                    str(run_dir / "checkpoints"),
                    "--results-dir",
                    str(run_dir / "results"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=180,
            )
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")

        expected_labels = [
            "train_tokens",
            "val_tokens",
            "test_id_tokens",
            "test_ood_tokens",
            "V",
        ]
        captured: dict[str, int] = {}
        for label in expected_labels:
            match = re.search(rf"{label}:\s*(\d+)", proc.stdout)
            self.assertIsNotNone(match, f"missing {label} in stdout")
            captured[label] = int(match.group(1))

        self.assertEqual(captured["test_ood_tokens"], 554267)
        self.assertEqual(captured["V"], 28181)
        # Test-ID is the full 38-book 10% tail; per-book floor truncation moves
        # the total by only a handful of tokens against the 826,124 estimate.
        self.assertAlmostEqual(captured["test_id_tokens"], 826124, delta=200)


class FrozenVocabConsistencyTests(unittest.TestCase):
    """Cross-check the frozen vocabularies against the archived report."""

    def test_mf3_frozen_vocab_matches_report(self) -> None:
        mf3_path = REPO_ROOT / "data" / "corpus" / "vocab_mf3.json"
        if not mf3_path.exists():
            self.skipTest("mf3 frozen vocabulary not archived")
        mf3 = json.loads(mf3_path.read_text(encoding="utf-8"))
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        reported = next(level for level in report["levels"] if level["min_freq"] == 3)
        self.assertEqual(mf3["V"], reported["V"])
        self.assertEqual(mf3["V"], 31974)

    def test_mf4_frozen_vocab_reconciles_to_parameter_formulas(self) -> None:
        mf4 = json.loads(REAL_VOCAB.read_text(encoding="utf-8"))
        self.assertEqual(mf4["V"], 28181)
        fixed_non_vocab = 2_236_673
        self.assertEqual(mf4["V"] * 513 + fixed_non_vocab, 16_693_526)
        self.assertEqual(mf4["V"] * 257 + fixed_non_vocab, 9_479_190)


if __name__ == "__main__":
    unittest.main()
