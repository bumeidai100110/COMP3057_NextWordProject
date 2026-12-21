"""Fail-closed held-out separation tests for the vocabulary scanner.

The guard reads the authoritative held-out list from
``data/candidates/curated_38.json`` (ebook ids 105 and 1400) and must reject
any record that places a held-out book in the training/counting stream or in
the Test-ID split input set. Synthetic in-memory records are used; no corpus
file is read and no GPU or training step runs.

Run::

    & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_vocab_scan_held_out.py -q
"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm import vocab_scan as vs  # noqa: E402


def _record(ebook_id: int, role: str) -> vs.BookRecord:
    return vs.BookRecord(
        ebook_id=ebook_id,
        title=f"pg{ebook_id}",
        author="test",
        source="synthetic",
        role=role,
        path=Path(f"pg{ebook_id}.txt"),
    )


def _clean_records() -> list[vs.BookRecord]:
    return [
        _record(1342, "base_train"),
        _record(27, "extra_train"),
        _record(105, "test_ood"),
        _record(1400, "test_ood"),
    ]


class HeldOutSeparationTests(unittest.TestCase):
    def test_curated_held_out_ids_are_105_and_1400(self):
        self.assertEqual(vs.read_held_out_ids(), {105, 1400})

    def test_clean_separation_passes_counter_build(self):
        records = _clean_records()
        vs.validate_held_out_separation(records)
        counter = vs.build_train_counter(records)
        self.assertIsInstance(counter, Counter)

    def test_held_out_in_train_stream_is_rejected(self):
        records = _clean_records()
        records.append(_record(105, "extra_train"))
        with self.assertRaises(vs.HeldOutLeakError) as ctx:
            vs.validate_held_out_separation(records)
        self.assertIn("105", str(ctx.exception))

    def test_held_out_reaches_counter_only_after_validation(self):
        records = _clean_records()
        records.append(_record(105, "extra_train"))
        with self.assertRaises(vs.HeldOutLeakError) as ctx:
            vs.build_train_counter(records)
        self.assertIn("105", str(ctx.exception))

    def test_held_out_in_test_id_input_is_rejected(self):
        records = [_record(105, "base_train"), _record(1400, "test_ood")]
        with self.assertRaises(vs.HeldOutLeakError) as ctx:
            vs.validate_held_out_separation(records)
        self.assertIn("105", str(ctx.exception))

    def test_other_held_out_id_is_rejected_too(self):
        records = _clean_records()
        records.append(_record(1400, "extra_train"))
        with self.assertRaises(vs.HeldOutLeakError) as ctx:
            vs.validate_held_out_separation(records)
        self.assertIn("1400", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
