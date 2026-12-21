"""Acceptance tests for the v2 surface -> lemma map run.

Reads ``runs/2026-12-03-lemma-map-v2`` produced by
``code/tools/build_lemma_map_v2.py``. Covers:

* vocabulary reconciliation: word map entries + non-word buckets = V;
* lemma ids contiguous and inside ``lemma_itos``;
* ``forms`` / ``sources`` aligned one-to-one with the surface map;
* non-word types excluded from the lemma head;
* coverage reconciliation: admitted + degraded = word types, suffix
  breakdown sums match the degraded totals, multi + single = lemma size;
* two-build determinism recorded in ``coverage.json``.

The suite skips when the run directory has not been built yet.

Run::

    & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_lemma_map_v2.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
_RUN_DIR = _REPO_ROOT / "runs" / "2026-12-03-lemma-map-v2"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

pytestmark = pytest.mark.skipif(
    not (_RUN_DIR / "surface_to_lemma.json").exists(),
    reason="lemma-map-v2 run directory has not been built yet",
)


def _load() -> tuple[dict, dict]:
    product = json.loads(
        (_RUN_DIR / "surface_to_lemma.json").read_text(encoding="utf-8")
    )
    coverage = json.loads((_RUN_DIR / "coverage.json").read_text(encoding="utf-8"))
    return product, coverage


def test_vocabulary_reconciliation():
    product, coverage = _load()
    bucket_total = sum(
        len(members) for members in product["special"]["buckets"].values()
    )
    assert len(product["map"]) + bucket_total == product["V"]
    assert coverage["vocab"]["word_types"] == len(product["map"])
    assert coverage["vocab"]["non_word_types"] == bucket_total
    assert coverage["vocab"]["V"] == product["V"]


def test_lemma_ids_contiguous_and_known():
    product, _ = _load()
    lemma_ids = {int(v) for v in product["map"].values()}
    expected = set(range(len(product["lemma_itos"])))
    assert lemma_ids == expected
    for lemma_id in lemma_ids:
        assert 0 <= lemma_id < len(product["lemma_itos"])


def test_forms_and_sources_aligned_with_map():
    product, _ = _load()
    assert set(product["forms"]) == set(product["map"])
    assert set(product["sources"]) == set(product["map"])


def test_non_words_excluded_from_lemma_head():
    product, _ = _load()
    non_word = {
        token
        for members in product["special"]["buckets"].values()
        for token in members
    }
    surfaces = set()
    # The map records ids only; surfaces are recovered from the frozen vocab.
    vocab = json.loads(
        (_REPO_ROOT / "data" / "corpus" / "vocab_mf4.json").read_text(encoding="utf-8")
    )
    itos = vocab["itos"]
    for sid_str in product["map"]:
        surfaces.add(itos[int(sid_str)])
    assert not (surfaces & non_word)
    for lemma in product["lemma_itos"]:
        assert lemma not in non_word


def test_coverage_reconciliation():
    _, coverage = _load()
    wc = coverage["word_coverage"]
    assert wc["admitted_types"] + wc["degraded_identity_types"] == wc["word_types"]
    assert wc["different_lemma_types"] + wc["self_lemma_types"] == wc["word_types"]
    suffix = wc["degraded_suffix_breakdown"]
    assert sum(v["types"] for v in suffix.values()) == wc["degraded_identity_types"]
    assert sum(v["tokens"] for v in suffix.values()) == wc["degraded_tokens"]
    lv = coverage["lemma_vocab"]
    assert lv["multi_surface_lemmas"] + lv["single_surface_lemmas"] == lv["size"]


def test_determinism_recorded():
    _, coverage = _load()
    assert coverage["determinism"]["byte_identical"] is True
    assert (
        coverage["determinism"]["map_sha256_a"]
        == coverage["determinism"]["map_sha256_b"]
    )


def test_max_cluster_within_lemma_vocab():
    product, coverage = _load()
    max_cluster = coverage["lemma_vocab"]["max_cluster"]
    assert max_cluster["lemma"] in product["lemma_itos"]
    assert max_cluster["size"] == len(max_cluster["surfaces"]) or max_cluster[
        "size"
    ] >= len(max_cluster["surfaces"])
