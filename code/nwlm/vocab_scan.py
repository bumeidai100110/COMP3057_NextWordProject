"""Deterministic 38-book union vocabulary scale scanner (statistics only).

This module performs corpus-side vocabulary curation analysis. It never trains
a model, starts a GPU process, locks the GPU clock, or samples randomly. Every
count reuses the canonical pipeline from :mod:`nwlm.data` and :mod:`nwlm.config`
so the numbers match the training contract exactly:

* cleaning: :func:`nwlm.data.clean_gutenberg_text` strips the Gutenberg
  header/footer, illustration blocks and normalises quotes/dashes/ellipsis;
* tokenising: :func:`nwlm.data.tokenize` applies ``TOKEN_RE`` and lowercases
  every match; punctuation becomes its own token;
* split: per book, ``train = tokens[:int(len(tokens) * TRAIN_RATIO)]`` and the
  Test-ID slice is ``tokens[int(len(tokens) * (TRAIN_RATIO + VAL_RATIO)):]``;
  books are split individually, never after concatenation;
* vocabulary: ``Counter`` over the union train stream, types with
  ``count >= min_freq`` kept in ``Counter.most_common()`` order (frequency
  descending; ties follow first appearance), ``itos = ["<pad>", "<unk>"] +
  kept``, matching :class:`nwlm.data.Vocabulary`.

The eight base books follow ``config.BOOKS`` order; the thirty extra books are
streamed in ascending ``ebook_id`` order. The two test books never enter the
vocabulary or any training statistic; they are counted only for Test-OOD OOV.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import BOOKS, TRAIN_RATIO, VAL_RATIO
from .data import clean_gutenberg_text, tokenize

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOKS_DIR = REPO_ROOT / "data" / "books"
CANDIDATES_DIR = REPO_ROOT / "data" / "candidates"
CACHE_DIR = CANDIDATES_DIR / "_cache"
MANIFEST_CSV = CANDIDATES_DIR / "manifest.csv"
CURATED_JSON = CANDIDATES_DIR / "curated_38.json"

# Eight base training books, in config.BOOKS order.
BASE_IDS = [book.book_id for book in BOOKS if book.role == "train"]
# Two held-out test books; never part of the vocabulary or training stream.
TEST_IDS = [book.book_id for book in BOOKS if book.role == "test"]
# Thirty extra training books, listed in the task order; the stream uses the
# ascending ebook_id order recorded in the run manifest.
EXTRA_IDS = [
    969, 2432, 3166, 2860, 5140, 4537, 145, 507, 40882, 7469,
    1709, 4313, 4301, 4526, 41286, 28629, 29890, 27, 110, 153,
    3044, 599, 7467, 1438, 7893, 1895, 43092, 3067, 2870, 4412,
]

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN)

# --- Output-head initialization constants (untied Linear 256 -> V) ---------
# nn.Linear.reset_parameters uses kaiming_uniform_(weight, a=sqrt(5)).
# fan_in = hidden_dim = 256; the uniform bound is
#   sqrt(6 / ((1 + a^2) * fan_in)) = sqrt(6 / (6 * 256)) = 1/16 = 0.0625.
HIDDEN_DIM = 256
KAIMING_A_SQUARED = 5.0
WEIGHT_BOUND = math.sqrt(6.0 / ((1.0 + KAIMING_A_SQUARED) * HIDDEN_DIM))
WEIGHT_STD = WEIGHT_BOUND / math.sqrt(3.0)
# For a unit-variance hidden state, a logit is a dot product over fan_in
# elements, so logit std = weight element std * sqrt(fan_in).
LOGIT_STD = WEIGHT_STD * math.sqrt(HIDDEN_DIM)
# Measured untied logit std on the fixed probe, report/A1_INCIDENT_AUDIT.md
# section 6 (V=10,624, H=256, seed 42). Kept as a cross-check against the
# theoretical LOGIT_STD above.
MEASURED_UNTIED_LOGIT_STD = 0.575524

# Zero-line reference recorded in README.md and the canonical run logs.
REFERENCE_VOCAB_SIZE = 10_624
REFERENCE_SPLIT_TOKENS = {"train": 983_219, "test_id": 122_906, "test_ood": 325_186}


@dataclass
class BookRecord:
    """One loaded book with its canonical train / Test-ID slices."""

    ebook_id: int
    title: str
    author: str
    source: str
    role: str
    path: Path
    tokens: list[str] = field(default_factory=list)
    train_tokens: list[str] = field(default_factory=list)
    test_id_tokens: list[str] = field(default_factory=list)

    @property
    def full_token_count(self) -> int:
        return len(self.tokens)

    @property
    def train_token_count(self) -> int:
        return len(self.train_tokens)

    @property
    def test_id_token_count(self) -> int:
        return len(self.test_id_tokens)


def _read_manifest_meta() -> dict[int, dict[str, str]]:
    """Read title/author rows from data/candidates/manifest.csv."""

    meta: dict[int, dict[str, str]] = {}
    if MANIFEST_CSV.exists():
        with MANIFEST_CSV.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    meta[int(row["ebook_id"])] = row
                except (KeyError, ValueError):
                    continue
    return meta


def _load_tokens(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return tokenize(clean_gutenberg_text(raw))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HeldOutLeakError(ValueError):
    """Raised fail-closed when a held-out book reaches a counting split."""


class HeldOutIntegrityError(ValueError):
    """Raised fail-closed when a held-out file disagrees with its baseline."""


def _read_curated() -> dict[str, object]:
    if not CURATED_JSON.exists():
        raise FileNotFoundError(f"curated corpus manifest missing: {CURATED_JSON}")
    return json.loads(CURATED_JSON.read_text(encoding="utf-8"))


def read_held_out_ids() -> set[int]:
    """Held-out ebook ids from ``data/candidates/curated_38.json``.

    The guard does not trust the role labels attached to records; it reads this
    curated manifest as the authoritative held-out list.
    """

    curated = _read_curated()
    entries = curated.get("held_out", [])
    ids = {int(entry["ebook_id"]) for entry in entries}
    if not ids:
        raise HeldOutLeakError(
            "curated_38.json lists no held_out ebook ids; refusing to run."
        )
    return ids


def validate_held_out_separation(records: list[BookRecord]) -> None:
    """Fail-closed check: no held-out id reaches train, Counter or Test-ID sets.

    The two held-out books may be read in full for Test-OOD OOV counting, but
    their tokens must never enter the Counter, the training stream, validation,
    or the Test-ID split. Raises :class:`HeldOutLeakError` naming the offending
    ebook id on any leak.
    """

    held = read_held_out_ids()
    train_ids = [
        record.ebook_id
        for record in records
        if record.role in ("base_train", "extra_train")
    ]
    leaked_train = sorted(set(train_ids) & held)
    if leaked_train:
        raise HeldOutLeakError(
            f"held-out ebook_id(s) {leaked_train} entered the training/counting "
            "stream; held-out tokens must never reach the Counter, train stream, "
            "validation or Test-ID split."
        )
    test_id_inputs = [
        record.ebook_id for record in records if record.role == "base_train"
    ]
    leaked_id_split = sorted(set(test_id_inputs) & held)
    if leaked_id_split:
        raise HeldOutLeakError(
            f"held-out ebook_id(s) {leaked_id_split} appears in the Test-ID "
            "split input set; held-out books must not contribute id-split segments."
        )


def _file_integrity(path: Path) -> dict[str, object]:
    stat = path.stat()
    mtime_utc = datetime.fromtimestamp(stat.st_mtime, UTC)
    return {
        "sha256": _sha256_file(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "mtime_utc": mtime_utc.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z",
        "mtime_local": datetime.fromtimestamp(stat.st_mtime).isoformat(
            timespec="seconds"
        ),
    }


# Baseline fields carried by curated_38.json held_out entries, in comparison order.
_BASELINE_FIELDS = ("sha256", "bytes", "mtime_utc")


def held_out_integrity(records: list[BookRecord]) -> dict[str, object]:
    """Record sha256 / bytes / mtime for every held-out book.

    If ``curated_38.json`` carries a sha256/bytes/mtime_utc baseline for a
    held-out book, observed values are compared field by field; any present
    baseline field that disagrees raises :class:`HeldOutIntegrityError`
    fail-closed. Both observed and baseline values are recorded in the result.
    """

    held = read_held_out_ids()
    curated = _read_curated()
    baseline_by_id: dict[int, dict[str, object]] = {}
    for entry in curated.get("held_out", []):
        baseline_by_id[int(entry["ebook_id"])] = {
            "sha256": entry.get("sha256"),
            "bytes": entry.get("bytes"),
            "mtime_utc": entry.get("mtime_utc"),
        }
    observed_by_id = {
        record.ebook_id: record
        for record in records
        if record.role == "test_ood"
    }
    books: list[dict[str, object]] = []
    all_match = True
    for ebook_id in sorted(held):
        record = observed_by_id.get(ebook_id)
        if record is None:
            raise HeldOutLeakError(
                f"held-out book {ebook_id} is missing from the loaded records."
            )
        observed = _file_integrity(record.path)
        baseline = baseline_by_id.get(ebook_id, {})
        baseline_present = any(
            baseline.get(field_name) is not None for field_name in _BASELINE_FIELDS
        )
        mismatches: list[str] = []
        for field_name in _BASELINE_FIELDS:
            base_value = baseline.get(field_name)
            if base_value is not None and base_value != observed[field_name]:
                mismatches.append(field_name)
        matches_baseline = not mismatches
        all_match = all_match and matches_baseline
        if baseline_present and not matches_baseline:
            raise HeldOutIntegrityError(
                f"held-out book {ebook_id} disagrees with curated baseline on "
                f"{mismatches}; observed={observed} baseline={baseline}"
            )
        books.append(
            {
                "ebook_id": ebook_id,
                "path": record.path.relative_to(REPO_ROOT).as_posix(),
                "observed": observed,
                "baseline": baseline,
                "baseline_present": baseline_present,
                "matches_baseline": matches_baseline,
            }
        )
    return {
        "held_out_ids": sorted(held),
        "books": books,
        "matches_baseline": all_match,
    }


def load_corpus() -> list[BookRecord]:
    """Load the 8 base books, 30 extra books and 2 test books.

    Returns records in vocabulary-stream order: base books in ``config.BOOKS``
    order, then extra books in ascending ``ebook_id`` order, then the two test
    books. Raises ``FileNotFoundError`` if any required plain-text file is
    missing.
    """

    meta = _read_manifest_meta()
    registry = {book.book_id: book for book in BOOKS}
    records: list[BookRecord] = []

    def add(ebook_id: int, source: str, role: str, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"required book file missing: {path}")
        book = registry.get(ebook_id)
        row = meta.get(ebook_id, {})
        title = (book.title if book else None) or row.get("title") or f"pg{ebook_id}"
        author = (book.author if book else None) or row.get("author") or "unknown"
        tokens = _load_tokens(path)
        record = BookRecord(
            ebook_id=ebook_id,
            title=title,
            author=author,
            source=source,
            role=role,
            path=path,
            tokens=tokens,
        )
        if role in ("base_train", "extra_train"):
            train_end = int(len(tokens) * TRAIN_RATIO)
            val_end = int(len(tokens) * (TRAIN_RATIO + VAL_RATIO))
            record.train_tokens = tokens[:train_end]
            if role == "base_train":
                record.test_id_tokens = tokens[val_end:]
        # Test-OOD books keep no train or Test-ID slice: they never enter the
        # vocabulary or any training statistic.
        records.append(record)

    for ebook_id in BASE_IDS:
        add(ebook_id, "books", "base_train", BOOKS_DIR / f"pg{ebook_id}.txt")
    for ebook_id in sorted(EXTRA_IDS):
        add(ebook_id, "candidates_cache", "extra_train", CACHE_DIR / f"pg{ebook_id}.txt")
    for ebook_id in TEST_IDS:
        add(ebook_id, "books", "test_ood", BOOKS_DIR / f"pg{ebook_id}.txt")
    validate_held_out_separation(records)
    return records


def train_records(records: list[BookRecord]) -> list[BookRecord]:
    """Base and extra training records in vocabulary-stream order."""

    return [record for record in records if record.role in ("base_train", "extra_train")]


def build_train_counter(records: list[BookRecord]) -> Counter:
    """Union token Counter over the 38-book train stream (stream order fixed).

    Fails closed before any token is counted: :func:`validate_held_out_separation`
    confirms no held-out book reached the training input set.
    """

    validate_held_out_separation(records)
    counter: Counter = Counter()
    for record in train_records(records):
        counter.update(record.train_tokens)
    return counter


def build_kept(counter: Counter, min_freq: int, max_total_types: int | None) -> list[str]:
    """Keep types with ``count >= min_freq`` in ``most_common()`` order.

    ``max_total_types`` includes the two special tokens; the real-type budget is
    ``max_total_types - 2``. The hard cutoff follows the deterministic
    ``most_common()`` order: frequency descending, ties by first appearance in
    the fixed stream.
    """

    kept = [word for word, count in counter.most_common() if count >= min_freq]
    if max_total_types is not None:
        budget = max_total_types - len(SPECIAL_TOKENS)
        kept = kept[:budget]
    return kept


def oov_stats(tokens: list[str], stoi: dict[str, int]) -> tuple[int, int]:
    """Return ``(oov_count, total_count)``; OOV = token absent from ``stoi``."""

    total = len(tokens)
    oov = sum(1 for token in tokens if token not in stoi)
    return oov, total


def select_subset(
    records: list[BookRecord], budget_tokens: int
) -> tuple[list[BookRecord], list[dict[str, object]], int]:
    """Deterministic book-level subset: accumulate train tokens by ascending id.

    Books are ordered by ``ebook_id`` ascending. The accumulator adds whole
    books until the running total first reaches ``budget_tokens``; the book that
    crosses the line is included, then selection stops. No randomness, no
    sampling, no partial book.
    """

    ordered = sorted(train_records(records), key=lambda record: record.ebook_id)
    selected: list[BookRecord] = []
    rows: list[dict[str, object]] = []
    cumulative = 0
    crossed = False
    for record in ordered:
        cumulative += record.train_token_count
        is_selected = not crossed
        if is_selected:
            selected.append(record)
        rows.append(
            {
                "ebook_id": record.ebook_id,
                "title": record.title,
                "source": record.source,
                "train_tokens": record.train_token_count,
                "cumulative_tokens": cumulative,
                "selected": is_selected,
            }
        )
        if cumulative >= budget_tokens:
            crossed = True
    subset_tokens = sum(record.train_token_count for record in selected)
    excess = subset_tokens - budget_tokens
    return selected, rows, excess


def concentration_mass(unseen: int, vocab_size: int, boundary: float) -> float:
    """Conservative softmax mass bound concentrated on the unseen row set.

    Assumes a symmetric separation: every unseen-set logit sits at ``+b`` and
    every seen-set logit at ``-b``. Then the softmax mass on the unseen set is

    .. math::

        \\frac{D e^b}{D e^b + (V-D) e^{-b}}

    with ``D`` the unseen row count and ``V`` the vocabulary size. This is an
    analytic upper bound, not a sampled estimate.
    """

    unseen_term = unseen * math.exp(boundary)
    seen_term = (vocab_size - unseen) * math.exp(-boundary)
    return unseen_term / (unseen_term + seen_term)


def round4(value: float) -> float:
    return round(float(value), 4)


# Six scan tiers. ``max_total_types`` includes <pad>/<unk>; tier 6 keeps the
# min_freq=5 list then hard-truncates to 16,000 total classes (15,998 types).
TIER_SPECS: list[dict[str, object]] = [
    {"tier": "min_freq_3", "min_freq": 3, "max_total_types": None},
    {"tier": "min_freq_4", "min_freq": 4, "max_total_types": None},
    {"tier": "min_freq_5", "min_freq": 5, "max_total_types": None},
    {"tier": "min_freq_6", "min_freq": 6, "max_total_types": None},
    {"tier": "min_freq_8", "min_freq": 8, "max_total_types": None},
    {"tier": "min_freq_5_top16000", "min_freq": 5, "max_total_types": 16_000},
]


def evaluate_tier(
    spec: dict[str, object],
    counter: Counter,
    records: list[BookRecord],
    subset_counter: Counter,
) -> dict[str, object]:
    """Compute every metric for one vocabulary tier against the fixed corpus."""

    min_freq = int(spec["min_freq"])
    max_total_types = spec["max_total_types"]
    kept = build_kept(counter, min_freq, max_total_types)
    itos = list(SPECIAL_TOKENS) + kept
    stoi = {word: index for index, word in enumerate(itos)}
    vocab_size = len(itos)

    test_id_oov = test_id_total = 0
    for record in records:
        if record.role == "base_train":
            oov, total = oov_stats(record.test_id_tokens, stoi)
            test_id_oov += oov
            test_id_total += total

    test_ood_oov = test_ood_total = 0
    for record in records:
        if record.role == "test_ood":
            oov, total = oov_stats(record.tokens, stoi)
            test_ood_oov += oov
            test_ood_total += total

    train_total = 0
    train_covered = 0
    for record in train_records(records):
        train_total += record.train_token_count
        train_covered += sum(1 for token in record.train_tokens if token in stoi)

    unseen = [word for word in kept if subset_counter[word] == 0]
    unseen_real = len(unseen)
    unseen_with_specials = unseen_real + len(SPECIAL_TOKENS)
    subset_vocab_types = sum(1 for word in kept if subset_counter[word] > 0)

    expected_mass = unseen_real / vocab_size
    mass_1sigma = concentration_mass(unseen_real, vocab_size, LOGIT_STD)
    mass_3sigma = concentration_mass(unseen_real, vocab_size, 3.0 * LOGIT_STD)
    expected_mass_specials = unseen_with_specials / vocab_size
    mass_1sigma_specials = concentration_mass(
        unseen_with_specials, vocab_size, LOGIT_STD
    )
    mass_3sigma_specials = concentration_mass(
        unseen_with_specials, vocab_size, 3.0 * LOGIT_STD
    )

    return {
        "tier": str(spec["tier"]),
        "min_freq": min_freq,
        "max_total_types": max_total_types,
        "vocab_size": vocab_size,
        "kept_types": len(kept),
        "test_id": {
            "tokens": test_id_total,
            "oov": test_id_oov,
            "oov_rate": round4(test_id_oov / test_id_total) if test_id_total else 0.0,
        },
        "test_ood": {
            "tokens": test_ood_total,
            "oov": test_ood_oov,
            "oov_rate": round4(test_ood_oov / test_ood_total) if test_ood_total else 0.0,
        },
        "train_stream": {
            "tokens": train_total,
            "covered_tokens": train_covered,
            "token_coverage": round4(train_covered / train_total) if train_total else 0.0,
        },
        "subset_unseen": {
            "D_real_types": unseen_real,
            "D_per_vocab_size": round4(unseen_real / vocab_size),
            "D_per_real_types": round4(
                unseen_real / (vocab_size - len(SPECIAL_TOKENS))
            ),
            "D_with_specials": unseen_with_specials,
            "D_with_specials_per_vocab_size": round4(
                unseen_with_specials / vocab_size
            ),
            "subset_vocab_types_covered": subset_vocab_types,
        },
        "softmax_mass": {
            "method": (
                "(a) symmetric exchangeable expectation E[mass_S] = D/V; "
                "(b) analytic upper bound with unseen logits at +b and seen "
                "logits at -b: D*e^b / (D*e^b + (V-D)*e^-b); "
                "(c) reported at b=1*sigma and b=3*sigma."
            ),
            "logit_std_sigma": round4(LOGIT_STD),
            "measured_untied_logit_std": MEASURED_UNTIED_LOGIT_STD,
            "kaiming": {
                "fan_in": HIDDEN_DIM,
                "weight_bound": round4(WEIGHT_BOUND),
                "weight_element_std": round4(WEIGHT_STD),
            },
            "expectation_D_per_V": round4(expected_mass),
            "upper_bound_1sigma": round4(mass_1sigma),
            "upper_bound_3sigma": round4(mass_3sigma),
            "expectation_D_with_specials_per_V": round4(expected_mass_specials),
            "upper_bound_1sigma_specials": round4(mass_1sigma_specials),
            "upper_bound_3sigma_specials": round4(mass_3sigma_specials),
        },
    }
