"""Rebuild the surface -> lemma map over the frozen v2 vocabulary.

This is the pre-processing step for the third pillar (tied + lemma x form
dual head). The legacy v3-r2 table covers only the old 10,624-type
vocabulary; this tool re-runs the lexicon_v3 arbitration over every type in
``data/corpus/vocab_mf4.json`` (V = 28,181) and writes a directly consumable
surface -> lemma product plus a machine-readable coverage report.

Pipeline (read-only against the corpus):

  1. Load the frozen v2 vocabulary (``itos`` + ``token_counts``) and verify
     the recorded ``manifest_sha256`` against the current manifest.
  2. Collect proper-noun evidence from the 38 train books (train slice only),
     reusing the v2 proper-noun flag collector.
  3. Run :func:`nwlm.lexicon_v3.build_lexicon_v3` twice; the two map payloads
     must be byte-identical. Frequencies come from the frozen
     ``token_counts``, so the raw token stream is never expanded.
  4. Split non-word types (special / punctuation / digit / roman numeral) into
     the documented ``special`` bucket; they keep an identity lemma = surface
     and are excluded from the lemma head.
  5. Write ``surface_to_lemma.json``, ``coverage.json``, ``spotcheck.json`` and
     ``README.md`` into the run directory.

The corpus-v2 run directory, the frozen vocabulary file, the manifest and
the subset files are never written to.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v2.py
    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v2.py ^
        --run-dir runs/<dir> --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.corpus import Corpus  # noqa: E402
from nwlm.data import (  # noqa: E402
    PUNCT_TOKENS,
    Vocabulary,
    _collect_proper_nouns_v2,
)
from nwlm.lexicon_v3 import SPECIAL_TOKENS, build_lexicon_v3  # noqa: E402
from nwlm.morphology import _is_strict_roman, is_word_surface  # noqa: E402

DEFAULT_VOCAB = REPO_ROOT / "data" / "corpus" / "vocab_mf4.json"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "corpus" / "manifest_v2.json"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-03-lemma-map-v2"

SPECIAL_BUCKETS = (
    "special_tokens",
    "punctuation",
    "digits",
    "roman_numerals",
    "other_non_word",
)

# Audit bucket names in lexicon_v3 -> surface source label reported downstream.
AUDIT_SOURCE_LABELS = {
    "proper_base": "proper-noun",
    "auxiliary": "auxiliary",
    "possessive_attached": "possessive",
    "possessive_identity": "possessive-identity",
    "plural_only_base": "plural-only",
    "ed_adjective_base": "ed-adjective",
    "noun_dominant_base": "noun-dominant",
    "verb_head_link": "verb-head",
}

FORM_CLASSES = (
    "base",
    "s",
    "ed",
    "ing",
    "er",
    "est",
    "ly",
    "'s",
    "irregular-past",
)


def _suffix_bucket(surface: str) -> str:
    """Rule-based surface suffix pattern for the degraded-identity breakdown.

    This is a reporting-side pattern classification, not a morphological
    decision; buckets are mutually exclusive and applied in the listed order.
    """
    if surface.endswith("'s"):
        return "possessive_'s"
    if "'" in surface:
        return "contraction"
    if surface.endswith("ing"):
        return "-ing"
    if surface.endswith("ed") or surface.endswith("d"):
        return "-ed/-d"
    if surface.endswith("er"):
        return "-er"
    if surface.endswith("est"):
        return "-est"
    if surface.endswith("ly"):
        return "-ly"
    if surface.endswith("s") and len(surface) > 3:
        return "-s"
    return "bare/other"


def _sha256_bytes(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ratio(part: int, total: int) -> float:
    return round(part / total, 4) if total else 0.0


def _classify_non_word(token: str) -> str:
    if token in SPECIAL_TOKENS:
        return "special_tokens"
    if token in PUNCT_TOKENS:
        return "punctuation"
    if token.isdigit():
        return "digits"
    if _is_strict_roman(token):
        return "roman_numerals"
    return "other_non_word"


def _percentile(sorted_values: list[int], q: float) -> float:
    """Linear-interpolation percentile in [0, 100]; q given as a fraction."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _source_sets(tables) -> dict[str, set[str]]:
    return {
        label: set(tables.audit.get(bucket, []))
        for bucket, label in AUDIT_SOURCE_LABELS.items()
    }


def _source_of(surface: str, source_sets: dict[str, set[str]], degraded: set[str]) -> str:
    for label, members in source_sets.items():
        if surface in members:
            return label
    if surface in degraded:
        return "identity"
    return "oracle"


def _load_frozen_vocab(path: Path) -> tuple[Vocabulary, dict, dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    itos = payload.get("itos")
    token_counts = payload.get("token_counts")
    if not isinstance(itos, list) or not isinstance(token_counts, list):
        raise ValueError(f"frozen vocabulary malformed: {path}")
    if len(itos) != len(token_counts):
        raise ValueError(
            f"itos/token_counts length mismatch: {len(itos)} vs {len(token_counts)}"
        )
    vocab = Vocabulary.from_itos(itos, token_counts=token_counts)
    freq = {token: int(count) for token, count in zip(itos, token_counts, strict=True)}
    return vocab, payload, freq


def _extract_map_payload(tables, vocab: Vocabulary) -> dict:
    """Determinism-checked payload: ids, lemmas, forms, sources, buckets."""
    entries = tables.surface_map["entries"]
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    lemma_itos = [lemma_by_id[i] for i in sorted(lemma_by_id)]
    source_sets = _source_sets(tables)
    degraded = set(tables.fallback_surfaces)

    surface_map: dict[str, int] = {}
    forms: dict[str, str] = {}
    sources: dict[str, str] = {}
    for entry in entries:
        sid = str(entry["surface_id"])
        surface_map[sid] = entry["lemma_id"]
        forms[sid] = entry["form"]
        sources[sid] = _source_of(entry["surface"], source_sets, degraded)

    non_word = [token for token in vocab.itos if not is_word_surface(token)]
    buckets: dict[str, list[str]] = {name: [] for name in SPECIAL_BUCKETS}
    for token in non_word:
        buckets[_classify_non_word(token)].append(token)
    for name in buckets:
        buckets[name].sort()

    return {
        "map": surface_map,
        "lemma_itos": lemma_itos,
        "forms": forms,
        "sources": sources,
        "non_word_buckets": buckets,
    }


def _build_coverage(
    tables,
    vocab: Vocabulary,
    freq: dict[str, int],
    payload: dict,
    min_freq: int | None,
) -> dict:
    entries = tables.surface_map["entries"]
    V = vocab.vocab_size
    non_word_tokens = [token for token in vocab.itos if not is_word_surface(token)]
    word_tokens = [token for token in vocab.itos if is_word_surface(token)]

    degraded = set(tables.fallback_surfaces)
    source_sets = _source_sets(tables)

    degraded_entries = [e for e in entries if e["surface"] in degraded]
    admitted_entries = [e for e in entries if e["surface"] not in degraded]

    word_token_total = sum(freq.get(e["surface"], 0) for e in entries)
    degraded_token_total = sum(freq.get(e["surface"], 0) for e in degraded_entries)

    source_counter: Counter[str] = Counter()
    form_counter: Counter[str] = Counter()
    for entry in entries:
        source_counter[_source_of(entry["surface"], source_sets, degraded)] += 1
        form_counter[entry["form"]] += 1

    non_base = [e for e in admitted_entries if e["form"] != "base"]
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    different_lemma = [
        e for e in entries if lemma_by_id[e["lemma_id"]] != e["surface"]
    ]

    degraded_suffix_types: Counter = Counter()
    degraded_suffix_tokens: Counter = Counter()
    for e in degraded_entries:
        bucket = _suffix_bucket(e["surface"])
        degraded_suffix_types[bucket] += 1
        degraded_suffix_tokens[bucket] += freq.get(e["surface"], 0)
    degraded_suffix_breakdown = {
        bucket: {
            "types": degraded_suffix_types[bucket],
            "tokens": degraded_suffix_tokens[bucket],
        }
        for bucket in sorted(degraded_suffix_types)
    }

    # Lemma clusters: lemma -> surface types mapping to it.
    clusters: dict[int, list[str]] = defaultdict(list)
    for entry in entries:
        clusters[entry["lemma_id"]].append(entry["surface"])
    cluster_sizes = sorted(len(members) for members in clusters.values())
    multi = {
        lemma_id: sorted(members)
        for lemma_id, members in clusters.items()
        if len(members) >= 2
    }
    max_lemma_id = max(
        clusters, key=lambda lid: (len(clusters[lid]), -lid)
    ) if clusters else None

    histogram: dict[str, int] = Counter()
    for size in cluster_sizes:
        if size <= 5:
            histogram[str(size)] += 1
        elif size <= 10:
            histogram["6-10"] += 1
        elif size <= 20:
            histogram["11-20"] += 1
        else:
            histogram["21+"] += 1

    max_cluster: dict[str, object] = {}
    if max_lemma_id is not None:
        members = sorted(clusters[max_lemma_id])
        max_cluster = {
            "lemma": lemma_by_id[max_lemma_id],
            "lemma_id": max_lemma_id,
            "size": len(members),
            "surfaces": members[:20],
        }

    breakdown = {name: len(payload["non_word_buckets"][name]) for name in SPECIAL_BUCKETS}

    return {
        "vocab": {
            "V": V,
            "min_freq": min_freq,
            "word_types": len(word_tokens),
            "non_word_types": len(non_word_tokens),
            "non_word_breakdown": breakdown,
        },
        "word_coverage": {
            "word_types": len(entries),
            "admitted_types": len(admitted_entries),
            "admitted_ratio": _ratio(len(admitted_entries), len(entries)),
            "degraded_identity_types": len(degraded_entries),
            "degraded_identity_ratio": _ratio(len(degraded_entries), len(entries)),
            "admitted_share_of_vocab": _ratio(len(admitted_entries), V),
            "degraded_share_of_vocab": _ratio(len(degraded_entries), V),
            "word_tokens_total": word_token_total,
            "degraded_tokens": degraded_token_total,
            "degraded_token_share": _ratio(degraded_token_total, word_token_total),
            "non_base_family_link_types": len(non_base),
            "different_lemma_types": len(different_lemma),
            "self_lemma_types": len(entries) - len(different_lemma),
            "degraded_suffix_breakdown": degraded_suffix_breakdown,
            "source_breakdown": dict(sorted(source_counter.items())),
            "form_breakdown": {form: form_counter.get(form, 0) for form in FORM_CLASSES},
        },
        "lemma_vocab": {
            "size": len(tables.lemma_vocab["lemmas"]),
            "multi_surface_lemmas": len(multi),
            "single_surface_lemmas": len(clusters) - len(multi),
            "max_cluster": max_cluster,
            "cluster_size_quantiles": {
                "min": cluster_sizes[0] if cluster_sizes else 0,
                "p25": round(_percentile(cluster_sizes, 0.25), 4),
                "median": round(_percentile(cluster_sizes, 0.50), 4),
                "p75": round(_percentile(cluster_sizes, 0.75), 4),
                "p90": round(_percentile(cluster_sizes, 0.90), 4),
                "p95": round(_percentile(cluster_sizes, 0.95), 4),
                "max": cluster_sizes[-1] if cluster_sizes else 0,
            },
            "cluster_size_histogram": dict(sorted(histogram.items())),
        },
    }


def _spotcheck(
    tables,
    freq: dict[str, int],
    source_sets: dict[str, set[str]],
    degraded: set[str],
    seed: int,
    high_n: int,
    low_n: int,
) -> dict:
    entries = tables.surface_map["entries"]
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    rows = []
    for entry in entries:
        rows.append(
            {
                "surface": entry["surface"],
                "surface_id": entry["surface_id"],
                "freq": freq.get(entry["surface"], 0),
                "lemma": lemma_by_id[entry["lemma_id"]],
                "lemma_id": entry["lemma_id"],
                "form": entry["form"],
                "source": _source_of(entry["surface"], source_sets, degraded),
                "degraded": entry["surface"] in degraded,
            }
        )

    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda r: (-r["freq"], r["surface"]))
    high_pool = ordered[:500]
    high_sample = sorted(
        rng.sample(high_pool, min(high_n, len(high_pool))),
        key=lambda r: (-r["freq"], r["surface"]),
    )
    min_freq = min(r["freq"] for r in rows if r["freq"] > 0)
    low_pool = [r for r in rows if r["freq"] == min_freq]
    low_sample = sorted(
        rng.sample(low_pool, min(low_n, len(low_pool))),
        key=lambda r: r["surface"],
    )
    return {
        "seed": seed,
        "high_pool_size": len(high_pool),
        "low_pool_size": len(low_pool),
        "low_pool_freq": min_freq,
        "high_frequency_sample": high_sample,
        "low_frequency_sample": low_sample,
    }


def _write_json(path: Path, payload: object) -> None:
    path.write_bytes(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the v2 surface -> lemma map.")
    parser.add_argument("--vocab-file", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--manifest-file", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--high-n", type=int, default=30)
    parser.add_argument("--low-n", type=int, default=30)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    vocab, payload, freq = _load_frozen_vocab(args.vocab_file)
    V = vocab.vocab_size
    vocab_sha = _sha256_file(args.vocab_file)

    corpus = Corpus.load(args.manifest_file)
    if corpus.manifest_sha256 != payload.get("manifest_sha256"):
        raise ValueError(
            "manifest sha256 mismatch: frozen vocab "
            f"{payload.get('manifest_sha256')!r} vs current {corpus.manifest_sha256!r}."
        )
    selected_ids = [book.ebook_id for book in corpus.train_books]
    proper_types = _collect_proper_nouns_v2(corpus, selected_ids)
    if args.verbose:
        print(f"[lemma-map] V={V} proper_types={len(proper_types)}")

    # Two consecutive builds; the map payload must be byte-identical.
    tables_a = build_lexicon_v3(
        vocab, [], proper_types=proper_types, data_dir=None, surface_freq=freq
    )
    tables_b = build_lexicon_v3(
        vocab, [], proper_types=proper_types, data_dir=None, surface_freq=freq
    )
    payload_a = _extract_map_payload(tables_a, vocab)
    payload_b = _extract_map_payload(tables_b, vocab)
    sha_a = _sha256_bytes(payload_a)
    sha_b = _sha256_bytes(payload_b)
    byte_identical = sha_a == sha_b
    if not byte_identical:
        raise ValueError("Two consecutive lemma-map builds are not byte-identical.")

    coverage = _build_coverage(
        tables_a, vocab, freq, payload_a, payload.get("min_freq")
    )
    source_sets = _source_sets(tables_a)
    degraded = set(tables_a.fallback_surfaces)
    spotcheck = _spotcheck(
        tables_a, freq, source_sets, degraded, args.seed, args.high_n, args.low_n
    )

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    special = {
        "policy": (
            "Non-word types keep an identity lemma = surface and are excluded "
            "from the lemma head; surface_id maps to lemma_id -1."
        ),
        "buckets": payload_a["non_word_buckets"],
    }
    map_product = {
        "schema_version": 1,
        "vocab_file": args.vocab_file.relative_to(REPO_ROOT).as_posix(),
        "vocab_sha256": vocab_sha,
        "manifest_sha256": corpus.manifest_sha256,
        "V": V,
        "min_freq": payload.get("min_freq"),
        "corpus_tokens": payload.get("corpus_tokens"),
        "generated_at": payload.get("generated_at"),
        "map": payload_a["map"],
        "lemma_itos": payload_a["lemma_itos"],
        "forms": payload_a["forms"],
        "sources": payload_a["sources"],
        "special": special,
    }

    coverage["determinism"] = {
        "byte_identical": byte_identical,
        "map_sha256_a": sha_a,
        "map_sha256_b": sha_b,
    }
    coverage["spotcheck"] = {
        "seed": args.seed,
        "high_n": args.high_n,
        "low_n": args.low_n,
    }

    _write_json(run_dir / "surface_to_lemma.json", map_product)
    _write_json(run_dir / "coverage.json", coverage)
    _write_json(run_dir / "spotcheck.json", spotcheck)

    admitted = coverage["word_coverage"]["admitted_types"]
    degraded_n = coverage["word_coverage"]["degraded_identity_types"]
    lemmas = coverage["lemma_vocab"]["size"]
    print(
        f"[lemma-map] V={V} words={coverage['vocab']['word_types']} "
        f"non_word={coverage['vocab']['non_word_types']} admitted={admitted} "
        f"degraded={degraded_n} lemmas={lemmas}"
    )
    print(f"[lemma-map] degraded ratio={coverage['word_coverage']['degraded_identity_ratio']}")
    print(f"[lemma-map] byte-identical={byte_identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
