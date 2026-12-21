"""Build the v3 surface -> lemma map over the frozen v2 vocabulary.

This is the v3 revision of ``build_lemma_map_v2.py`` for the third pillar
(tied + lemma x form dual head). On top of the v2 oracle arbitration it adds
two guarded rule packs, both off in the v2 path:

* ``contractions``: n't / 's / 're / 've / 'll / 'd / 'm branches plus the
  irregular single-word forms (``cannot``, ``won't``, ``ma'am`` ...). The
  contraction maps to its head lemma only; the dropped component is recorded
  in the per-surface ``decomp`` field. The form label ``contraction`` sits
  outside the nine coarse inflection classes, so the form head excludes
  these rows while the lemma family link still applies.
* ``suffix_fallback``: after the oracle pool fails, admit regular suffix
  links whose stripped lemma is an attested Stage-1 surface, is not a proper
  noun, and reproduces the surface under the conservative stem spellings.

Outputs go to ``runs/2026-12-04-lemma-map-v3/``; the v2 run directory, the
frozen vocabulary, the manifest and the subset files are never written to.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v3.py
    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v3.py ^
        --run-dir runs/<dir> --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(CODE_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "tools"))

from nwlm.corpus import Corpus  # noqa: E402
from nwlm.data import Vocabulary, _collect_proper_nouns_v2  # noqa: E402
from nwlm.lexicon_v3 import build_lexicon_v3  # noqa: E402
from nwlm.morphology import is_word_surface  # noqa: E402

import build_lemma_map_v2 as v2  # noqa: E402

DEFAULT_VOCAB = REPO_ROOT / "data" / "corpus" / "vocab_mf4.json"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "corpus" / "manifest_v2.json"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-04-lemma-map-v3"
V2_RUN_DIR = REPO_ROOT / "runs" / "2026-12-03-lemma-map-v2"

GATE_DEGRADED_TOKEN_SHARE = 0.10

FORM_CLASSES = v2.FORM_CLASSES + ("contraction",)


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
    entries = tables.surface_map["entries"]
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    lemma_itos = [lemma_by_id[i] for i in sorted(lemma_by_id)]

    surface_map: dict[str, int] = {}
    forms: dict[str, str] = {}
    sources: dict[str, str] = {}
    decomp: dict[str, dict[str, str]] = {}
    for entry in entries:
        sid = str(entry["surface_id"])
        surface_map[sid] = entry["lemma_id"]
        forms[sid] = entry["form"]
        sources[sid] = entry["source"]
        if entry.get("decomp"):
            decomp[sid] = entry["decomp"]

    non_word = [token for token in vocab.itos if not is_word_surface(token)]
    buckets: dict[str, list[str]] = {name: [] for name in v2.SPECIAL_BUCKETS}
    for token in non_word:
        buckets[v2._classify_non_word(token)].append(token)
    for name in buckets:
        buckets[name].sort()

    return {
        "map": surface_map,
        "lemma_itos": lemma_itos,
        "forms": forms,
        "sources": sources,
        "decomp": decomp,
        "non_word_buckets": buckets,
    }


def _load_v2_baseline() -> dict[str, str] | None:
    v2_product = V2_RUN_DIR / "surface_to_lemma.json"
    if not v2_product.exists():
        return None
    payload = json.loads(v2_product.read_text(encoding="utf-8"))
    return payload["sources"]


def _build_coverage(
    tables,
    vocab: Vocabulary,
    freq: dict[str, int],
    payload: dict,
    min_freq: int | None,
    corpus_tokens: int,
    v2_sources: dict[str, str] | None,
) -> dict:
    entries = tables.surface_map["entries"]
    V = vocab.vocab_size
    word_tokens = [token for token in vocab.itos if is_word_surface(token)]
    non_word_tokens = [token for token in vocab.itos if not is_word_surface(token)]

    degraded = set(tables.fallback_surfaces)
    degraded_entries = [e for e in entries if e["surface"] in degraded]
    admitted_entries = [e for e in entries if e["surface"] not in degraded]

    word_token_total = sum(freq.get(e["surface"], 0) for e in entries)
    degraded_token_total = sum(freq.get(e["surface"], 0) for e in degraded_entries)

    source_counter: Counter[str] = Counter()
    form_counter: Counter[str] = Counter()
    for entry in entries:
        source_counter[entry["source"]] += 1
        form_counter[entry["form"]] += 1

    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    different_lemma = [e for e in entries if lemma_by_id[e["lemma_id"]] != e["surface"]]

    degraded_suffix_types: Counter = Counter()
    degraded_suffix_tokens: Counter = Counter()
    for e in degraded_entries:
        bucket = v2._suffix_bucket(e["surface"])
        degraded_suffix_types[bucket] += 1
        degraded_suffix_tokens[bucket] += freq.get(e["surface"], 0)
    degraded_suffix_breakdown = {
        bucket: {
            "types": degraded_suffix_types[bucket],
            "tokens": degraded_suffix_tokens[bucket],
        }
        for bucket in sorted(degraded_suffix_types)
    }

    clusters: dict[int, list[str]] = defaultdict(list)
    for entry in entries:
        clusters[entry["lemma_id"]].append(entry["surface"])
    cluster_sizes = sorted(len(members) for members in clusters.values())
    multi = {
        lemma_id: sorted(members)
        for lemma_id, members in clusters.items()
        if len(members) >= 2
    }
    max_lemma_id = (
        max(clusters, key=lambda lid: (len(clusters[lid]), -lid)) if clusters else None
    )

    histogram: Counter[str] = Counter()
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

    # Reclaimed since the v2 baseline: surfaces that were identity there but
    # are admitted here, with their token mass.
    reclaimed_types = 0
    reclaimed_tokens = 0
    reclaimed_by_source: Counter[str] = Counter()
    if v2_sources is not None:
        for entry in entries:
            sid = str(entry["surface_id"])
            if v2_sources.get(sid) == "identity" and entry["source"] != "identity":
                reclaimed_types += 1
                reclaimed_tokens += freq.get(entry["surface"], 0)
                reclaimed_by_source[entry["source"]] += 1

    contraction_entries = [e for e in entries if e["source"] == "contraction"]
    fallback_entries = [e for e in entries if e["source"] == "rule-fallback"]
    contraction_tokens = sum(freq.get(e["surface"], 0) for e in contraction_entries)
    fallback_tokens = sum(freq.get(e["surface"], 0) for e in fallback_entries)

    breakdown = {name: len(payload["non_word_buckets"][name]) for name in v2.SPECIAL_BUCKETS}

    degraded_share_corpus = v2._ratio(degraded_token_total, corpus_tokens)
    gate = {
        "threshold": GATE_DEGRADED_TOKEN_SHARE,
        "denominator": corpus_tokens,
        "degraded_tokens": degraded_token_total,
        "degraded_token_share_of_corpus": degraded_share_corpus,
        "passed": degraded_share_corpus <= GATE_DEGRADED_TOKEN_SHARE,
    }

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
            "admitted_ratio": v2._ratio(len(admitted_entries), len(entries)),
            "degraded_identity_types": len(degraded_entries),
            "degraded_identity_ratio": v2._ratio(len(degraded_entries), len(entries)),
            "admitted_share_of_vocab": v2._ratio(len(admitted_entries), V),
            "degraded_share_of_vocab": v2._ratio(len(degraded_entries), V),
            "word_tokens_total": word_token_total,
            "degraded_tokens": degraded_token_total,
            "degraded_token_share": v2._ratio(degraded_token_total, word_token_total),
            "degraded_token_share_of_corpus": degraded_share_corpus,
            "non_base_family_link_types": len(
                [e for e in admitted_entries if e["form"] != "base"]
            ),
            "different_lemma_types": len(different_lemma),
            "self_lemma_types": len(entries) - len(different_lemma),
            "degraded_suffix_breakdown": degraded_suffix_breakdown,
            "source_breakdown": dict(sorted(source_counter.items())),
            "form_breakdown": {form: form_counter.get(form, 0) for form in FORM_CLASSES},
            "reclaimed_since_v2": {
                "types": reclaimed_types,
                "tokens": reclaimed_tokens,
                "by_source": dict(reclaimed_by_source),
            },
            "contraction": {
                "types": len(contraction_entries),
                "tokens": contraction_tokens,
            },
            "suffix_fallback": {
                "types": len(fallback_entries),
                "tokens": fallback_tokens,
            },
        },
        "lemma_vocab": {
            "size": len(tables.lemma_vocab["lemmas"]),
            "multi_surface_lemmas": len(multi),
            "single_surface_lemmas": len(clusters) - len(multi),
            "max_cluster": max_cluster,
            "cluster_size_quantiles": {
                "min": cluster_sizes[0] if cluster_sizes else 0,
                "p25": round(v2._percentile(cluster_sizes, 0.25), 4),
                "median": round(v2._percentile(cluster_sizes, 0.50), 4),
                "p75": round(v2._percentile(cluster_sizes, 0.75), 4),
                "p90": round(v2._percentile(cluster_sizes, 0.90), 4),
                "p95": round(v2._percentile(cluster_sizes, 0.95), 4),
                "max": cluster_sizes[-1] if cluster_sizes else 0,
            },
            "cluster_size_histogram": dict(sorted(histogram.items())),
        },
        "gate": gate,
    }


def _spotcheck(
    tables,
    freq: dict[str, int],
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
                "source": entry["source"],
                "decomp": entry.get("decomp"),
                "degraded": entry["surface"] in tables.fallback_surfaces,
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


def _write_readme(run_dir: Path, coverage: dict, product: dict) -> None:
    wc = coverage["word_coverage"]
    gate = coverage["gate"]
    readme = f"""# lemma-map-v3 — surface -> lemma map over the frozen v2 vocabulary

Revision of the v2 map (`runs/2026-12-03-lemma-map-v2`) for the third pillar
(tied + lemma x form dual head). Inputs are unchanged:
`data/corpus/vocab_mf4.json` (V = {product['V']}, min_freq = {product['min_freq']},
corpus_tokens = {product['corpus_tokens']}).

## Rule packs added on top of v2

1. **Contractions** (`source = contraction`). `n't`, `'s`, `'re`, `'ve`,
   `'ll`, `'d`, `'m` branches plus irregular single-word forms (`cannot`,
   `can't`, `won't`, `shan't`, `ma'am`, `o'er`, `ne'er`, `e'er`).
   - Lemma side: one head lemma only (the auxiliary or subject the
     contraction belongs to). The dropped component (`not`, `are`, `have`,
     `will`, ...) is stored in `decomp[surface_id]`, not as a second lemma.
     A joined `do_not` lemma was rejected: the lemma head is one softmax
     target, and a constructed stem would match no attested word and break
     the attestation guard and the realizer round-trip.
   - Form label `contraction` is outside the nine coarse inflection classes;
     the form head excludes these rows (form label -1) while the lemma family
     link still applies.
   - Apostrophe: the Stage-1 tokenizer already folds U+2019 into ASCII `'`;
     the resolver normalizes a curly apostrophe again defensively.
2. **Suffix fallback** (`source = rule-fallback`). After the oracle pool
   fails, regular `-s / -es / -ies`, `-ed / -ied`, `-ing`, `-er`, `-est`,
   `-ly` links are admitted only when the stripped lemma is itself an
   attested Stage-1 surface, is not a proper noun, and reproduces the surface
   under conservative plain / silent-e / y-restore spellings. Stems below the
   length guard are rejected.

## Be-clitic decision

`X's` surfaces with personal-pronoun, wh-word or dummy-subject bases
(`it's`, `that's`, `there's`, `he's`, `she's`, `what's`, `here's`,
`where's`, `who's`, `how's`, `everything's`) are be/have clitics, not
possessives: their pronoun possessive is a distinct word (`its`, `his`,
`her`, `their`, `whose`), and train-slice next-token evidence (`not`,
`been`, `got`, `gone`, `going`, a participle or an adjective opening a VP)
corroborates the clitic reading. Indefinite pronouns (`one's`,
`everybody's`, `somebody's`, `nobody's`, `something's`) keep the possessive
link: their next token is overwhelmingly a possessed noun.

## Coverage (this run)

| Metric | Value |
|---|---:|
| Word types | {wc['word_types']} |
| Admitted types | {wc['admitted_types']} ({wc['admitted_ratio']}) |
| Degraded identity types | {wc['degraded_identity_types']} ({wc['degraded_identity_ratio']}) |
| Degraded tokens | {wc['degraded_tokens']} |
| Degraded token share (word tokens) | {wc['degraded_token_share']} |
| Degraded token share (corpus tokens, gate denominator) | {wc['degraded_token_share_of_corpus']} |
| Contraction types / tokens | {wc['contraction']['types']} / {wc['contraction']['tokens']} |
| Suffix-fallback types / tokens | {wc['suffix_fallback']['types']} / {wc['suffix_fallback']['tokens']} |
| Reclaimed since v2 (types / tokens) | {wc['reclaimed_since_v2']['types']} / {wc['reclaimed_since_v2']['tokens']} |
| Lemma head size | {coverage['lemma_vocab']['size']} |
| Max cluster | {coverage['lemma_vocab']['max_cluster'].get('lemma')} (size {coverage['lemma_vocab']['max_cluster'].get('size')}) |

## Gate

Threshold: degraded tokens / corpus_tokens <= {gate['threshold']}.
Recorded share: {gate['degraded_token_share_of_corpus']}.
Passed: **{gate['passed']}**.

## Files

| File | Content |
|---|---|
| `surface_to_lemma.json` | surface_id -> lemma_id, head, form/source/decomp, buckets |
| `coverage.json` | counts, ratios, clusters, delta, determinism, gate block |
| `spotcheck.json` | fixed-seed high/low sample with lemma and decomp |
| `README.md` | this file |

## Determinism

The builder runs the arbitration twice; the map payload sha256 is identical
across the two builds (recorded in `coverage.json -> determinism`).
"""
    (run_dir / "README.md").write_text(readme, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the v3 surface -> lemma map.")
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
    vocab_sha = v2._sha256_file(args.vocab_file)
    corpus_tokens = int(payload.get("corpus_tokens", 0))

    corpus = Corpus.load(args.manifest_file)
    if corpus.manifest_sha256 != payload.get("manifest_sha256"):
        raise ValueError(
            "manifest sha256 mismatch: frozen vocab "
            f"{payload.get('manifest_sha256')!r} vs current {corpus.manifest_sha256!r}."
        )
    selected_ids = [book.ebook_id for book in corpus.train_books]
    proper_types = _collect_proper_nouns_v2(corpus, selected_ids)
    if args.verbose:
        print(f"[lemma-map-v3] V={V} proper_types={len(proper_types)}")

    tables_a = build_lexicon_v3(
        vocab,
        [],
        proper_types=proper_types,
        data_dir=None,
        surface_freq=freq,
        contractions=True,
        suffix_fallback=True,
    )
    tables_b = build_lexicon_v3(
        vocab,
        [],
        proper_types=proper_types,
        data_dir=None,
        surface_freq=freq,
        contractions=True,
        suffix_fallback=True,
    )
    payload_a = _extract_map_payload(tables_a, vocab)
    payload_b = _extract_map_payload(tables_b, vocab)
    sha_a = v2._sha256_bytes(payload_a)
    sha_b = v2._sha256_bytes(payload_b)
    byte_identical = sha_a == sha_b
    if not byte_identical:
        raise ValueError("Two consecutive lemma-map-v3 builds are not byte-identical.")

    v2_sources = _load_v2_baseline()
    coverage = _build_coverage(
        tables_a, vocab, freq, payload_a, payload.get("min_freq"),
        corpus_tokens, v2_sources,
    )
    spotcheck = _spotcheck(tables_a, freq, args.seed, args.high_n, args.low_n)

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
        "schema_version": 2,
        "vocab_file": args.vocab_file.relative_to(REPO_ROOT).as_posix(),
        "vocab_sha256": vocab_sha,
        "manifest_sha256": corpus.manifest_sha256,
        "V": V,
        "min_freq": payload.get("min_freq"),
        "corpus_tokens": corpus_tokens,
        "generated_at": payload.get("generated_at"),
        "rules": {"contractions": True, "suffix_fallback": True},
        "map": payload_a["map"],
        "lemma_itos": payload_a["lemma_itos"],
        "forms": payload_a["forms"],
        "sources": payload_a["sources"],
        "decomp": payload_a["decomp"],
        "special": special,
    }

    coverage["determinism"] = {
        "byte_identical": byte_identical,
        "map_sha256_a": sha_a,
        "map_sha256_b": sha_b,
    }
    coverage["spotcheck"] = {"seed": args.seed, "high_n": args.high_n, "low_n": args.low_n}

    _write_json(run_dir / "surface_to_lemma.json", map_product)
    _write_json(run_dir / "coverage.json", coverage)
    _write_json(run_dir / "spotcheck.json", spotcheck)
    _write_readme(run_dir, coverage, map_product)

    wc = coverage["word_coverage"]
    print(
        f"[lemma-map-v3] V={V} words={wc['word_types']} admitted={wc['admitted_types']} "
        f"degraded={wc['degraded_identity_types']} lemmas={coverage['lemma_vocab']['size']}"
    )
    print(f"[lemma-map-v3] degraded token share (corpus)={wc['degraded_token_share_of_corpus']}")
    print(f"[lemma-map-v3] gate passed={coverage['gate']['passed']}")
    print(f"[lemma-map-v3] byte-identical={byte_identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
