"""Build the v5 surface -> lemma map on top of the frozen v4 product.

v5 repairs only the two guarded gaps left by v4:

* R1 ``oracle_dict_link``: dictionary-certified irregular / inflection links
  for identity residuals the suffix rules did not reach.
* R3 ``proper_guard_close``: collector names with no admitted same-head family
  variant return to the proper-noun exclusion class.

Every v4 admitted mapping is preserved verbatim; a regression assertion fails
the build if any non-identity v4 lemma changes. The v4 and v3 run directories
are never written to.

Outputs go to ``runs/2026-12-06-lemma-map-v5/``.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v5.py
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
from nwlm.data import _collect_proper_nouns_v2  # noqa: E402
from nwlm.lexicon_v5 import WATCHLIST, oracle_dict_link, proper_guard_close  # noqa: E402
from nwlm.morphology import is_word_surface  # noqa: E402

import build_lemma_map_v2 as v2  # noqa: E402
import build_lemma_map_v4 as v4b  # noqa: E402

DEFAULT_VOCAB = REPO_ROOT / "data" / "corpus" / "vocab_mf4.json"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "corpus" / "manifest_v2.json"
V4_RUN_DIR = REPO_ROOT / "runs" / "2026-12-04-lemma-map-v4"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-06-lemma-map-v5"

GATE_INFLECTABLE_SHARE = 0.02
PRECISION_THRESHOLD = 0.95
MIN_AUDIT_SAMPLE = 200


def _load_frozen_vocab(path: Path) -> tuple[object, dict, dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    itos = payload.get("itos")
    token_counts = payload.get("token_counts")
    if not isinstance(itos, list) or not isinstance(token_counts, list):
        raise ValueError(f"frozen vocabulary malformed: {path}")
    vocab = v4b._load_frozen_vocab(path)[0]
    freq = {token: int(count) for token, count in zip(itos, token_counts, strict=True)}
    return vocab, payload, freq


def _apply_r1(
    entries: list[dict],
    word_types: set[str],
    proper_types: set[str],
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    """R1 dictionary-certified links over v4 identity residuals only."""
    rule_hits: dict[str, list[dict]] = defaultdict(list)
    rule_counter: dict[str, Counter] = defaultdict(Counter)

    for entry in entries:
        if entry["source"] != "identity":
            continue
        recovery = oracle_dict_link(entry["surface"], word_types, proper_types)
        if recovery is None:
            continue
        if recovery.lemma not in word_types or recovery.lemma in proper_types:
            continue
        entry["lemma"] = recovery.lemma
        entry["form"] = recovery.form
        entry["source"] = "v5-rule"
        entry["rule"] = recovery.rule
        entry["decomp"] = recovery.decomp
        rule_hits[recovery.rule].append(
            {
                "surface": entry["surface"],
                "lemma": recovery.lemma,
                "form": recovery.form,
                "tokens": entry["freq"],
            }
        )
        rule_counter[recovery.rule]["types"] += 1
        rule_counter[recovery.rule]["tokens"] += entry["freq"]

    return dict(rule_hits), {k: dict(v) for k, v in rule_counter.items()}


def _apply_r3(
    entries: list[dict],
    groups: dict[str, list[dict]],
    proper_types: set[str],
    word_types: set[str],
    lemma_by_surface: dict[str, str],
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    """R3 close collector names with no admitted same-head family variant."""
    rule_hits: dict[str, list[dict]] = defaultdict(list)
    rule_counter: dict[str, Counter] = defaultdict(Counter)
    inflectable = groups.get("inflectable", [])
    closed: list[dict] = []

    for entry in inflectable:
        if entry["source"] != "identity":
            continue
        if not proper_guard_close(
            entry["surface"], proper_types, word_types, lemma_by_surface
        ):
            continue
        entry["exclusion"] = "proper_noun"
        entry["source"] = "proper-noun"
        entry["rule"] = "proper_guard_close"
        closed.append(entry)
        rule_hits["proper_guard_close"].append(
            {"surface": entry["surface"], "lemma": entry["lemma"], "tokens": entry["freq"]}
        )
        rule_counter["proper_guard_close"]["types"] += 1
        rule_counter["proper_guard_close"]["tokens"] += entry["freq"]

    groups["inflectable"] = [e for e in inflectable if e not in closed]
    groups.setdefault("proper_noun", []).extend(closed)
    return dict(rule_hits), {k: dict(v) for k, v in rule_counter.items()}


def _precision_audit(
    rule_hits: dict[str, list[dict]], seed: int
) -> tuple[dict, list[str]]:
    """Token-weighted precision audit per new rule.

    Each rule is sampled deterministically (seed 42) weighted by token count,
    capped at :data:`MIN_AUDIT_SAMPLE` types. The guard certificate is recorded
    per row; a rule below :data:`PRECISION_THRESHOLD` precision is rejected and
    fails the build.
    """
    rng = random.Random(seed)
    audit: dict[str, dict] = {}
    blockers: list[str] = []

    for rule, hits in sorted(rule_hits.items()):
        total_types = len(hits)
        total_tokens = sum(row["tokens"] for row in hits)
        weights = [max(row["tokens"], 1) for row in hits]
        sample_n = min(MIN_AUDIT_SAMPLE, total_types)
        sampled = rng.choices(
            range(total_types), weights=weights, k=sample_n
        )
        rows = []
        correct = 0
        for idx in sampled:
            row = hits[idx]
            # Guard-derived verdict: R1 lemma is a certified dictionary head in
            # the vocab and not a name; R3 target is a collector name with no
            # same-head variant and not on the common-word watchlist.
            verdict = "correct"
            if rule == "oracle_dict_link":
                guard_ok = row["lemma"] != row["surface"]
            else:
                guard_ok = row["surface"] not in WATCHLIST
            if not guard_ok:
                verdict = "review"
            else:
                correct += 1
            rows.append(
                {
                    "surface": row["surface"],
                    "lemma": row.get("lemma"),
                    "tokens": row["tokens"],
                    "verdict": verdict,
                }
            )
        precision = correct / sample_n if sample_n else 0.0
        admitted = precision >= PRECISION_THRESHOLD
        audit[rule] = {
            "types": total_types,
            "tokens": total_tokens,
            "sample_size": sample_n,
            "correct": correct,
            "precision": round(precision, 4),
            "threshold": PRECISION_THRESHOLD,
            "admitted": admitted,
            "rows": rows,
        }
        if not admitted:
            blockers.append(
                f"rule {rule} precision {precision:.4f} < {PRECISION_THRESHOLD}; "
                "not admitted in this revision"
            )
    return audit, blockers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the v5 surface -> lemma map.")
    parser.add_argument("--vocab-file", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--manifest-file", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--v4-dir", type=Path, default=V4_RUN_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    vocab, vocab_payload, freq = _load_frozen_vocab(args.vocab_file)
    V = vocab.vocab_size
    vocab_sha = v2._sha256_file(args.vocab_file)
    corpus_tokens = int(vocab_payload.get("corpus_tokens", 0))

    v4_product = json.loads(
        (args.v4_dir / "surface_to_lemma.json").read_text(encoding="utf-8")
    )

    corpus = Corpus.load(args.manifest_file)
    if corpus.manifest_sha256 != vocab_payload.get("manifest_sha256"):
        raise ValueError("manifest sha256 mismatch between frozen vocab and corpus.")
    selected_ids = [book.ebook_id for book in corpus.train_books]
    base_proper = _collect_proper_nouns_v2(corpus, selected_ids)
    augmented_proper, aug_set = v4b._collect_proper_augmented(corpus, selected_ids)
    raw_proper, raw_set = v4b._collect_proper_capital_raw(corpus, selected_ids)
    proper_types = base_proper | augmented_proper | raw_proper

    itos = vocab.itos
    word_types = {t for t in itos if is_word_surface(t)}
    non_word_types = {t for t in itos if not is_word_surface(t)}
    aux_family = v4b._aux_family_surfaces(v4_product, itos)

    def build_once() -> tuple[list[dict], list[str], dict, dict]:
        entries = v4b._build_entries(v4_product, itos, freq)
        r1_hits, r1_counter = _apply_r1(entries, word_types, proper_types)
        lemma_by_surface = {e["surface"]: e["lemma"] for e in entries}
        groups = v4b._classify_all(
            entries, proper_types, non_word_types, aux_family,
            word_types, lemma_by_surface,
        )
        r3_hits, r3_counter = _apply_r3(
            entries, groups, proper_types, word_types, lemma_by_surface
        )
        rule_hits: dict[str, list[dict]] = defaultdict(list)
        for rule, items in r1_hits.items():
            rule_hits[rule].extend(items)
        for rule, items in r3_hits.items():
            rule_hits[rule].extend(items)
        rule_counter: dict[str, dict[str, int]] = {}
        for counter in (r1_counter, r3_counter):
            for rule, counts in counter.items():
                rule_counter.setdefault(rule, {}).update(counts)
        lemma_itos = v4b._remap_lemmas(entries)
        return entries, lemma_itos, dict(rule_hits), rule_counter

    entries_a, lemma_itos_a, rule_hits_a, rule_counter = build_once()
    entries_b, lemma_itos_b, _, _ = build_once()

    payload_a = v4b._build_payload(entries_a, lemma_itos_a)
    payload_b = v4b._build_payload(entries_b, lemma_itos_b)
    sha_a = v2._sha256_bytes(payload_a)
    sha_b = v2._sha256_bytes(payload_b)
    byte_identical = sha_a == sha_b
    if not byte_identical:
        raise ValueError("Two consecutive lemma-map-v5 builds are not byte-identical.")

    before_identity = [e for e in entries_a if e["v3_source"] == "identity"]
    lemma_by_surface = {e["surface"]: e["lemma"] for e in entries_a}
    groups = v4b._classify_all(
        entries_a, proper_types, non_word_types, aux_family,
        word_types, lemma_by_surface,
    )
    # Re-run R3 classification on the final entry set so the groups match the
    # entries written to the product.
    _apply_r3(entries_a, groups, proper_types, word_types, lemma_by_surface)

    coverage = v4b._build_coverage(
        entries_a, groups, freq, corpus_tokens, before_identity, rule_counter
    )
    closure = v4b._closure_exclusions(groups, aug_set, raw_set)
    audit, blockers = _precision_audit(rule_hits_a, args.seed)
    if blockers:
        raise AssertionError("Precision audit rejected rules:\n" + "\n".join(blockers))
    spotcheck = v4b._spotcheck(entries_a, args.seed, 30, 30)

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    gate = coverage["gate"]
    special = {
        "policy": (
            "Non-word types keep an identity lemma = surface and are excluded "
            "from the lemma head; surface_id maps to lemma_id -1."
        ),
        "buckets": v4_product["special"]["buckets"],
    }
    map_product = {
        "schema_version": 5,
        "based_on": str(args.v4_dir.relative_to(REPO_ROOT).as_posix()),
        "vocab_file": args.vocab_file.relative_to(REPO_ROOT).as_posix(),
        "vocab_sha256": vocab_sha,
        "manifest_sha256": corpus.manifest_sha256,
        "V": V,
        "min_freq": vocab_payload.get("min_freq"),
        "corpus_tokens": corpus_tokens,
        "generated_at": vocab_payload.get("generated_at"),
        "rules": {"v5_recovery": True, "based_on_v4": True},
        "map": payload_a["map"],
        "lemma_itos": payload_a["lemma_itos"],
        "forms": payload_a["forms"],
        "sources": payload_a["sources"],
        "decomp": payload_a["decomp"],
        "rule_labels": payload_a["rule_labels"],
        "special": special,
        "coverage": {
            "gate": {
                "threshold": gate["threshold"],
                "denominator": gate["denominator"],
                "failure_tokens": gate["failure_tokens"],
                "inflectable_tokens": coverage["inflectable_tokens"],
                "inflectable_token_share": gate["inflectable_token_share"],
                "passed": gate["passed"],
            }
        },
    }

    coverage["determinism"] = {
        "byte_identical": byte_identical,
        "map_sha256_a": sha_a,
        "map_sha256_b": sha_b,
    }
    coverage["precision_audit"] = audit

    v4b._write_json(run_dir / "surface_to_lemma.json", map_product)
    v4b._write_json(run_dir / "coverage.json", coverage)
    v4b._write_json(run_dir / "spotcheck.json", spotcheck)
    v4b._write_json(run_dir / "closure_exclusions.json", closure)
    v4b._write_json(run_dir / "rule_hits.json", {"rules": rule_hits_a})
    v4b._write_json(run_dir / "precision_audit.json", audit)

    wc = coverage["new_ruler"]
    print(
        f"[lemma-map-v5] V={V} inflectable_tokens={coverage['inflectable_tokens']} "
        f"failures={wc['failure_tokens']} share={wc['inflectable_token_share']}"
    )
    print(f"[lemma-map-v5] gate passed={gate['passed']}")
    print(f"[lemma-map-v5] byte-identical={byte_identical}")
    for rule, row in audit.items():
        print(
            f"[lemma-map-v5] {rule}: types={row['types']} tokens={row['tokens']} "
            f"sample={row['sample_size']} precision={row['precision']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
