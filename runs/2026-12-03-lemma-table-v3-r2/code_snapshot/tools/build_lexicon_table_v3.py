"""Build the v3 linguistically defensible lemma/form tables.

Pipeline:

1. Load the Stage-1 vocabulary through :func:`nwlm.data.prepare_data` (eight
   base training books only). Held-out books 105 / 1400 are verified as
   ``test`` and kept out of every training / validation / Test-ID stream by
   :mod:`nwlm.held_out`.
2. Write the pre-launch code snapshot and sha256 manifest.
3. Build the v3 tables twice through :func:`nwlm.lexicon_v3.build_lexicon_v3`;
   the two products must be byte-identical.
4. Run the v3 structure invariants, then write ``surface_map.json``,
   ``form_table.json`` and ``lemma_vocab.json`` plus stats, audit and
   comparison-bridge records into the new run directory.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lexicon_table_v3.py
    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lexicon_table_v3.py --run-dir runs/<dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data  # noqa: E402
from nwlm.held_out import (  # noqa: E402
    HeldOutLeakError,
    scan_token_stream,
    verify_roles,
    verify_train_segments,
)
from nwlm.lexicon_v3 import build_lexicon_v3, validate_v3  # noqa: E402
from nwlm.morphology import is_word_surface  # noqa: E402
from nwlm.provenance import collect_snapshot  # noqa: E402

EXPECTED_SURFACES = 10_542
EXPECTED_WORD_TOKENS = 806_849
FORM_CLASSES = ("base", "s", "ed", "ing", "er", "est", "ly", "'s", "irregular-past")

# Read-only reference products used for the attribution bridge.
REFERENCE_RUN = CODE_ROOT.parent / "runs" / "2026-12-03-lemma-table-v2"
COMPARISON_JSON = REFERENCE_RUN / "C_comparison.json"


def _sha256_bytes(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _serialize(payload: object) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _form_token_counts(tables) -> dict[str, int]:
    counts = {form: 0 for form in FORM_CLASSES}
    for entry in tables.surface_map["entries"]:
        counts[entry["form"]] += entry["freq"]
    return counts


def _load_reference_bridge() -> dict[str, dict[str, int]]:
    if not COMPARISON_JSON.exists():
        return {}
    payload = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    bridge: dict[str, dict[str, int]] = {}
    for product in ("old", "b_orthographic", "a_spec_literal"):
        block = payload.get(product)
        if block and "form_tokens" in block:
            bridge[product] = block["form_tokens"]
    return bridge


def _ambiguity_list(tables, lemma_by_id: dict[int, str]) -> list[dict]:
    """Homograph surfaces where the dictionary offers more than one family."""
    from lemminflect import getAllLemmas

    ambiguous: list[dict] = []
    for entry in tables.surface_map["entries"]:
        surface = entry["surface"]
        readings = getAllLemmas(surface) or {}
        lemmas = sorted({lemma for items in readings.values() for lemma in items})
        if len(lemmas) > 1:
            ambiguous.append(
                {
                    "surface": surface,
                    "chosen_lemma": lemma_by_id[entry["lemma_id"]],
                    "chosen_form": entry["form"],
                    "oracle_lemmas": lemmas,
                    "freq": entry["freq"],
                }
            )
    ambiguous.sort(key=lambda row: -row["freq"])
    return ambiguous


def _unattested_with_citing(tables, vocab, lemma_by_id: dict[int, str]) -> list[dict]:
    """Lemmas not themselves an attested surface, with their citing surfaces."""
    from collections import defaultdict

    word_types = {token for token in vocab.itos if is_word_surface(token)}
    citing: dict[str, set[str]] = defaultdict(set)
    for entry in tables.surface_map["entries"]:
        citing[lemma_by_id[entry["lemma_id"]]].add(entry["surface"])
    rows = []
    for row in tables.lemma_vocab["lemmas"]:
        if row["lemma"] not in word_types:
            rows.append(
                {
                    "lemma": row["lemma"],
                    "citing_surfaces": sorted(citing[row["lemma"]]),
                    "total_freq": row["total_freq"],
                }
            )
    rows.sort(key=lambda item: item["lemma"])
    return rows


# Tool scripts executed by this rebuild (driver + offline irregular generator)
# are retained alongside the package snapshot so the run is reconstructible.
TOOL_SCRIPTS = [
    "tools/build_lexicon_table_v3.py",
    "tools/generate_irregular_data.py",
]


def _retain_tool_scripts(run_dir: Path) -> None:
    """Copy the executed tool scripts into the snapshot and hash them."""
    snapshot_dir = run_dir / "code_snapshot"
    manifest_path = snapshot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in TOOL_SCRIPTS:
        source = CODE_ROOT / rel
        if not source.exists():
            continue
        dest = snapshot_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        manifest["files"][rel] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "bytes": source.stat().st_size,
        }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build v3 oracle lemma/form tables.")
    parser.add_argument("--run-dir", type=Path, default=CODE_ROOT.parent / "runs" / "2026-12-03-lemma-table-v3")
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    cfg = Config(min_freq=args.min_freq)
    if args.data_dir is not None:
        cfg = Config(min_freq=args.min_freq, data_dir=args.data_dir)

    # Held-out guard: roles and stream separation before any table work.
    verify_roles()
    data = prepare_data(cfg, verbose=args.verbose)
    verify_train_segments(data.train_segments)
    verify_train_segments(data.val_segments)
    verify_train_segments(data.test_id_segments)
    train_tokens = [token for segment in data.train_segments for token in segment.raw]
    scan_token_stream(train_tokens, cfg.data_dir)

    word_types = {token for token in data.vocab.itos if is_word_surface(token)}
    word_token_count = sum(1 for token in train_tokens if token in word_types)
    if len(word_types) != EXPECTED_SURFACES or word_token_count != EXPECTED_WORD_TOKENS:
        raise ValueError(
            "Vocabulary reproduction failed: "
            f"word_types={len(word_types)} expected={EXPECTED_SURFACES}; "
            f"word_tokens={word_token_count} expected={EXPECTED_WORD_TOKENS}."
        )

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    # Pre-launch snapshot: source files, sha256, git HEAD, toolchain, config.
    collect_snapshot(
        run_dir,
        command_line=[sys.executable, *sys.argv],
        extras={
            "config": cfg.to_resolved_dict(),
            "expected_surfaces": EXPECTED_SURFACES,
            "expected_word_tokens": EXPECTED_WORD_TOKENS,
            "held_out_ids": sorted(held_out for held_out in (105, 1400)),
        },
    )
    _retain_tool_scripts(run_dir)

    proper_types = {data.vocab.itos[i] for i in data.proper_noun_ids}

    tables_a = build_lexicon_v3(
        data.vocab, train_tokens, proper_types=proper_types, data_dir=cfg.data_dir
    )
    tables_b = build_lexicon_v3(
        data.vocab, train_tokens, proper_types=proper_types, data_dir=cfg.data_dir
    )

    payloads_a = {
        "lemma_vocab.json": tables_a.lemma_vocab,
        "surface_map.json": tables_a.surface_map,
        "form_table.json": tables_a.form_table,
    }
    payloads_b = {
        "lemma_vocab.json": tables_b.lemma_vocab,
        "surface_map.json": tables_b.surface_map,
        "form_table.json": tables_b.form_table,
    }
    hashes_a = {name: _sha256_bytes(payload) for name, payload in payloads_a.items()}
    hashes_b = {name: _sha256_bytes(payload) for name, payload in payloads_b.items()}
    byte_identical = hashes_a == hashes_b
    if not byte_identical:
        raise ValueError("Two consecutive v3 builds are not byte-identical.")

    checks = validate_v3(tables_a, data.vocab)
    failed = [check for check in checks if not check["passed"]]
    if failed:
        for check in failed:
            print(f"[v3] INVARIANT FAILED: {check['name']} | {check['detail']}")
        raise ValueError("v3 structure invariants failed.")

    out_dir = run_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict] = {}
    for filename, payload in payloads_a.items():
        path = out_dir / filename
        path.write_bytes(_serialize(payload))
        written[filename] = {"sha256": _sha256_file(path), "bytes": path.stat().st_size}

    entries = tables_a.surface_map["entries"]
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables_a.lemma_vocab["lemmas"]}
    form_tokens = _form_token_counts(tables_a)
    total_tokens = sum(form_tokens.values())
    reference = _load_reference_bridge()

    stats = {
        "sizes": {
            "lemmas": tables_a.lemma_vocab["size"],
            "surface_entries": len(entries),
            "word_types": tables_a.surface_map["coverage"]["word_types"],
            "unmapped": tables_a.surface_map["coverage"]["unmapped"],
            "non_word_excluded": tables_a.surface_map["coverage"]["non_word_excluded"],
            "word_tokens": total_tokens,
            "roundtrip_types": len(tables_a.roundtrip_surfaces),
            "fallback_types": len(tables_a.fallback_surfaces),
            "oracle_missing_types": len(tables_a.oracle_missing),
        },
        "form_tokens": form_tokens,
        "form_token_share": {
            form: round(count / total_tokens, 4) for form, count in form_tokens.items()
        },
        "form_types": {
            form: sum(1 for e in entries if e["form"] == form) for form in FORM_CLASSES
        },
        "reference_form_tokens": reference,
        "audit": {key: sorted(value) for key, value in tables_a.audit.items()},
        "unattested_corroborated_lemmas": _unattested_with_citing(
            tables_a, data.vocab, lemma_by_id
        ),
        "ambiguities": _ambiguity_list(tables_a, lemma_by_id),
    }

    manifest = {
        "schema_version": 1,
        "realizer": "nwlm.realization.realize",
        "builder": "nwlm.lexicon_v3.build_lexicon_v3",
        "output_dir": out_dir.as_posix(),
        "files": written,
        "determinism": {
            "build_a_sha256": hashes_a,
            "build_b_sha256": hashes_b,
            "byte_identical": byte_identical,
        },
        "invariants": checks,
        "stats": stats,
    }
    (run_dir / "manifest.json").write_bytes(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )

    print(f"[v3] lemmas={stats['sizes']['lemmas']} surfaces={len(entries)} "
          f"unmapped={stats['sizes']['unmapped']} tokens={total_tokens}")
    for form in FORM_CLASSES:
        print(f"[v3] {form:16s} {form_tokens[form]:7d} {stats['form_token_share'][form]:.4f}")
    print(f"[v3] byte-identical={byte_identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
