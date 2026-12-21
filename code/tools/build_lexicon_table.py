"""CLI: build the dictionary-driven v2 lemma/form tables (products a and b).

Product (a) is spec-literal: round-trip admission uses the frozen
:func:`nwlm.morphology.realize`. Product (b) is the counterfactual variant: the
same builder, vocabulary and arbitration, but round-trip uses the orthographic
realizer :func:`nwlm.orthographic.realize_orthographic`.

Usage (absolute project interpreter; the PATH ``python`` has no torch)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' tools\\build_lexicon_table.py

Optional arguments:

  ``--run-dir``   Output run directory (default ``runs/2026-12-03-lemma-table-v2``).
  ``--min-freq``  Surface vocabulary frequency threshold (default 3, frozen).
  ``--data-dir``  Override the books directory.
  ``--verbose``   Print pipeline progress.

The builder never trains a model, never locks the GPU clock and never writes
into the old ``runs/2026-11-26-morph/data`` directory. It aborts before writing
partial JSON when the vocabulary does not reproduce the fixed 10542 surfaces /
806849 tokens, or when a structure invariant fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data  # noqa: E402
from nwlm.lexicon import build_lexicon_tables, validate_lexicon  # noqa: E402
from nwlm.morphology import realize  # noqa: E402
from nwlm.orthographic import realize_orthographic  # noqa: E402

GIT_EXE = Path(r"D:\Desktop\作业\Git\cmd\git.exe")

# Fixed reproduction targets from the Stage-1 vocabulary (train slice only).
EXPECTED_SURFACES = 10_542
EXPECTED_WORD_TOKENS = 806_849

PRODUCTS = {
    "a_spec_literal": {
        "subdir": Path(""),
        "realizer": realize,
        "realizer_name": "nwlm.morphology.realize",
        "note": "Spec-literal product: round-trip admission uses the frozen unmodified realize().",
    },
    "b_orthographic": {
        "subdir": Path("variants") / "orthographic",
        "realizer": realize_orthographic,
        "realizer_name": "nwlm.orthographic.realize_orthographic",
        "note": (
            "Counterfactual variant: identical builder, vocabulary and arbitration; "
            "round-trip uses the orthographic realizer (silent-e reduction, final "
            "consonant doubling, y-restoration, IRREGULAR inversion)."
        ),
    },
}

def _snapshot_source_files() -> list[Path]:
    files = sorted((_CODE_DIR / "nwlm").glob("*.py"))
    files.append(_CODE_DIR / "tools" / "build_lexicon_table.py")
    files.append(_CODE_DIR / "tools" / "validate_lexicon_table.py")
    files.append(_CODE_DIR / "tests" / "test_morph_lexicon.py")
    return [path for path in files if path.exists()]


def _serialize(payload: object) -> bytes:
    """Deterministic JSON bytes: sorted keys, fixed indent, ASCII-safe."""
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _sha256_bytes(payload: object) -> str:
    return hashlib.sha256(_serialize(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str:
    exe = GIT_EXE if GIT_EXE.exists() else "git"
    try:
        result = subprocess.run(
            [str(exe), "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _toolchain() -> dict[str, str]:
    info: dict[str, str] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda or "unknown"
    except ImportError:
        info["torch_version"] = "not-installed"
    try:
        import lemminflect

        info["lemminflect_version"] = getattr(lemminflect, "__version__", "unknown")
    except ImportError:
        info["lemminflect_version"] = "not-installed"
    return info


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build v2 oracle lemma/form tables.")
    default_run = _REPO_ROOT / "runs" / "2026-12-03-lemma-table-v2"
    parser.add_argument("--run-dir", type=Path, default=default_run)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _build_one(
    vocab,
    train_tokens: list[str],
    realizer,
    realizer_name: str,
    out_dir: Path,
) -> dict:
    """Build one product twice, validate, write JSONs, return provenance record."""
    tables_a = build_lexicon_tables(vocab, train_tokens, realizer=realizer, min_freq=3)
    tables_b = build_lexicon_tables(vocab, train_tokens, realizer=realizer, min_freq=3)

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
        raise ValueError(f"Two consecutive builds are not byte-identical for {realizer_name}.")

    checks = validate_lexicon(tables_a, vocab, realizer)
    failed = [check for check in checks if not check["passed"]]
    if failed:
        for check in failed:
            print(f"[Lexicon] INVARIANT FAILED: {check['name']} | {check['detail']}")
        raise ValueError(f"Structure invariants failed for {realizer_name}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict] = {}
    for filename, payload in payloads_a.items():
        path = out_dir / filename
        path.write_bytes(_serialize(payload))
        written[filename] = {
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }

    entries = tables_a.surface_map["entries"]
    total_tokens = sum(entry["freq"] for entry in entries)
    roundtrip_types = len(tables_a.roundtrip_surfaces)
    roundtrip_tokens = sum(
        entry["freq"] for entry in entries if entry["surface"] in tables_a.roundtrip_surfaces
    )
    return {
        "realizer": realizer_name,
        "output_dir": out_dir.as_posix(),
        "files": written,
        "determinism": {
            "build_a_sha256": hashes_a,
            "build_b_sha256": hashes_b,
            "byte_identical": byte_identical,
        },
        "invariants": checks,
        "sizes": {
            "lemmas": tables_a.lemma_vocab["size"],
            "surface_entries": len(entries),
            "unmapped": tables_a.surface_map["coverage"]["unmapped"],
            "word_tokens": total_tokens,
            "roundtrip_types": roundtrip_types,
            "roundtrip_tokens": roundtrip_tokens,
            "oracle_missing_types": len(tables_a.oracle_missing),
            "fallback_types": len(tables_a.fallback_surfaces),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    cfg = Config(min_freq=args.min_freq)
    if args.data_dir is not None:
        cfg = Config(min_freq=args.min_freq, data_dir=args.data_dir)

    data = prepare_data(cfg, verbose=args.verbose)
    train_tokens = [token for segment in data.train_segments for token in segment.raw]

    # Reproduction gate: same Stage-1 vocabulary as the old build.
    from nwlm.morphology import is_word_surface

    word_types = {token for token in data.vocab.itos if is_word_surface(token)}
    word_token_count = sum(
        1 for token in train_tokens if token in word_types
    )
    if len(word_types) != EXPECTED_SURFACES or word_token_count != EXPECTED_WORD_TOKENS:
        raise ValueError(
            "Vocabulary reproduction failed: "
            f"word_types={len(word_types)} expected={EXPECTED_SURFACES}; "
            f"word_tokens={word_token_count} expected={EXPECTED_WORD_TOKENS}. "
            "Stop and report the mismatch; do not adjust the table."
        )

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    product_records: dict[str, dict] = {}
    for product_key, spec in PRODUCTS.items():
        out_dir = run_dir / spec["subdir"]
        record = _build_one(
            data.vocab,
            train_tokens,
            realizer=spec["realizer"],
            realizer_name=spec["realizer_name"],
            out_dir=out_dir,
        )
        record["note"] = spec["note"]
        product_records[product_key] = record
        print(
            f"[Lexicon] {product_key}: lemmas={record['sizes']['lemmas']} "
            f"surfaces={record['sizes']['surface_entries']} "
            f"roundtrip_types={record['sizes']['roundtrip_types']} "
            f"roundtrip_tokens={record['sizes']['roundtrip_tokens']}"
        )

    # Code snapshot: exact executed source files copied under code_snapshot/.
    snapshot_dir = run_dir / "code_snapshot"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_files: dict[str, dict] = {}
    for source in _snapshot_source_files():
        rel = source.relative_to(_CODE_DIR).as_posix()
        dest = snapshot_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        snapshot_files[rel] = {
            "sha256": _sha256_file(source),
            "bytes": source.stat().st_size,
        }

    manifest = {
        "schema_version": 1,
        "git_commit": _git_head(),
        "toolchain": _toolchain(),
        "command_line": [sys.executable, *sys.argv],
        "parsed_arguments": {
            "run_dir": args.run_dir.as_posix(),
            "min_freq": args.min_freq,
            "data_dir": args.data_dir.as_posix() if args.data_dir else None,
            "verbose": args.verbose,
        },
        "vocabulary_reproduction": {
            "word_types": len(word_types),
            "expected_word_types": EXPECTED_SURFACES,
            "word_tokens": word_token_count,
            "expected_word_tokens": EXPECTED_WORD_TOKENS,
            "min_freq": args.min_freq,
            "split": "train slice only; tokeniser, punctuation set and Vocabulary reused from nwlm.data",
        },
        "products": product_records,
        "code_snapshot": snapshot_files,
        "design_notes": [
            "Product (a) is spec-literal: round-trip admission uses the unmodified realize().",
            "Product (b) is a counterfactual with the corrected orthographic realizer.",
            "Corroboration counts distinct surface-form sets only; candidate-instance counts are not used.",
            "No threshold was tuned to change which lemma wins; arbitration order is fixed in nwlm.lexicon.",
        ],
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[Lexicon] Wrote manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
