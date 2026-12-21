"""Package the frozen v2 corpus, vocabulary, subset, and lemma map for Google Colab.

Builds ``dist/comp3057_v2_data.zip`` preserving repository-relative POSIX paths
so extracting it into the cloned repository root on Colab restores every data
file needed for v2 training and A13 lemma-form experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import PROJECT_ROOT  # noqa: E402


def collect_files(root: Path, include_code: bool = False) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()

    def add(rel: str) -> None:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required data file: {p}")
        if p not in seen:
            seen.add(p)
            files.append(p)

    manifest_rel = "data/corpus/manifest_v2.json"
    add(manifest_rel)
    manifest = json.loads((root / manifest_rel).read_text(encoding="utf-8"))
    for book in manifest["books"]:
        add(book["path"])

    for rel in (
        "data/corpus/vocab_mf4.json",
        "data/corpus/subsets/half_4245162_seed42.json",
        "runs/2026-12-06-lemma-map-v5/surface_to_lemma.json",
        "runs/2026-12-06-lemma-map-v5/lemma_stats.json",
        "runs/2026-12-06-lemma-map-v5/coverage.json",
    ):
        if (root / rel).is_file():
            add(rel)

    # Also ensure all 10 base book files are included
    for p in sorted((root / "data" / "books").glob("pg*.txt")):
        if p not in seen:
            seen.add(p)
            files.append(p)

    if include_code:
        for rel in (
            "requirements.txt",
            "code/train.py",
            "code/predict.py",
            "code/tools/eval_v2_baselines.py",
            "code/tools/dump_token_losses.py",
            "code/tools/bootstrap_delta.py",
        ):
            if (root / rel).is_file():
                add(rel)
        for p in sorted((root / "code" / "nwlm").glob("*.py")):
            if p not in seen:
                seen.add(p)
                files.append(p)

    return files


def build_zip(root: Path, out_zip: Path, include_code: bool = False) -> tuple[int, str, int]:
    files = collect_files(root, include_code=include_code)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            arcname = path.relative_to(root).as_posix()
            zf.write(path, arcname=arcname)

    digest = hashlib.sha256()
    with out_zip.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return len(files), digest.hexdigest(), out_zip.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Bundle v2 corpus & artifacts for Google Colab.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output zip path.",
    )
    parser.add_argument(
        "--include-code",
        action="store_true",
        help="Also bundle code/train.py, code/predict.py, code/nwlm/*.py, and requirements.txt.",
    )
    args = parser.parse_args()
    default_name = "comp3057_colab_full.zip" if args.include_code else "comp3057_v2_data.zip"
    out_zip = Path(args.out) if args.out else PROJECT_ROOT / "dist" / default_name
    count, sha256, size_bytes = build_zip(PROJECT_ROOT, out_zip, include_code=args.include_code)
    print(
        f"[Pack] {count} files -> {out_zip} "
        f"({size_bytes / (1024 * 1024):.2f} MiB, sha256={sha256})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
