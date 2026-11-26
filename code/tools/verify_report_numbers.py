"""Cross-check markdown numbers against the JSON evidence they claim to come from.

The report and the zone documents quote many decimals. Each of them must trace
back to a JSON artifact produced by a run; a decimal that no JSON supports is
either a derived value (and must be justified) or a drifted transcription.

Two verdicts are produced:

* ``FAIL`` - a deprecated figure is still present in the text (hard stop).
* ``REVIEW`` - a decimal that no JSON value rounds to at the quoted precision.
  Derived percentages land here by design; the reviewer decides whether the
  derivation is stated.

Usage:
    python code/tools/verify_report_numbers.py --files report/x.md agent.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Individual decimals, optional sign, optional thousands separators.
DECIMAL_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
PERCENT_SUFFIX_RE = re.compile(r"\s*%")

# Deprecated OOV figures from the pre-diagnostic documentation. They must not
# reappear: the authoritative band counts live in data/oov_analysis.json.
# The leading negative lookbehind keeps "65.37%" or "5.63%" from matching the
# "37%"/"63%" patterns: the deprecated figures are standalone percentages only.
FORBIDDEN_PATTERNS = (
    re.compile(r"(?<![\d.])37(?:\.0)?\s*%"),
    re.compile(r"(?<![\d.])26\.5\s*%"),
    re.compile(r"(?<![\d.])10\.5\s*%"),
    re.compile(r"(?<![\d.])63(?:\.0)?\s*%"),
)

DEFAULT_JSON_GLOBS = (
    "runs/*/results/*.json",
    "runs/*/results/**/*.json",
    "runs/*/data/*.json",
    "runs/*/diagnostics/*.json",
    "runs/*/reeval/*.json",
)


def collect_numbers(node, sink: list[float]) -> None:
    """Recursively collect every finite number found in parsed JSON."""
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        value = float(node)
        if value == value and abs(value) != float("inf"):
            sink.append(value)
        return
    if isinstance(node, dict):
        for value in node.values():
            collect_numbers(value, sink)
    elif isinstance(node, list):
        for value in node:
            collect_numbers(value, sink)


def load_allowlist(globs: tuple[str, ...]) -> tuple[list[float], list[str]]:
    """Load JSON artifacts and return their numbers plus the files read."""
    values: list[float] = []
    sources: list[str] = []
    for pattern in globs:
        for path in sorted(PROJECT_ROOT.glob(pattern)):
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                print(f"[Warn] unreadable JSON {path}: {error}")
                continue
            collect_numbers(payload, values)
            sources.append(str(path.relative_to(PROJECT_ROOT)))
    return values, sources


def rounds_to(values: list[float], token: float, decimals: int, percent: bool) -> bool:
    """True when some JSON value rounds to ``token`` at ``decimals`` places."""
    targets = [token]
    if percent:
        targets.append(token / 100.0)
    for value in values:
        for candidate in (value, value * 100.0):
            for target in targets:
                if abs(round(candidate, decimals) - target) <= 1e-9:
                    return True
    return False


def scan_file(path: Path, values: list[float], strict: bool) -> dict:
    """Scan one markdown file and return its verdict plus review items."""
    text = path.read_text(encoding="utf-8")
    forbidden_hits: list[str] = []
    for pattern in FORBIDDEN_PATTERNS:
        for match in pattern.finditer(text):
            line_no = text[: match.start()].count("\n") + 1
            forbidden_hits.append(f"{pattern.pattern} @ line {line_no}")

    review: list[str] = []
    checked = 0
    for match in DECIMAL_RE.finditer(text):
        raw = match.group(0)
        if "." not in raw:
            continue
        token = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1])
        if decimals > 4:
            # Machine-precision dumps are not expected in prose; skip them but
            # report the location so a reviewer can inspect if needed.
            review.append(f"{raw} (precision > 4) @ line {text[: match.start()].count(chr(10)) + 1}")
            continue
        percent = bool(PERCENT_SUFFIX_RE.match(text[match.end() : match.end() + 3]))
        checked += 1
        if not rounds_to(values, token, decimals, percent):
            line_no = text[: match.start()].count("\n") + 1
            review.append(f"{raw}{'%' if percent else ''} @ line {line_no}")

    verdict = "FAIL" if forbidden_hits else "PASS"
    return {
        "file": str(path),
        "verdict": verdict,
        "decimals_checked": checked,
        "forbidden": forbidden_hits,
        "review": review,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify markdown numbers against JSON")
    parser.add_argument(
        "--files",
        nargs="+",
        default=[
            str(PROJECT_ROOT / "report" / "M2_IMPLEMENTATION_REPORT.md"),
            str(PROJECT_ROOT / "agent.md"),
            str(PROJECT_ROOT / "README.md"),
        ],
        help="Markdown files to scan.",
    )
    parser.add_argument(
        "--json-glob",
        action="append",
        default=None,
        help="Repeatable glob (relative to the project root) selecting JSON evidence.",
    )
    parser.add_argument(
        "--max-review",
        type=int,
        default=40,
        help="Maximum review items printed per file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    globs = tuple(args.json_glob) if args.json_glob else DEFAULT_JSON_GLOBS
    values, sources = load_allowlist(globs)
    print(f"[Evidence] {len(sources)} JSON files, {len(values):,} numeric values")

    failed = False
    total_review = 0
    for raw_path in args.files:
        path = Path(raw_path)
        if not path.is_file():
            print(f"[Fail] missing file: {path}")
            failed = True
            continue
        result = scan_file(path, values, strict=True)
        name = path.name
        print(
            f"[{result['verdict']}] {name}: {result['decimals_checked']} decimals checked, "
            f"{len(result['forbidden'])} forbidden, {len(result['review'])} review"
        )
        for item in result["forbidden"]:
            print(f"    FORBIDDEN {item}")
        for item in result["review"][: args.max_review]:
            print(f"    REVIEW    {item}")
        if len(result["review"]) > args.max_review:
            print(f"    ... {len(result['review']) - args.max_review} more review items")
        total_review += len(result["review"])
        if result["verdict"] == "FAIL":
            failed = True

    print(f"[Summary] review items: {total_review}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
