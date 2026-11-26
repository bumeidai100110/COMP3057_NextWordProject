"""Check structural consistency across the zone documents and the git history.

The project keeps six zone documents plus a top-level README. They must agree on
the naming discipline, the git workflow (executable, credential helper, origin),
the deprecated figures that were retired, and the tag/commit table. This script
verifies that mechanically so the test ledger can cite a real command instead of
a human impression.

Usage:
    python code/tools/verify_doc_consistency.py --git-exe <path to git.exe> \
        --gcm-exe <path to git-credential-manager.exe>
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZONE_DOCS = (
    "agent.md",
    "code/agent.md",
    "data/agent.md",
    "runs/agent.md",
    "report/agent.md",
    "archive/agent.md",
    "README.md",
)

REQUIRED_NAMING_DOCS = ("agent.md", "code/agent.md")
REQUIRED_GIT_DOCS = ("agent.md", "README.md")

FORBIDDEN_PATTERNS = (
    re.compile(r"(?<![\d.])37(?:\.0)?\s*%"),
    re.compile(r"(?<![\d.])26\.5\s*%"),
    re.compile(r"(?<![\d.])10\.5\s*%"),
    re.compile(r"(?<![\d.])63(?:\.0)?\s*%"),
)

LEDGER_IDS = ("EVAL-13", "EVAL-14", "EVAL-15", "EVAL-16", "EVAL-17")

# Commit citations in the documents are backticked; the bare student identifier
# and other numeric tokens must not be treated as hashes.
HEX_RE = re.compile(r"`([0-9a-f]{7,40})`")


class Report:
    """Accumulate pass/fail lines and decide the process exit code."""

    def __init__(self) -> None:
        self.failed = 0
        self.checks = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks += 1
        if not ok:
            self.failed += 1
        status = "PASS" if ok else "FAIL"
        suffix = f" - {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def git_out(git_exe: str, *args: str) -> list[str] | None:
    """Run git with an absolute executable and return stdout lines."""
    try:
        completed = subprocess.run(
            [git_exe, "-C", str(PROJECT_ROOT), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as error:
        print(f"[Warn] git invocation failed: {error}")
        return None
    if completed.returncode != 0:
        print(f"[Warn] git {' '.join(args)} exited {completed.returncode}: {completed.stderr.strip()}")
        return None
    return [line for line in completed.stdout.splitlines() if line.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify documentation consistency")
    parser.add_argument("--git-exe", default="git", help="Absolute path to git executable.")
    parser.add_argument(
        "--gcm-exe",
        default=None,
        help="Absolute path to git-credential-manager; when given, it must appear in the git docs.",
    )
    parser.add_argument(
        "--origin",
        default="https://github.com/bumeidai100110/COMP3057_NextWordProject.git",
        help="Expected origin URL recorded in the docs.",
    )
    parser.add_argument(
        "--skip-git",
        action="store_true",
        help="Skip the checks that need a live repository.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    report = Report()

    missing = [name for name in ZONE_DOCS if not (PROJECT_ROOT / name).is_file()]
    report.check("zone documents present", not missing, ", ".join(missing) if missing else "7/7")

    naming = []
    for name in REQUIRED_NAMING_DOCS:
        text = read(PROJECT_ROOT / name).lower()
        naming.append("naming" in text and "discipline" in text)
    report.check("naming discipline documented", all(naming), "root + code agent.md")

    git_docs = []
    for name in REQUIRED_GIT_DOCS:
        text = read(PROJECT_ROOT / name)
        has_exe = "git.exe" in text
        has_gcm = ("credential-manager" in text) or (args.gcm_exe and args.gcm_exe in text)
        has_origin = args.origin in text
        git_docs.append(has_exe and bool(has_gcm) and has_origin)
    report.check("git workflow documented", all(git_docs), "executable + credential helper + origin")

    if args.gcm_exe:
        gcm = Path(args.gcm_exe)
        report.check("credential helper exists on disk", gcm.is_file(), str(gcm))
    else:
        report.check("credential helper path supplied", False, "pass --gcm-exe to assert this")

    stale_hits = []
    for name in ZONE_DOCS:
        path = PROJECT_ROOT / name
        if not path.is_file():
            continue
        text = read(path)
        for pattern in FORBIDDEN_PATTERNS:
            if pattern.search(text):
                stale_hits.append(f"{name}:{pattern.pattern}")
    report.check("deprecated OOV figures absent", not stale_hits, ", ".join(stale_hits))

    ledger_path = PROJECT_ROOT / "runs" / "tests" / "TEST_LOG.md"
    if ledger_path.is_file():
        ledger = read(ledger_path)
        absent = [tid for tid in LEDGER_IDS if tid not in ledger]
        report.check("ledger covers this round", not absent, ", ".join(absent) if absent else "EVAL-13..EVAL-17")
    else:
        report.check("test ledger present", False, str(ledger_path))

    if not args.skip_git:
        tags = git_out(args.git_exe, "tag")
        log = git_out(args.git_exe, "log", "--format=%h %H")
        if tags is None or log is None:
            report.check("git history readable", False, f"git executable: {args.git_exe}")
        else:
            root_text = read(PROJECT_ROOT / "agent.md")
            readme_text = read(PROJECT_ROOT / "README.md")
            tag_gaps = [tag for tag in tags if tag not in root_text or tag not in readme_text]
            report.check("tags documented in root and README", not tag_gaps, ", ".join(tag_gaps))

            known = set()
            for line in log:
                for token in line.split():
                    known.add(token.lower())
                    if len(token) >= 7:
                        known.add(token[:7].lower())
            cited = set()
            for name in ZONE_DOCS:
                path = PROJECT_ROOT / name
                if path.is_file():
                    for token in HEX_RE.findall(read(path).lower()):
                        cited.add(token)
            unresolved = sorted(token for token in cited if token not in known)
            report.check(
                "cited commit hashes resolve",
                not unresolved,
                ", ".join(unresolved[:8]) if unresolved else "all cited hashes match git log",
            )

            pending = [
                name
                for name in ZONE_DOCS
                if "pending" in read(PROJECT_ROOT / name).lower()
            ]
            print(f"[Info] documents still carrying a 'pending' marker: {', '.join(pending) or 'none'}")
    else:
        print("[Skip] git-backed checks disabled via --skip-git")

    print(f"[Summary] {report.checks - report.failed}/{report.checks} checks passed")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
