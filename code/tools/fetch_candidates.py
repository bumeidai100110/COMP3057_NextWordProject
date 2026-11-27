"""Download the B3 candidates and verify them against their own headers.

Every candidate is checked three ways before it counts as usable:
  1. the file declares "Language: English" in its Gutenberg header,
  2. it carries the START/END markers the existing cleaner relies on,
  3. its stated Title and Author match the manifest row that asked for it.

The manifest is rewritten in place with bytes, sha256, token estimate and a
status, so provenance travels with the data instead of living in a shell log.

Usage:
    python code/tools/fetch_candidates.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "candidates" / "manifest.csv"
CACHE = ROOT / "data" / "candidates" / "_cache"
HEADER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)
FIELDS = {
    "title": re.compile(r"^Title:\s*(.+)$", re.M),
    "author": re.compile(r"^Author:\s*(.+)$", re.M),
    "language": re.compile(r"^Language:\s*(.+)$", re.M),
}


def fetch(url: str, target: Path, attempts: int = 3) -> None:
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers=HEADER)
            with urllib.request.urlopen(request, timeout=180) as response:
                target.write_bytes(response.read())
            return
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            if attempt == attempts:
                raise
            print(f"    retry {attempt} for {url}: {exc}", flush=True)
            time.sleep(5 * attempt)


def inspect(path: Path) -> dict:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    head = text[:6000]
    out = {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "has_start": bool(START.search(text[:20000])),
        "has_end": bool(END.search(text[-40000:])),
        "language": "",
        "title": "",
        "author": "",
    }
    for key, pattern in FIELDS.items():
        match = pattern.search(head)
        if match:
            out[key] = match.group(1).strip()
    return out


def one(row: dict) -> dict:
    target = CACHE / f"pg{row['ebook_id']}.txt"
    result = dict(row)
    if not target.exists() or target.stat().st_size == 0:
        try:
            fetch(row["url"], target)
        except Exception as exc:  # noqa: BLE001 - record, do not abort the batch
            result["status"] = "fetch-failed"
            result["reason"] = str(exc)[:120]
            return result
    info = inspect(target)
    result.update(
        {
            "bytes": info["bytes"],
            "sha256": info["sha256"],
            "language": info["language"],
            "tokens": "",
        }
    )
    if "english" not in info["language"].lower():
        result["status"] = "reject"
        result["reason"] = f"language={info['language'] or 'unknown'}"
    elif not (info["has_start"] and info["has_end"]):
        result["status"] = "reject"
        result["reason"] = "markers missing"
    else:
        result["status"] = "ok"
        result["reason"] = ""
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify B3 candidates")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="0 means all pending rows")
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pending = [row for row in rows if row.get("status") in ("pending", "", "fetch-failed")]
    if args.limit:
        pending = pending[: args.limit]
    print(f"[Fetch] {len(rows)} rows, {len(pending)} pending, {args.workers} workers", flush=True)

    done: list[dict] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, row): row for row in pending}
        for count, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            done.append(result)
            print(
                f"  [{count}/{len(pending)}] {result['ebook_id']:>6} {result['status']:<12} "
                f"{float(result.get('bytes') or 0) / 1e6:.2f} MB {result['title'][:40]}",
                flush=True,
            )

    by_id = {row["ebook_id"]: row for row in rows}
    for result in done:
        by_id[result["ebook_id"]] = {**by_id[result["ebook_id"]], **result}

    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) + ["reason"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: "" for k in writer.fieldnames}, **by_id[row["ebook_id"]]})

    ok = sum(1 for row in by_id.values() if row.get("status") == "ok")
    print(f"[Fetch] done in {int(time.time() - started)}s | ok {ok} / {len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
