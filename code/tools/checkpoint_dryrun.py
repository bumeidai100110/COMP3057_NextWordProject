"""Read-only checkpoint inventory and dry-run delete list.

Scans report/ and runs/ for checkpoint references, builds a retain set per arm
(latest epoch, best epoch, referenced file, bundle), and prints a dry-run table.
No file is deleted, moved, compressed, or renamed here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parents[1]
RUNS = ROOT / "runs"
REPORT = ROOT / "report"
STATE = ROOT / "state"

EPOCH_RE = re.compile(r"epoch_(\d+)\.pt")
ARCHIVE_DIR_RE = re.compile(r"[\\]archive[\\]")

IN_SCOPE = {
    "a19-untied256-basic-s42",
    "a15-tied256-basic-s42",
    "a16-tied256-attn-s42",
    "a17-tied256-copy-s42",
    "a18-tied256-interlyr-s42",
}

LIST_ONCE_GLOB = "2026-11-24-four-variant"


def load_queue() -> dict:
    path = STATE / "training_queue.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for entry in data.get("queue", []):
        out[entry.get("id", "")] = entry
    return out


def queue_best_epoch(q: dict, arm_dir: str) -> int | None:
    for entry in q.values():
        cp = entry.get("checkpoint") or ""
        if arm_dir in cp:
            be = entry.get("best_epoch")
            return int(be) if be else None
    return None


def history_best_epoch(arm_dir: Path) -> int | None:
    results = arm_dir / "results"
    if not results.exists():
        return None
    best = None
    best_loss = None
    for hist in results.glob("*_history.json"):
        try:
            rows = json.loads(hist.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            loss = row.get("val_loss")
            epoch = row.get("epoch")
            if loss is None or epoch is None:
                continue
            if best_loss is None or loss < best_loss:
                best_loss, best = loss, int(epoch)
    return best


def a19_best_epoch(log_path: Path) -> int | None:
    if not log_path.exists():
        return None
    best = None
    best_loss = None
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"Epoch (\d+)/30.*val ([0-9.]+)", line)
        if m:
            epoch, loss = int(m.group(1)), float(m.group(2))
            if best_loss is None or loss < best_loss:
                best_loss, best = loss, epoch
    return best


def a19_current_epoch(log_path: Path) -> int | None:
    current = None
    if not log_path.exists():
        return None
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"epoch (\d+) \| batch", line)
        if m:
            current = int(m.group(1))
    return current


def scan_references() -> tuple[dict[str, set[str]], list[dict[str, str]]]:
    per_arm: dict[str, set[str]] = {}
    global_hits: list[dict[str, str]] = []
    scan_roots = [REPORT, RUNS]
    for root in scan_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".md", ".json"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                for match in EPOCH_RE.finditer(line):
                    name = match.group(0)
                    rel = path.relative_to(ROOT)
                    arm = None
                    parts = rel.parts
                    if len(parts) >= 3 and parts[0] == "runs":
                        arm = parts[2]
                    record = {
                        "file": str(rel),
                        "line": str(lineno),
                        "match": name,
                    }
                    if arm:
                        per_arm.setdefault(arm, set()).add(name)
                    else:
                        global_hits.append(record)
    return per_arm, global_hits


def classify(name: str) -> str:
    if EPOCH_RE.fullmatch(name):
        return "epoch"
    if name.endswith(".weights.pt"):
        return "weights_dup"
    return "bundle"


def main() -> None:
    queue = load_queue()
    refs, global_hits = scan_references()

    arms: dict[str, dict] = {}
    archived_dups: list[dict] = []

    for path in RUNS.rglob("*.pt"):
        rel = path.relative_to(ROOT)
        if ARCHIVE_DIR_RE.search(str(rel)):
            continue
        parts = rel.parts
        if len(parts) < 3:
            continue
        arm_dir = parts[2]
        kind = classify(path.name)
        if kind == "weights_dup":
            archived_dups.append(
                {"arm": arm_dir, "file": path.name, "bytes": path.stat().st_size,
                 "rel": str(rel)}
            )
            continue

        arm = arms.setdefault(
            arm_dir,
            {"scope": "in_scope" if arm_dir in IN_SCOPE else "list_only",
             "dir": str(rel.parent), "files": []},
        )
        epoch_m = EPOCH_RE.fullmatch(path.name)
        arm["files"].append(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "epoch": int(epoch_m.group(1)) if epoch_m else None,
                "kind": kind,
            }
        )

    summary_arms = []
    total_delete = 0
    total_keep = 0

    for arm_dir, arm in sorted(arms.items()):
        files = sorted(arm["files"], key=lambda f: (f["epoch"] is None, f["epoch"], f["file"]))
        epochs = [f["epoch"] for f in files if f["epoch"] is not None]
        latest = max(epochs) if epochs else None
        best = queue_best_epoch(queue, arm_dir)
        if best is None:
            for candidate in RUNS.rglob(arm_dir):
                if candidate.is_dir():
                    best = history_best_epoch(candidate)
                    break
        if arm_dir == "a19-untied256-basic-s42":
            log = RUNS / "2026-12-03-corpus-v2" / arm_dir / "training.log"
            best = a19_best_epoch(log)
            current = a19_current_epoch(log)
        else:
            current = None

        referenced = refs.get(arm_dir, set())
        delete_bytes = 0
        keep_bytes = 0
        rows = []
        for f in files:
            reasons = []
            if f["kind"] == "bundle":
                reasons.append("bundle")
            if f["epoch"] is not None:
                if latest is not None and f["epoch"] == latest:
                    reasons.append("latest")
                if best is not None and f["epoch"] == best:
                    reasons.append("best")
                if f["file"] in referenced:
                    reasons.append("referenced")
            if arm["scope"] != "in_scope":
                reasons.append("out_of_scope")
            verdict = "keep" if reasons else "delete"
            if arm["scope"] != "in_scope":
                verdict = "keep"
            f["verdict"] = verdict
            f["reasons"] = reasons
            rows.append(f)
            if verdict == "delete":
                delete_bytes += f["bytes"]
            else:
                keep_bytes += f["bytes"]

        total_delete += delete_bytes
        total_keep += keep_bytes
        summary_arms.append(
            {
                "arm": arm_dir,
                "scope": arm["scope"],
                "latest": latest,
                "best": best,
                "current_writing": current,
                "referenced": sorted(referenced),
                "delete_bytes": delete_bytes,
                "keep_bytes": keep_bytes,
                "files": rows,
            }
        )

    import shutil

    free_bytes = shutil.disk_usage(str(ROOT)).free
    report = {
        "d_free_bytes": free_bytes,
        "d_free_gib": round(free_bytes / 1024**3, 4),
        "arms": summary_arms,
        "archived_duplicates": archived_dups,
        "global_references": global_hits,
        "totals": {
            "delete_bytes": total_delete,
            "keep_bytes": total_keep,
            "delete_gib": round(total_delete / 1024**3, 4),
            "keep_gib": round(total_keep / 1024**3, 4),
        },
    }

    out = STATE / "checkpoint_dryrun.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"D free: {report['d_free_gib']} GiB")
    for a in summary_arms:
        tag = "IN-SCOPE" if a["scope"] == "in_scope" else "list-only"
        print(f"\n[{tag}] {a['arm']} latest={a['latest']} best={a['best']} "
              f"current={a['current_writing']} delete={a['delete_bytes']/1024**3:.4f} GiB "
              f"keep={a['keep_bytes']/1024**3:.4f} GiB")
        for f in a["files"]:
            print(f"  {f['verdict']:6} {f['file']:28} {f['bytes']:>12} "
                  f"{','.join(f['reasons']) or '-'}")
    print(f"\narchived weights duplicates: {len(archived_dups)}")
    for d in archived_dups:
        print(f"  dup {d['arm']} {d['file']} {d['bytes']}")
    print(f"\nTOTAL delete candidates: {report['totals']['delete_gib']} GiB; "
          f"keep: {report['totals']['keep_gib']} GiB")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
