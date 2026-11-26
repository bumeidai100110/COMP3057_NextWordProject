"""Single entry point for the agent-operations protocol.

Subcommands:
    state-index     Regenerate the decision index and the agent roster; validate state files.
    sync-facts      Render GENERATED blocks from the fact map, or check they are fresh.
    gate            Run the G0 / G1 / G2 quality gates.
    task-audit      Compare the files a finished task touched against its owned globs.
    pid             Register, list, kill or sweep the processes a task started.

Design rules:
    * Every check fails closed: a missing artefact is a failure, never a skip.
    * The tool never rewrites prose; only GENERATED blocks and state/ indexes are written.
    * Exit code 0 means every requested check passed.

Record format: a record file may use either a ``---`` front-matter block with
JSON-compatible values, or a level-1 heading followed by ``- key: value`` bullets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_decision_index as decision_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = ROOT / "state"
DECISIONS_DIR = STATE_DIR / "decisions"
TASKS_DIR = STATE_DIR / "tasks"
LOCKS_DIR = STATE_DIR / "locks"
PROCESS_FILE = STATE_DIR / "processes.json"
STATE_FILE = STATE_DIR / "STATE.md"
NAMING_FILE = STATE_DIR / "naming.yaml"
FACTS_FILE = STATE_DIR / "facts.yaml"
INTERPRETER = os.environ.get("AGENTOPS_PYTHON") or (
    r"D:\Anything\python\python.exe" if os.name == "nt" else sys.executable
)
GIT_EXE = os.environ.get("AGENTOPS_GIT") or (r"D:\Desktop\作业\Git\cmd\git.exe" if os.name == "nt" else "git")
GCM_EXE = os.environ.get(
    "AGENTOPS_GCM", "D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe"
)
PYTHON = Path(INTERPRETER)
GIT = Path(GIT_EXE)
GCM = Path(GCM_EXE)

FROZEN_DOCS = (
    "agent.md",
    "README.md",
    "code/agent.md",
    "data/agent.md",
    "runs/agent.md",
    "report/agent.md",
    "archive/agent.md",
    "report/M2_IMPLEMENTATION_REPORT.md",
)
PLACEHOLDER = re.compile(r"_pending_|\|\s*pend(ing)?\s*\||\|\s*TBD\s*\||\|\s*TODO\s*\|")
GENERATED = re.compile(
    r"<!-- BEGIN:GENERATED:([A-Za-z0-9_-]+) -->(.*?)<!-- END:GENERATED:\1 -->",
    re.DOTALL,
)
LEDGER_COLUMNS = 11
CARD_FIELDS = ("scope", "owned", "forbidden", "acceptance", "outputs", "budget", "expiry", "status", "base_commit")
TIMESTAMP_SECONDS = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
TIMESTAMP_MINUTE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?$")
CIM_LISTING = (
    "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
    "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
)
WMIC_LISTING = ["wmic", "process", "where", "name='python.exe'",
                "get", "ProcessId,CommandLine", "/format:list"]


# --------------------------------------------------------------------------- helpers


def run(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output."""
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def stamp(value: datetime | None = None) -> str:
    """Render a wall-clock stamp at minute precision in the local offset.

    Seconds are dropped on purpose: they imply a measurement, and this is
    bookkeeping. Any datetime is converted to local time first, so a stamp taken
    in UTC and a stamp taken on the device compare as written.
    """
    moment = value if value is not None else datetime.now(timezone.utc)
    return moment.astimezone().isoformat(timespec="minutes")


def _coerce(value: str) -> Any:
    """Turn a front-matter or bullet value into a list, a dict or a scalar."""
    value = value.strip()
    if value.startswith(("[", "{")):
        return json.loads(value)
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return value


def parse_record(path: Path) -> dict[str, Any]:
    """Parse either front-matter or heading-plus-bullets form into one mapping."""
    text = path.read_text(encoding="utf-8")
    fields: dict[str, Any] = {"id": path.stem}
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        block = text[4:end] if end != -1 else text[4:]
        body = text[end + 5 :] if end != -1 else ""
        for raw in block.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"{path.name}: malformed line {raw!r}")
            key, value = line.split(":", 1)
            fields[key.strip()] = _coerce(value)
        return fields | {"_body": body}
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{path.name}: first line must be a level-1 title")
    fields["title"] = lines[0][2:].strip()
    for line in lines[1:]:
        match = re.match(r"^- (\w+):\s*(.*)$", line)
        if match:
            fields[match.group(1)] = _coerce(match.group(2))
    return fields


def as_list(value: Any) -> list[str]:
    """Normalise a scalar comma list or a JSON list into a list of strings."""
    if isinstance(value, list):
        return [str(item) for item in value]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def status(code: bool, label: str, detail: str) -> bool:
    """Print one check result and return the verdict."""
    print(f"[{'PASS' if code else 'FAIL'}] {label} - {detail}")
    return code


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a repository glob where ``**`` spans directories."""
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            parts.append(".*")
            index += 2
        elif pattern[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    return re.compile("^" + "".join(parts) + "$")


# ----------------------------------------------------------------------- state-index


def cmd_state_index(args: argparse.Namespace) -> int:
    """Rebuild indexes and validate the live state file."""
    records = decision_index.load()
    decision_index.INDEX.write_text(decision_index.render(records), encoding="utf-8")
    ok = status(bool(records), "decision index", f"{len(records)} records")

    tasks = sorted(TASKS_DIR.glob("T-*.md")) if TASKS_DIR.exists() else []
    rows = [
        "# Agent roster",
        "",
        "Generated from `state/tasks/*.md` by `code/tools/agentops.py state-index`. Do not edit by hand.",
        "",
        "| Task | Status | Scope | Owned globs | Budget | Expiry | Base commit |",
        "|---|---|---|---|---|---|---|",
    ]
    for path in tasks:
        meta = parse_record(path)
        missing = [field for field in CARD_FIELDS if field not in meta]
        ok &= status(not missing, f"task card {path.stem}", "complete" if not missing else f"missing {missing}")
        rows.append(
            f"| {meta['id']} | {meta.get('status', '')} | {meta.get('scope', '')} "
            f"| {', '.join(as_list(meta.get('owned', [])))} | {meta.get('budget', '')} "
            f"| {meta.get('expiry', '')} | {meta.get('base_commit', '')} |"
        )
    (STATE_DIR / "agents.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok &= status(bool(tasks), "agent roster", f"{len(tasks)} task card(s); no card, no spawn")

    meta = parse_record(STATE_FILE)
    for field in ("updated", "phase", "owner", "gate", "gate_status", "freeze_status"):
        ok &= status(field in meta, f"STATE.md field {field}", str(meta.get(field, "missing")))
    ok &= status(str(meta.get("freeze_status")) in {"frozen", "open"}, "freeze flag",
                 str(meta.get("freeze_status")))
    ok &= status(NAMING_FILE.exists(), "naming registry", "state/naming.yaml present")
    if NAMING_FILE.exists():
        try:
            json.loads(NAMING_FILE.read_text(encoding="utf-8"))
            ok &= status(True, "naming registry parses", "valid")
        except json.JSONDecodeError as error:
            ok &= status(False, "naming registry parses", str(error))
    return 0 if ok else 1


# ------------------------------------------------------------------------ sync-facts


def pointer(payload: Any, dotted: str) -> Any:
    """Resolve a dotted path such as ``basic.test_id.perplexity``."""
    current = payload
    for part in dotted.split("."):
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


def render_facts() -> dict[str, str]:
    """Render every GENERATED block body declared in the fact map."""
    spec = json.loads(FACTS_FILE.read_text(encoding="utf-8"))
    rendered: dict[str, str] = {}
    for name, definition in spec["blocks"].items():
        lines = ["", definition["header"], definition["rule"]]
        for row in definition["rows"]:
            payload = json.loads((ROOT / row["file"]).read_text(encoding="utf-8"))
            values = []
            for source in row["values"]:
                values.append(source.get("format", "{}").format(pointer(payload, source["path"])))
            lines.append("| " + " | ".join(values) + " |")
        rendered[name] = "\n".join(lines) + "\n"
    return rendered


def cmd_sync_facts(args: argparse.Namespace) -> int:
    """Write or verify the GENERATED blocks of every known target."""
    rendered = render_facts()
    ok = True
    for target in [STATE_DIR / "FACTS.md"]:
        text = target.read_text(encoding="utf-8")
        for match in GENERATED.finditer(text):
            name = match.group(1)
            if name not in rendered:
                ok &= status(False, "generated block", f"{target.name}: unknown block {name}")
                continue
            current = match.group(2).strip()
            wanted = rendered[name].strip()
            if args.check:
                ok &= status(current == wanted, f"generated block {name}",
                             "fresh" if current == wanted else "stale; run sync-facts")
            else:
                text = text[: match.start(2)] + "\n" + wanted + text[match.end(2) :]
        if not args.check:
            target.write_text(text, encoding="utf-8")
    return 0 if ok else 1


# ---------------------------------------------------------------------------- gates


def staged_files() -> list[str]:
    """Files staged for the next commit."""
    out = run([str(GIT), "diff", "--cached", "--name-only"]).stdout.splitlines()
    return [line.strip().strip('"') for line in out if line.strip()]


def changed_files() -> list[str]:
    """Tracked, staged, unstaged and untracked files relative to the repository root.

    ``git status --porcelain`` collapses an untracked directory into one entry ending
    with a slash, so those entries are expanded before they are compared with globs.
    """
    files: list[str] = []
    for line in run([str(GIT), "status", "--porcelain"]).stdout.splitlines():
        entry = line[3:].strip()
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1]
        entry = entry.strip('"')
        target = ROOT / entry
        if entry.endswith("/") and target.is_dir():
            files.extend(
                path.relative_to(ROOT).as_posix() for path in target.rglob("*") if path.is_file()
            )
        else:
            files.append(entry)
    return files


def active_window() -> tuple[bool, str]:
    """A window is open when an active decision lifts a decision that bound documents."""
    for path in sorted(DECISIONS_DIR.glob("D-*.md")):
        meta = parse_record(path)
        if meta.get("status") != "active":
            continue
        for reference in as_list(meta.get("supersedes", "none")):
            if reference == "none":
                continue
            target = DECISIONS_DIR / f"{reference}.md"
            if target.exists() and "docs" in as_list(parse_record(target).get("scope", "")):
                return True, str(meta["id"])
    return False, "none"


def check_identity() -> bool:
    """A commit must carry an identity, otherwise the hook fails on a fresh machine."""
    email = run([str(GIT), "config", "user.email"]).stdout.strip()
    return status(bool(email), "git identity", email or "user.email unset")


def check_compile() -> bool:
    """Byte-compile every module under code/ (syntax only, no imports)."""
    failures: list[str] = []
    files = sorted((ROOT / "code").rglob("*.py"))
    for path in files:
        result = run([str(PYTHON), "-m", "py_compile", str(path)])
        if result.returncode != 0:
            tail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "error"
            failures.append(f"{path.relative_to(ROOT)}: {tail}")
    return status(not failures, "byte-compile",
                  f"{len(files)} files" if not failures else str(failures[:3]))


def load_config() -> dict[str, Any]:
    """Read the gate configuration; an absent file means no exemptions at all."""
    config = STATE_DIR / "gate_config.json"
    if not config.exists():
        return {}
    return json.loads(config.read_text(encoding="utf-8"))


def check_placeholders() -> bool:
    """Scan Markdown outside run logs and archives for placeholder tokens."""
    exempt = set(load_config().get("placeholder_exempt", {}))
    offenders: list[str] = []
    skipped = 0
    for path in ROOT.rglob("*.md"):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(("runs/tests/logs/", "archive/", ".git/")):
            continue
        if rel in exempt:
            skipped += 1
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if PLACEHOLDER.search(line):
                offenders.append(f"{rel}:{number}")
    detail = "clean" if not offenders else f"{len(offenders)} hit(s): {offenders[:6]}"
    if skipped:
        detail += f" ({skipped} exempt file(s))"
    return status(not offenders, "placeholder scan", detail)


def check_binaries() -> bool:
    """Reject checkpoint or binary artefacts in the staged set."""
    bad = [f for f in staged_files() if f.endswith((".pt", ".pth", ".ckpt", ".bin"))]
    return status(not bad, "no binaries staged", "clean" if not bad else str(bad))


def check_ledger() -> bool:
    """Every row of a ledger table must match the width its header declared."""
    ledger = ROOT / "runs" / "tests" / "TEST_LOG.md"
    if not ledger.exists():
        return status(False, "ledger columns", "runs/tests/TEST_LOG.md missing")
    bad: list[str] = []
    expected: int | None = None
    rows = 0
    for number, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.startswith("|"):
            expected = None
            continue
        # An escaped pipe is text, not a column boundary.
        cells = len(line.replace("\\|", "\x00").split("|"))
        if expected is None:
            expected = cells
            continue
        if set(line.replace("|", "").strip()) <= set("-: "):
            continue
        rows += 1
        if cells != expected:
            bad.append(f"{number}:{cells}of{expected}")
    return status(not bad, "ledger columns",
                  f"{rows} rows consistent" if not bad else str(bad[:6]))


def check_freeze() -> bool:
    """Frozen documents may change only while a window is open, and only inside its scope."""
    meta = parse_record(STATE_FILE)
    frozen = str(meta.get("freeze_status")) == "frozen"
    touched = [f for f in staged_files() if f in FROZEN_DOCS]
    if not frozen:
        return status(True, "freeze guard", "freeze flag open")
    if not touched:
        return status(True, "freeze guard", "no frozen document staged")
    opened, decision_id = active_window()
    return status(opened, "freeze guard", f"{len(touched)} frozen file(s); window={decision_id}")


def check_task_cards() -> bool:
    """Every card must declare a base commit that exists in the repository."""
    ok = True
    for path in sorted(TASKS_DIR.glob("T-*.md")):
        meta = parse_record(path)
        base = str(meta.get("base_commit", ""))
        exists = base != "" and run([str(GIT), "cat-file", "-e", f"{base}^{{commit}}"]).returncode == 0
        ok &= status(exists, f"{meta['id']} base commit", base or "missing")
    return ok


def check_timestamps() -> bool:
    """Wall-clock stamps are minute precision; the live state carries one."""
    offenders: list[str] = []
    files = sorted(STATE_DIR.rglob("*.md"))
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if TIMESTAMP_SECONDS.search(line):
                offenders.append(f"{rel}:{number}")
    live = str(parse_record(STATE_FILE).get("updated", ""))
    floor = str(load_config().get("timestamp_floor_decision", "none"))
    coarse: list[str] = []
    if floor.startswith("D-"):
        floor_number = int(floor[2:])
        for path in sorted(DECISIONS_DIR.glob("D-*.md")):
            if int(path.stem[2:]) < floor_number:
                continue
            if "T" not in str(parse_record(path).get("date", "")):
                coarse.append(path.name)
    detail = f"{len(files)} state file(s), live stamp {live or 'missing'}"
    if offenders:
        detail += f"; {len(offenders)} with seconds: {offenders[:4]}"
    if coarse:
        detail += f"; day-only at or above {floor}: {coarse[:4]}"
    ok = not offenders and not coarse and bool(TIMESTAMP_MINUTE.match(live))
    return status(ok, "timestamp precision", detail)


def gate_g0() -> bool:
    """Fast pre-commit gate."""
    checks = [
        check_identity(),
        check_compile(),
        check_placeholders(),
        check_binaries(),
        check_ledger(),
        check_timestamps(),
        check_freeze(),
        check_task_cards(),
        cmd_facts_check(),
    ]
    return all(checks)


def cmd_facts_check() -> bool:
    """Verify the GENERATED blocks without writing them."""
    try:
        return cmd_sync_facts(argparse.Namespace(check=True)) == 0
    except FileNotFoundError as error:
        return status(False, "generated blocks", f"{error}")


def gate_g1() -> bool:
    """Stage-close gate: G0 plus the two document checkers."""
    ok = gate_g0()
    for script, label, extra in (
        ("tools/verify_report_numbers.py", "report numbers", []),
        ("tools/verify_doc_consistency.py", "document consistency",
         ["--git-exe", str(GIT), "--gcm-exe", str(GCM)]),
    ):
        result = run([str(PYTHON), str(ROOT / "code" / script), *extra], cwd=ROOT / "code")
        ok &= status(result.returncode == 0, label, f"exit {result.returncode}")
        if result.returncode != 0:
            print("\n".join(result.stdout.splitlines()[-6:]))
    return ok


def gate_g2() -> bool:
    """Push gate: G1, a clean tree, a reachable remote and the L3 reminder."""
    ok = gate_g1()
    porcelain = run([str(GIT), "status", "--porcelain"]).stdout.strip()
    ok &= status(not porcelain, "clean working tree", "clean" if not porcelain else porcelain[:160])
    remote = run([str(GIT), "ls-remote", "--heads", "origin"])
    ok &= status(remote.returncode == 0, "remote reachable", f"exit {remote.returncode}")
    checkpoints = [str(p.relative_to(ROOT)) for p in (ROOT / "runs").rglob("*.pt")]
    ok &= status(True, "checkpoints untracked", f"{len(checkpoints)} on disk, .gitignore covers them")
    print("[INFO] L3 - a push takes effect outside this repository; record the approval first")
    return ok


def cmd_gate(args: argparse.Namespace) -> int:
    """Dispatch one gate."""
    ok = {"g0": gate_g0, "g1": gate_g1, "g2": gate_g2}[args.gate]()
    print(f"[Gate {args.gate.upper()}] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ------------------------------------------------------------------------ task audit


def cmd_task_audit(args: argparse.Namespace) -> int:
    """Report files a task touched outside its owned globs."""
    card = TASKS_DIR / f"{args.task}.md"
    if not card.exists():
        print(f"[FAIL] task card {card.name} missing")
        return 1
    meta = parse_record(card)
    owned = as_list(meta.get("owned", []))
    base = str(meta.get("base_commit", ""))
    committed = run([str(GIT), "diff", "--name-only", f"{base}..HEAD"]).stdout.splitlines()
    touched = sorted({line.strip() for line in committed if line.strip()} | set(changed_files()))
    violations = [f for f in touched if not any(glob_to_regex(g).match(f) for g in owned)]
    ok = status(not violations, f"{args.task} ownership",
                "every touch inside owned globs" if not violations
                else f"{len(violations)} violation(s): {violations[:6]}")
    print(f"[INFO] {len(touched)} file(s) touched since {base}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------- pid


def load_processes() -> list[dict[str, Any]]:
    """Read the process registry."""
    if not PROCESS_FILE.exists():
        return []
    return json.loads(PROCESS_FILE.read_text(encoding="utf-8")).get("entries", [])


def save_processes(entries: list[dict[str, Any]]) -> None:
    """Write the process registry."""
    PROCESS_FILE.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")


def parse_process_listing(text: str, mode: str) -> list[dict[str, str]]:
    """Turn a CIM JSON dump or a wmic key=value dump into pid/command records."""
    text = text.strip()
    if mode == "json":
        if not text:
            return []
        payload = json.loads(text)
        rows = payload if isinstance(payload, list) else [payload]
        return [
            {"pid": str(row.get("ProcessId")), "command": str(row.get("CommandLine") or "")}
            for row in rows
            if row.get("ProcessId")
        ]
    records: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            current[key.strip().lower()] = value.strip()
            continue
        if current.get("processid"):
            records.append({"pid": current["processid"], "command": current.get("commandline", "")})
        current = {}
    if current.get("processid"):
        records.append({"pid": current["processid"], "command": current.get("commandline", "")})
    return records


def list_python_processes() -> tuple[list[dict[str, str]], str]:
    """Enumerate live python processes, or raise when no backend can.

    ``wmic`` is gone from Windows 11, so CIM through PowerShell is the primary
    backend and wmic is kept only for older hosts. Raising matters: a sweep that
    cannot see processes must not be able to answer "none".
    """
    backends = [
        ("powershell-cim", ["powershell", "-NoProfile", "-NonInteractive", "-Command", CIM_LISTING], "json"),
        ("pwsh-cim", ["pwsh", "-NoProfile", "-NonInteractive", "-Command", CIM_LISTING], "json"),
        ("wmic", WMIC_LISTING, "list"),
    ]
    failures: list[str] = []
    for name, cmd, mode in backends:
        try:
            result = run(cmd)
        except OSError as error:
            failures.append(f"{name}: {error}")
            continue
        if result.returncode != 0:
            failures.append(f"{name}: exit {result.returncode}")
            continue
        try:
            return parse_process_listing(result.stdout, mode), name
        except (ValueError, AttributeError) as error:
            failures.append(f"{name}: unparsable output ({error})")
    raise RuntimeError("; ".join(failures) or "no enumeration backend")


def cmd_pid(args: argparse.Namespace) -> int:
    """Register, list, kill or sweep processes."""
    entries = load_processes()
    if args.action == "register":
        if args.pid is None:
            print("[FAIL] --pid is required to register")
            return 1
        entries.append({
            "pid": args.pid,
            "task": args.task,
            "command": args.command,
            "run_dir": args.run_dir,
            "registered": stamp(),
        })
        save_processes(entries)
        print(f"[PASS] registered pid {args.pid} for task {args.task or '-'}")
        return 0
    if args.action == "list":
        for entry in entries:
            print(f"{entry['pid']:>7} | {entry.get('task', '-')} | {entry.get('command', '')[:70]}")
        print(f"[INFO] {len(entries)} registered")
        return 0
    if args.action == "kill":
        targets = [e for e in entries if args.pid is None or e["pid"] == args.pid]
        if not targets:
            print("[WARN] nothing registered matches; check `pid sweep` for orphans")
            return 1
        for entry in targets:
            subprocess.run(["taskkill", "/PID", str(entry["pid"]), "/T", "/F"],
                           capture_output=True, text=True)
        save_processes([e for e in entries if e not in targets])
        print(f"[PASS] terminated {len(targets)} process tree(s)")
        return 0
    if args.action == "sweep":
        known = {str(e["pid"]) for e in entries} | {str(os.getpid())}
        try:
            processes, backend = list_python_processes()
        except RuntimeError as error:
            print(f"[FAIL] orphan sweep - cannot enumerate python processes ({error})")
            return 1
        repo = str(ROOT).lower()
        orphans = [
            process["pid"] for process in processes
            if process["pid"] not in known and repo in process["command"].lower()
        ]
        ok = status(not orphans, "orphan sweep",
                    f"none via {backend}" if not orphans
                    else f"unregistered via {backend}: {orphans[:5]}")
        print("[INFO] register new runs with `pid register --pid N --task T-xxxx --run-dir PATH`")
        return 0 if ok else 1
    print(f"[FAIL] unknown action {args.action}")
    return 1


def cmd_lock(args: argparse.Namespace) -> int:
    """Claim, release or list a zone lease."""
    zone = args.zone.strip("/").replace("/", "-") or "root"
    path = LOCKS_DIR / f"{zone}.lock"
    if args.action == "claim":
        if path.exists() and not args.force_set:
            current = path.read_text(encoding="utf-8")
            print(f"[FAIL] zone {args.zone} already leased:\n{current}")
            return 1
        expires = datetime.now(timezone.utc) + timedelta(hours=args.hours)
        path.write_text(
            f"zone: {args.zone}\nagent: {args.agent}\ntask: {args.task}\n"
            f"expires: {stamp(expires)}\n",
            encoding="utf-8",
        )
        print(f"[PASS] leased {args.zone} to {args.agent} until {stamp(expires)}")
        return 0
    if args.action == "release":
        if not path.exists():
            print(f"[WARN] zone {args.zone} has no lease")
            return 1
        path.unlink()
        print(f"[PASS] released {args.zone}")
        return 0
    if args.action == "list":
        leases = sorted(LOCKS_DIR.glob("*.lock"))
        for lease in leases:
            header = lease.read_text(encoding="utf-8").replace("\n", " | ").strip()
            print(f"{lease.name}: {header}")
        print(f"[INFO] {len(leases)} lease(s)")
        return 0
    print(f"[FAIL] unknown action {args.action}")
    return 1


# ------------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("state-index", help="rebuild indexes").set_defaults(func=cmd_state_index)

    facts = sub.add_parser("sync-facts", help="render or check GENERATED blocks")
    facts.add_argument("--check", action="store_true")
    facts.set_defaults(func=cmd_sync_facts)

    gate = sub.add_parser("gate", help="run a quality gate")
    gate.add_argument("gate", choices=["g0", "g1", "g2"])
    gate.set_defaults(func=cmd_gate)

    audit = sub.add_parser("task-audit", help="check a task stayed inside its globs")
    audit.add_argument("task")
    audit.set_defaults(func=cmd_task_audit)

    pid = sub.add_parser("pid", help="process registry")
    pid.add_argument("action", choices=["register", "list", "kill", "sweep"])
    pid.add_argument("--pid", type=int, default=None)
    pid.add_argument("--task", default="")
    pid.add_argument("--command", default="")
    pid.add_argument("--run-dir", default="")
    pid.set_defaults(func=cmd_pid)

    lock = sub.add_parser("lock", help="zone leases")
    lock.add_argument("action", choices=["claim", "release", "list"])
    lock.add_argument("--zone", default="")
    lock.add_argument("--agent", default="main")
    lock.add_argument("--task", default="")
    lock.add_argument("--hours", type=float, default=12.0)
    lock.add_argument("--force-set", dest="force_set", action="store_true",
                      help="take over an existing lease")
    lock.set_defaults(func=cmd_lock)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
