# Locks

A lease answers "who may write this zone right now", which an ownership sentence in a
document cannot.

| Field | Meaning |
|---|---|
| `zone` | the directory the lease covers, for example `report/` |
| `agent` | who holds it |
| `task` | the task card that justifies it |
| `expires` | ISO timestamp; the lease lapses on its own |

## Rules

1. A zone has at most one lease file: `state/locks/<zone>.lock`, where `<zone>` is the
   directory name with slashes replaced by dashes.
2. Writing inside a zone without holding its lease is a violation, whether or not the
   write is later reverted.
3. A lease lapses at `expires` without negotiation; the next holder overwrites the file
   and records the change in `STATE.md`.
4. Leases appear in the same commit as the work they justify, so `git log` shows who
   held what and when.

Example:

```text
zone: report/
agent: doc-worker
task: T-0001
expires: 2026-11-27T12:00:00+08:00
```

## Commands

```powershell
& 'D:\Anything\python\python.exe' code\tools\agentops.py lock claim --zone report --agent doc-worker --task T-0002 --hours 8
& 'D:\Anything\python\python.exe' code\tools\agentops.py lock release --zone report
& 'D:\Anything\python\python.exe' code\tools\agentops.py lock list
```

A claim on a zone that is already leased fails unless `--force-set` is passed, and that
flag is only legitimate after the previous lease expired.
