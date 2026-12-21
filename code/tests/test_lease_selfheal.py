"""Lease self-heal tests for the zone write locks.

Covers the acceptance cases for crash-resilient leases:

  * a live-pid, unexpired lease blocks startup and lists as ``active``;
  * a dead-pid lease inside its expiry window is ``stale-pid``: non-blocking,
    surfaced through ``startup_hints`` only;
  * an expired lease (pid alive or unknown) is ``expired`` and non-blocking;
  * a legacy lease with no ``pid`` field keeps the old fail-closed, expiry-only
    semantics;
  * ``renew`` pushes ``expires`` without touching zone/agent/task/pid;
  * ``claim`` rejects an ``active`` lease but takes over expired/stale leases
    directly, without ``--force-set``;
  * ``sweep`` is dry-run by default and only deletes expired/stale leases with
    ``--apply``;
  * pid liveness is injectable, with a real-pid path using the current process
    and an almost certainly nonexistent pid.

No GPU, corpus or real lock directory is touched; the locks directory is
redirected to a per-test temporary folder.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import agentops  # noqa: E402
from nwlm import runtime_lock  # noqa: E402

# Almost certainly nonexistent on any host; paired with the real live pid.
_DEAD_PID = 2147483640


def _stamp(moment: datetime) -> str:
    return moment.astimezone().isoformat(timespec="minutes")


def _future_stamp() -> str:
    return _stamp(datetime.now(timezone.utc) + timedelta(hours=1))


def _past_stamp() -> str:
    return _stamp(datetime.now(timezone.utc) - timedelta(hours=1))


def _lock_args(**overrides: object) -> Namespace:
    base: dict[str, object] = {
        "action": "list",
        "zone": "",
        "agent": "lease-selfheal",
        "task": "lease-ttl-r1",
        "hours": 1.0,
        "pid": None,
        "apply": False,
        "force_set": False,
    }
    base.update(overrides)
    return Namespace(**base)  # type: ignore[arg-type]


class LeaseSelfHealTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

        self._patches = [
            mock.patch.object(runtime_lock, "LOCKS_DIR", self.dir),
            mock.patch.object(agentops, "LOCKS_DIR", self.dir),
            mock.patch.object(runtime_lock, "_running_train_processes", lambda: []),
        ]
        for patcher in self._patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write_lease(
        self,
        zone: str,
        agent: str = "holder",
        task: str = "T-0001",
        expires: str | None = None,
        pid: int | None = None,
    ) -> Path:
        expires = expires or _future_stamp()
        lines = [
            f"zone: {zone}",
            f"agent: {agent}",
            f"task: {task}",
            f"expires: {expires}",
        ]
        if pid is not None:
            lines.append(f"pid: {pid}")
        path = self.dir / f"{zone}.lock"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _list_output(self) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            agentops.cmd_lock(_lock_args(action="list"))
        return buffer.getvalue()

    # ---- classification and startup blocking -----------------------------

    def test_live_pid_lease_blocks_and_lists_active(self) -> None:
        self._write_lease("code", pid=os.getpid())

        blockers = runtime_lock.check_startup_blockers()
        self.assertTrue(blockers, "a live-pid unexpired lease must block startup")

        output = self._list_output()
        self.assertIn("STATUS=active", output)
        self.assertIn("zone: code", output)
        self.assertIn(f"pid: {os.getpid()}", output)
        self.assertIn("agent: holder", output)
        self.assertIn("task: T-0001", output)
        self.assertIn("expires:", output)

    def test_dead_pid_not_expired_is_stale_and_nonblocking(self) -> None:
        self._write_lease("code", pid=_DEAD_PID)

        self.assertEqual(runtime_lock.check_startup_blockers(), [],
                         "a stale-pid lease must not block startup")
        hints = runtime_lock.startup_hints()
        self.assertEqual(len(hints), 1)
        self.assertIn("stale-pid", hints[0])
        self.assertIn(f"stale pid {_DEAD_PID} not running", hints[0])

        output = self._list_output()
        self.assertIn("STATUS=stale-pid", output)
        self.assertIn(f"stale pid {_DEAD_PID} not running", output)

        lease = runtime_lock.parse_lease(self.dir / "code.lock")
        self.assertEqual(
            runtime_lock.classify_lease(lease, alive_check=lambda pid: False)[0],
            runtime_lock.STATUS_STALE_PID,
        )
        self.assertEqual(
            runtime_lock.classify_lease(lease, alive_check=lambda pid: True)[0],
            runtime_lock.STATUS_ACTIVE,
        )

    def test_expired_lease_is_nonblocking(self) -> None:
        # Alive pid, but the lease is past expiry: expiry wins over pid.
        self._write_lease("code", expires=_past_stamp(), pid=os.getpid())
        self.assertEqual(runtime_lock.check_startup_blockers(), [])
        self.assertIn("STATUS=expired", self._list_output())

        # Unknown pid, expired: still non-blocking.
        self._write_lease("runs", expires=_past_stamp(), pid=None)
        self.assertEqual(runtime_lock.check_startup_blockers(), [])
        records = {record.path.stem: record for record in runtime_lock.list_leases()}
        self.assertEqual(records["runs"].status, runtime_lock.STATUS_EXPIRED)

    def test_no_pid_not_expired_blocks_regression(self) -> None:
        self._write_lease("code", pid=None)

        blockers = runtime_lock.check_startup_blockers()
        self.assertTrue(blockers, "legacy no-pid lease keeps expiry-only fail-closed")
        record = runtime_lock.list_leases()[0]
        self.assertEqual(record.status, runtime_lock.STATUS_ACTIVE)

    def test_no_pid_expired_nonblocking(self) -> None:
        self._write_lease("code", expires=_past_stamp(), pid=None)

        self.assertEqual(runtime_lock.check_startup_blockers(), [])
        record = runtime_lock.list_leases()[0]
        self.assertEqual(record.status, runtime_lock.STATUS_EXPIRED)

    # ---- renew ------------------------------------------------------------

    def test_renew_pushes_expiry_and_keeps_fields(self) -> None:
        self._write_lease("code", agent="holder", task="T-0001",
                          expires=_past_stamp(), pid=os.getpid())
        old = runtime_lock.parse_lease(self.dir / "code.lock")

        return_code = agentops.cmd_lock(
            _lock_args(action="renew", zone="code", hours=1.0)
        )
        self.assertEqual(return_code, 0)

        new = runtime_lock.parse_lease(self.dir / "code.lock")
        self.assertEqual(new["agent"], old["agent"])
        self.assertEqual(new["task"], old["task"])
        self.assertEqual(new["pid"], old["pid"])
        self.assertNotEqual(new["expires"], old["expires"])
        old_time = datetime.fromisoformat(old["expires"])
        new_time = datetime.fromisoformat(new["expires"])
        self.assertGreater(new_time, old_time)

    # ---- claim ------------------------------------------------------------

    def test_claim_rejects_active_but_takes_over_expired_stale(self) -> None:
        # Active lease: claim must be refused.
        self._write_lease("code", pid=os.getpid())
        return_code = agentops.cmd_lock(
            _lock_args(action="claim", zone="code", agent="new-holder", task="T-0002")
        )
        self.assertEqual(return_code, 1)
        lease = runtime_lock.parse_lease(self.dir / "code.lock")
        self.assertEqual(lease["agent"], "holder")

        # Expired lease: direct takeover, no --force-set.
        (self.dir / "code.lock").unlink()
        self._write_lease("code", expires=_past_stamp())
        return_code = agentops.cmd_lock(
            _lock_args(action="claim", zone="code", agent="new-holder", task="T-0002")
        )
        self.assertEqual(return_code, 0)
        lease = runtime_lock.parse_lease(self.dir / "code.lock")
        self.assertEqual(lease["agent"], "new-holder")
        self.assertEqual(lease["task"], "T-0002")

        # Stale-pid lease: direct takeover as well.
        (self.dir / "code.lock").unlink()
        self._write_lease("code", pid=_DEAD_PID)
        return_code = agentops.cmd_lock(
            _lock_args(action="claim", zone="code", agent="new-holder",
                       task="T-0002", pid=os.getpid())
        )
        self.assertEqual(return_code, 0)
        lease = runtime_lock.parse_lease(self.dir / "code.lock")
        self.assertEqual(lease["agent"], "new-holder")
        self.assertEqual(lease["pid"], str(os.getpid()))

    # ---- sweep ------------------------------------------------------------

    def _plant_three_state_leases(self) -> None:
        self._write_lease("active", pid=os.getpid())
        self._write_lease("expired", expires=_past_stamp())
        self._write_lease("stale", pid=_DEAD_PID)

    def test_sweep_dry_run_keeps_every_file(self) -> None:
        self._plant_three_state_leases()

        return_code = agentops.cmd_lock(
            _lock_args(action="sweep", apply=False)
        )
        self.assertEqual(return_code, 0)

        names = {path.name for path in self.dir.glob("*.lock")}
        self.assertEqual(names, {"active.lock", "expired.lock", "stale.lock"})

    def test_sweep_apply_deletes_only_stale_and_expired(self) -> None:
        self._plant_three_state_leases()

        return_code = agentops.cmd_lock(
            _lock_args(action="sweep", apply=True)
        )
        self.assertEqual(return_code, 0)

        names = {path.name for path in self.dir.glob("*.lock")}
        self.assertEqual(names, {"active.lock"})

    # ---- real pid liveness path ------------------------------------------

    def test_real_pid_liveness_current_alive_and_unknown_dead(self) -> None:
        self.assertTrue(runtime_lock._pid_alive(os.getpid()))
        self.assertFalse(runtime_lock._pid_alive(_DEAD_PID))


if __name__ == "__main__":
    unittest.main()
