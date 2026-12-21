# A11 attempt01 (2026-12-05 18:00:03 launch / 18:02:10 train start)

Status: aborted, evidence preserved here (directory renamed, nothing deleted).

What is real in this directory:
- launch.pid.json            : wrapper pid 15464 started 18:00:03
- thermal/started.json       : train.py started_at 18:02:10, args = A11 (--copy-ctx-key)
- thermal/heartbeat.json     : last heartbeat 18:02:40
- keep_awake/powercfg-start.txt : DISPLAY and SYSTEM both held by python.exe at 18:00:07
- keep_awake/keep_awake.log  : alive up to uptime=124s (18:02:07), then silent
- results/{data_stats,run_manifest}.json, code_snapshot/manifest.json : written 18:02:18-18:02:20

What is NOT from this attempt:
- training.log lines "epoch 01 | batch 1400 | loss ..." (mtime 18:00:05) were written by a stray
  smoke-test process (code\train.py --copy-aux-loss 0.5, pid 3540) that pointed at this same
  run directory. They predate the real 18:02:10 start and must not be read as A11 progress.

How it ended (facts, cause unproven):
- by 18:07 no train.py, no wrapper, no supervisor.exit.txt, no thermal/finished.json
- keep_awake exited before 18:03
- most likely a python-wide process cleanup from a concurrent smoke test killed the chain;
  not proven, no exit code recorded.

Action taken: directory quarantined as *.attempt01-polluted; queue entry reset to pending and
relaunched as attempt02. Never deleted.
