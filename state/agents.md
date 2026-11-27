# Agent roster

Generated from `state/tasks/*.md` by `code/tools/agentops.py state-index`. Do not edit by hand.

| Task | Status | Scope | Owned globs | Budget | Expiry | Base commit |
|---|---|---|---|---|---|---|
| T-0001 | open | process infrastructure: gates, task cards, live state, process registry, naming registry | state/**, code/tools/agentops.py, code/tools/gen_decision_index.py, code/tools/hooks/pre-commit, agent.md, README.md, .github/workflows/verify.yml, runs/tests/TEST_LOG.md | {'gpu_minutes': 0, 'runs': 0, 'downloads_mb': 0} | 2026-11-27 | 9ad14b6 |
| T-0002 | closed | process sweep enumeration backend, timestamp precision rule and its gate check | state/**, code/tools/agentops.py, code/tools/gpu_thermal_log.py, agent.md, runs/tests/TEST_LOG.md | {'gpu_minutes': 0, 'runs': 0, 'downloads_mb': 0} | 2026-12-04 | 0c3ecb9 |
| T-0003 | closed | tier definitions in the protocol documents, and the L3 reminder on the push gate | state/**, agent.md, code/tools/agentops.py | {'gpu_minutes': 0, 'runs': 0, 'downloads_mb': 0} | 2026-12-04 | 34a9637 |
| T-0004 | closed | evaluation discipline for every later batch; per-target loss dumps, a paired bootstrap tool, and the metric-caliber wording in the report | code/tools/**, runs/2026-11-27-b0/**, runs/tests/**, report/M2_IMPLEMENTATION_REPORT.md, state/** | {'gpu_minutes': 5, 'runs': 0, 'downloads_mb': 0} | 2026-12-04 | f80a3dc |
| T-0005 | closed | the three attention repairs of the model-improvement plan, each behind its own switch, plus the probe run that decides whether they ship | code/nwlm/**, code/train.py, code/probe_readout.py, code/tools/**, runs/2026-11-27-b1/**, runs/tests/**, report/M2_IMPLEMENTATION_REPORT.md, state/** | {'gpu_minutes': 150, 'runs': 3, 'downloads_mb': 0} | 2026-12-11 | 279a8c5 |
