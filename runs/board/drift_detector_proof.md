# T-0029 board evidence

## Snapshot cost (this host; host readings are transient)

Host readings are transient; the board is observation-only. The figures
below are the latest measured pass.

- build_snapshot: 141.6545 ms
- render_html: 1.1484 ms
- total: 142.8029 ms (budget: < 1000 ms)
- nvidia-smi calls: 1 (budget: 1 per snapshot)
- arms: 19 · gates: 11 · drift: 0

## Drift detector proof

- Fixture: temporary queue/registry/run-dir copy under the OS temp dir, removed before exit
- Detected drift: {"kind": "queue_status", "arm": "FAKE_arm", "claimed": "done", "derived": "eval_pending", "evidence": "runs/v2/fake-arm"}
- Red banner rendered: True
- Banner marker: .banner red rule + renderDrift binding

The fixture was created only in the OS temp directory and deleted on exit;
no file under state/ or an existing run directory was touched.

## --verify mismatch proof

- clean snapshot/page: []
- perturbed snapshot figure detected: True
- perturbed page figure detected: True

Conclusion-table deltas are recomputed from both_metrics.json each pass
(no hardcoded table). Anchor checks: A11-A01 ID +0.0748 / OOD -1.2438;
A14-A04 ID +0.4135 / OOD +1.0937; covered by test_status_snapshot.py.
