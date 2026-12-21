# A11 attempt02 (2026-12-05 18:12:41 start, stopped by user 2026-12-05 ~18:33)

Status: VOID. Null arm. Not usable for any conclusion.

Why void:
- ctx_v and ctx_u were both zero-initialized, so key = E[ctx] + U*tanh(V*h_ctx) has
  identically zero gradient in both directions (dL/dU contains tanh(Vh)=0, dL/dV contains U^T=0).
- Measured after epoch 01: |ctx_v| = 0.000000, |ctx_u| = 0.000000.
- A11 epoch_01 is bit-identical to A06 epoch_01: alpha 1.469670, log_tau -1.988431,
  val_loss 4.511642. alpha/log_tau trained normally, which masked the dead branch.

What ran:
- epoch 01: train 4.9740 / val 4.5116 / val ppl 91.07, 7m32s
- checkpoints epoch_01..05.pt kept here as evidence
- temps 78-80 C, SM 1905 MHz, DISPLAY held by python.exe (powercfg snapshots present)

Action: arm paused (queue PAUSED, pause_count=1). Fixed init (ctx_v ~ N(0,0.01), ctx_u = 0)
plus mechanism liveness gate required before attempt03. Directory kept, nothing deleted.
