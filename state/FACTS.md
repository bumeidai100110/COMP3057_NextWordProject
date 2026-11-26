# Facts

Numbers that documents quote are rendered from metrics JSON. Edit the prose, never
the block: `python code/tools/agentops.py sync-facts` rewrites what is between the
markers, and `sync-facts --check` fails when a block drifted.

<!-- BEGIN:GENERATED:headline -->
| Variant | Parameters | Test perplexity | Top-1 | Top-5 |
|---|---|---|---|---|
| basic | 5011840 | 80.7691 | 0.2225 | 0.4544 |
| attn | 5604608 | 77.4846 | 0.2267 | 0.4591 |
| copy | 5307521 | 78.4053 | 0.2251 | 0.4567 |
| both | 5900289 | 75.8610 | 0.2275 | 0.4615 |<!-- END:GENERATED:headline -->

Source: `runs/2026-11-24-four-variant/results/comparison.json`. The morphology
combination is reported separately because it was trained in a later workstream, not
because it belongs to a different comparison.
