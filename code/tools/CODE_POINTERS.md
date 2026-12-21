# Code pointers — verified against the current tree (T-0026 R6)

Read-only cross-check. Path note: the modules live under `code/nwlm/`, not
`code/models/` as the brief assumed; that is a path drift, not a behavior change.

## Variant switch table — `code/nwlm/registry.py`

`apply_flags` (`registry.py:161-166`) copies the registered `use_attention` /
`use_copy` switches onto the config. The four shipped variants:

| variant | use_attention | use_copy | registry lines | description |
|---|---|---|---|---|
| `basic` | False | False | 63-66 | Plain LSTM readout baseline. |
| `attn` | True | False | 71-74 | Dual-view attention readout on top of the LSTM. |
| `copy` | False | True | 79-82 | Copy head over the final LSTM state. |
| `both` | True | True | 87-90 | Attention readout plus copy head. |

| File:line | Key fragment | Matches description? | Drift note |
|---|---|---|---|
| `code/nwlm/registry.py:63-66` | `name="basic", use_attention=False, use_copy=False` | Yes | — |
| `code/nwlm/registry.py:71-74` | `name="attn", use_attention=True, use_copy=False` | Yes | — |
| `code/nwlm/registry.py:79-82` | `name="copy", use_attention=False, use_copy=True` | Yes | — |
| `code/nwlm/registry.py:87-90` | `name="both", use_attention=True, use_copy=True` | Yes | Brief said 86-93; `both` block is 87-90, inside that range. File path drifted `code/models/` -> `code/nwlm/`. |

## Copy mixture — `code/nwlm/models.py`

| File:line | Key fragment | Matches description? | Drift note |
|---|---|---|---|
| `code/nwlm/models.py:407` | `p_copy = torch.zeros_like(p_vocab)` | Yes | — |
| `code/nwlm/models.py:408` | `p_copy.scatter_add_(1, context_ids, copy_attention)` | Yes | Scatter of copy attention onto context ids. |
| `code/nwlm/models.py:411` | `p_copy = p_copy / p_copy.sum(...).clamp_min(1e-12)` | Yes | Renormalization before mixture. |
| `code/nwlm/models.py:412` | `p_next = p_generate.unsqueeze(1) * p_vocab + (1.0 - p_generate).unsqueeze(1) * p_copy` | Yes | Generation/copy mixture as described. Brief said 407-412; exact match. |

## Interlayer residual — `code/nwlm/models.py` (`InterlayerAttention`)

| File:line | Key fragment | Matches description? | Drift note |
|---|---|---|---|
| `code/nwlm/models.py:422` | `class InterlayerAttention(nn.Module):` | Yes | Class spans 422-451; brief said 422-451, exact match. |
| `code/nwlm/models.py:439` | `query = h_upper` | Yes | Query is the upper-layer state itself. |
| `code/nwlm/models.py:440-441` | `keys = self.key_proj(h_lower)` / `values = self.value_proj(h_lower)` | Yes | Attends to lower-layer same-window states. |
| `code/nwlm/models.py:445-448` | `causal_mask = torch.triu(..., diagonal=1)`; `scores.masked_fill(causal_mask, -1e9)` | Yes | Causal mask cuts off anything after the own position. |
| `code/nwlm/models.py:436` | `self.alpha = nn.Parameter(torch.zeros(()))` | Yes | Gate zero-initialized. |
| `code/nwlm/models.py:451` | `return h_upper + self.alpha * attended` | Yes | Residual term vanishes at init. |

## Per-example extended OOV vocabulary — `code/nwlm/evaluation.py`

| File:line | Key fragment | Matches description? | Drift note |
|---|---|---|---|
| `code/nwlm/evaluation.py:246-313` | `def evaluate_copy_oov(model, loader, vocab, device)` | Yes | Function spans 246-313; brief said 246-313, exact match. |
| `code/nwlm/evaluation.py:280-285` | `extended_tokens = list(vocab.itos)`; `extended_to_id = dict(vocab.stoi)`; unseen context tokens appended per example | Yes | Extended vocab is rebuilt on the fly per example, not a fixed open vocabulary. |
| `code/nwlm/evaluation.py:290-297` | `p_copy_extended.index_add_(0, context_extended, copy_attention[index])`; mixed with `p_generate` gate | Yes | OOV context mass enters through the copy side only. |

## Detached-channel hardening — power policy / queue holder

| File:line | Key fragment | Matches description? | Drift note |
|---|---|---|---|
| `code/tools/power_policy.py::_powercfg_text` | capture bytes, `decode("utf-8", errors="replace")` | Yes | A CP936 detached console emits GBK bytes; replace-decode keeps the reader thread alive and `_powercfg_timeouts` still extracts the `0x........` hex index. |
| `code/tools/train_queue.py::_gpu_compute_apps` | keep only `python.exe` / `pythonw.exe` rows | Yes | WDDM counts graphical processes as compute (REFERENCE.md §7), so they are filtered out; the authoritative holder signal stays `check_startup_blockers`. |

## Inconsistencies found

- Path drift only: all four modules are under `code/nwlm/`, the brief's
  `code/models/` paths do not exist in this tree. No semantic mismatch was
  found against any described behavior.
- `both` block lines 87-90 sit inside the brief's 86-93 estimate; no real
  offset beyond that.
