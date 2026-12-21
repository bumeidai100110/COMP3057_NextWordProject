"""P1 offline redecode: paired old vs new morph assembly on the same Test-ID windows.

Inference only. No training step runs, no GPU is acquired and no existing run
directory is modified. The legacy multiply-assembly path stays intact; the new
logit-add single-softmax path lives in :mod:`nwlm.morph_assembly`.

Protocol:

* Checkpoint: ``runs/2026-11-26-morph/checkpoints/m2.pt`` (read-only).
* Windows: the first ``--windows`` Test-ID windows in dataset order
  (``shuffle=False``), matching the historical rule-assembly forensic scan.
  The window rule is deterministic and recorded in the report; no resampling
  of windows occurs.
* Both paths are scored on identical targets. Word-target, OOV and low-frequency
  subsets are tallied for each.
* Per-target losses are dumped to ``losses/*.npz`` in the format consumed by
  ``code/tools/bootstrap_delta.py``; the paired 1000-replicate CI uses the
  frozen seed ``20261127``.

Usage (project interpreter, CPU)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' redecode_morph_assembly.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    NextWordDataset,
    UNK_ID,
    punctuation_ids,
    prepare_data,
)
from nwlm.morph_assembly import (  # noqa: E402
    PROXY_LIMITATIONS,
    ClosureResolution,
    _allowed_rule_forms,
    all_form_logits,
    compose_distribution_logit_add,
    decode_step_new,
    resolve_closure,
)
from nwlm.morph_decode import (  # noqa: E402
    all_form_probs,
    build_decode_tables,
    compose_distribution,
    decode_step,
)
from nwlm.morphology import FORM_CLASSES, realize  # noqa: E402
from nwlm.morph_model import DualHeadLM  # noqa: E402
from nwlm.provenance import collect_snapshot  # noqa: E402
from nwlm.utils import ensure_dir, load_json, save_json  # noqa: E402

REPO_ROOT = _CODE_DIR.parent
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-02-morph-assembly-redecode"
DEFAULT_CHECKPOINT = REPO_ROOT / "runs" / "2026-11-26-morph" / "checkpoints" / "m2.pt"
DEFAULT_DATA_DIR = REPO_ROOT / "runs" / "2026-11-26-morph" / "data"

BOOTSTRAP_SEED = 20261127
BOOTSTRAP_ITERATIONS = 1000
BATCH_SIZE = 64


def _round4(value: float | None) -> float | None:
    """Round a reported scalar to four decimals; keep null as null."""
    if value is None:
        return None
    return round(float(value), 4)


def _ppl(mean_loss: float) -> float:
    """Perplexity from mean NLL, capped like the evaluator."""
    return float(torch.exp(torch.tensor(min(mean_loss, 20.0))).item())


class _SubsetAcc:
    """Running loss / top-1 counters for one variant on one subset."""

    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.n = 0
        self.top1 = 0

    def update(self, nll: torch.Tensor, hit: torch.Tensor, mask: torch.Tensor) -> None:
        self.n += int(mask.sum().item())
        self.loss_sum += float(nll[mask].sum().item())
        self.top1 += int(hit[mask].sum().item())

    def result(self) -> dict:
        if self.n == 0:
            return {"n": 0, "loss": None, "perplexity": None, "top1": None}
        loss = self.loss_sum / self.n
        return {
            "n": self.n,
            "loss": _round4(loss),
            "perplexity": _round4(_ppl(loss)),
            "top1": _round4(self.top1 / self.n),
        }


def _is_illegal(lemma_str: str, form: str, lemma_to_id: dict[str, int],
                closure: ClosureResolution) -> bool:
    """True when a rule-invented form violates the lemma's proxy rule set."""
    lemma_id = lemma_to_id.get(lemma_str)
    if lemma_id is None:
        return False
    allowed = _allowed_rule_forms(closure.proxy_by_lemma[lemma_id])
    return form not in allowed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired old/new morph assembly redecode.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--windows", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    args = parser.parse_args(argv)

    # Inference-only: force CPU, no grad, no GPU state touched.
    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    results_dir = ensure_dir(args.run_dir / "results")
    losses_dir = ensure_dir(args.run_dir / "losses")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    cfg = Config.from_dict(checkpoint.get("config", {}))
    cfg = Config(
        data_dir=BOOKS_DIR,
        context_len=32,
        batch_size=args.batch_size,
        seed=42,
        morph_readout=cfg.morph_readout,
    )
    data = prepare_data(cfg, verbose=False)

    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")

    model = DualHeadLM(
        data.vocab.vocab_size, checkpoint["tables"]["lemma_size"], cfg
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tables = build_decode_tables(args.data_dir, data.vocab)
    closure = resolve_closure(tables)
    lemma_to_id = {
        lemma: lemma_id for lemma_id, lemma in enumerate(tables.lemma_strings)
    }

    dataset = NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True)
    window_count = min(args.windows, len(dataset))
    indices = list(range(window_count))

    unmapped_ids = sorted(
        sid for sid in range(data.vocab.vocab_size)
        if sid not in tables.surface_to_lemma_form
    )

    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = torch.tensor(sorted(punct_ids), dtype=torch.long)
    counts = data.token_counts

    subsets = ("word_target", "oov_target", "low_freq")
    variants = ("flat", "old_composed", "new_composed")
    acc: dict[str, dict[str, _SubsetAcc]] = {
        v: {s: _SubsetAcc() for s in subsets} for v in variants
    }

    all_loss_old: list[float] = []
    all_loss_new: list[float] = []
    all_target: list[int] = []
    all_is_word: list[bool] = []

    outside_mass = {"lemma_special_rows": 0.0, "excluded_pairs_product": 0.0}

    # Normalization invariant probe on the first probe_n windows.
    probe_n = min(32, window_count)
    probe_ctx = torch.stack([dataset[i][0] for i in range(probe_n)])
    probe_hid = model.readout_hidden(probe_ctx)
    probe_flat = model.output(probe_hid).softmax(-1)
    probe_ll = model.lemma_head(probe_hid)
    probe_old = compose_distribution(
        probe_ll, all_form_probs(model, probe_hid), tables, probe_flat
    )
    probe_new = compose_distribution_logit_add(
        probe_ll, all_form_logits(model, probe_hid), closure, probe_flat, unmapped_ids
    )
    normalization_check = {
        "probe_windows": probe_n,
        "old_row_sum_max_abs_dev": _round4(
            float((probe_old["composed_probs"].sum(1) - 1.0).abs().max().item())
        ),
        "new_row_sum_max_abs_dev": _round4(
            float((probe_new["composed_probs"].sum(1) - 1.0).abs().max().item())
        ),
        "closure_raw_share_min": _round4(
            float(torch.tensor(probe_new["closure_raw_share"]).min().item())
        ),
        "closure_raw_share_max": _round4(
            float(torch.tensor(probe_new["closure_raw_share"]).max().item())
        ),
    }

    # Assembly-share and illegal-combination tallies over the decode scan.
    share = {
        "old": {"entries": 0, "assembled_entries": 0, "windows_assembled": 0,
                "argmax_assembled": 0, "windows": 0},
        "new": {"entries": 0, "assembled_entries": 0, "windows_assembled": 0,
                "argmax_assembled": 0, "windows": 0},
    }
    illegal = {
        "old": {"entries": 0, "windows": 0, "argmax": 0, "examples": []},
        "new": {"entries": 0, "windows": 0, "argmax": 0, "examples": []},
    }

    def _scan_candidates(variant: str, candidates, bucket_share, bucket_illegal) -> None:
        bucket_share["entries"] += len(candidates)
        assembled_here = sum(1 for c in candidates if c.assembled)
        bucket_share["assembled_entries"] += assembled_here
        if assembled_here > 0:
            bucket_share["windows_assembled"] += 1
        if candidates and candidates[0].assembled:
            bucket_share["argmax_assembled"] += 1
        illegal_here = 0
        for cand in candidates:
            if cand.assembled and _is_illegal(cand.lemma, cand.form, lemma_to_id, closure):
                illegal_here += 1
                if len(bucket_illegal["examples"]) < 30:
                    bucket_illegal["examples"].append(
                        {"surface": cand.surface, "lemma": cand.lemma, "form": cand.form}
                    )
        if illegal_here > 0:
            bucket_illegal["windows"] += 1
        bucket_illegal["entries"] += illegal_here
        if candidates and candidates[0].assembled and _is_illegal(
            candidates[0].lemma, candidates[0].form, lemma_to_id, closure
        ):
            bucket_illegal["argmax"] += 1

    # Batch forward passes for the scored metrics.
    for start in range(0, window_count, args.batch_size):
        batch_idx = indices[start:start + args.batch_size]
        contexts, targets, raws = [], [], []
        for i in batch_idx:
            context, target, target_raw, _ctx_raw, _book = dataset[i]
            contexts.append(context)
            targets.append(int(target))
            raws.append(target_raw)
        context_t = torch.stack(contexts).to(device)
        target_t = torch.tensor(targets, dtype=torch.long, device=device)

        hidden = model.readout_hidden(context_t)
        surface_logits = model.output(hidden)
        flat_log_probs = torch.log_softmax(surface_logits, dim=-1)
        flat_probs = flat_log_probs.exp()

        lemma_logits = model.lemma_head(hidden)
        form_probs_all = all_form_probs(model, hidden)
        old = compose_distribution(lemma_logits, form_probs_all, tables, flat_probs)
        old_probs = old["composed_probs"]

        form_logits_all = all_form_logits(model, hidden)
        new = compose_distribution_logit_add(
            lemma_logits, form_logits_all, closure, flat_probs, unmapped_ids
        )
        new_probs = new["composed_probs"]
        outside_mass["lemma_special_rows"] += new["outside_closure_mass"]["lemma_special_rows"]
        outside_mass["excluded_pairs_product"] += new["outside_closure_mass"]["excluded_pairs_product"]

        masks = {
            "word_target": ~torch.isin(target_t, punct_tensor),
            "oov_target": target_t.eq(UNK_ID),
            "low_freq": counts[target_t] <= 2,
        }

        variant_probs = {"flat": flat_probs, "old_composed": old_probs, "new_composed": new_probs}
        variant_nll: dict[str, torch.Tensor] = {}
        variant_hit: dict[str, torch.Tensor] = {}
        for name, probs in variant_probs.items():
            safe = probs.clamp_min(1e-12)
            nll = -safe.log().gather(1, target_t.unsqueeze(1)).squeeze(1)
            variant_nll[name] = nll
            variant_hit[name] = probs.argmax(dim=1).eq(target_t)
            for subset, mask in masks.items():
                acc[name][subset].update(nll, variant_hit[name], mask)

        # Per-target loss dumps for the paired bootstrap.
        all_loss_old.extend(variant_nll["old_composed"].tolist())
        all_loss_new.extend(variant_nll["new_composed"].tolist())
        all_target.extend(targets)
        all_is_word.extend(masks["word_target"].tolist())

    # Decode scan: top-5 candidates per window, old and new paths.
    for i in indices:
        context, _target, _raw, _ctx_raw, _book = dataset[i]
        context = context.to(device)
        old_candidates = decode_step(model, tables, context, top_k=5)
        new_candidates = decode_step_new(model, tables, closure, context, top_k=5)
        share["old"]["windows"] += 1
        share["new"]["windows"] += 1
        _scan_candidates("old", old_candidates, share["old"], illegal["old"])
        _scan_candidates("new", new_candidates, share["new"], illegal["new"])

    # Assembled-share report, three calibers per path.
    def _share_block(block: dict) -> dict:
        windows = block["windows"]
        entries = block["entries"]
        return {
            "windows": windows,
            "entries": entries,
            "assembled_entries": block["assembled_entries"],
            "entry_weighted_share": _round4(block["assembled_entries"] / entries) if entries else None,
            "token_weighted_share": _round4(block["windows_assembled"] / windows) if windows else None,
            "argmax_share": _round4(block["argmax_assembled"] / windows) if windows else None,
        }

    assembly_report = {
        "window_rule": "First N Test-ID windows in NextWordDataset order, shuffle=False; matches the historical rule_assembly forensic scan.",
        "window_count": window_count,
        "old": _share_block(share["old"]),
        "new": _share_block(share["new"]),
    }

    metrics_report = {
        "checkpoint": str(args.checkpoint),
        "window_count": window_count,
        "device": "cpu",
        "note": "Scored on the redecode window sample, not the full Test-ID split; subset n counts are sample-local.",
        "subsets": {
            subset: {
                variant: acc[variant][subset].result() for variant in variants
            }
            for subset in subsets
        },
    }

    illegal_report = {
        "definition": "Illegal = a rule-invented (non-attested) pair whose form is not admitted by the lemma's POS proxy rule set.",
        "proxy_limitations": PROXY_LIMITATIONS,
        "static_closure": {
            "old_path_assembled_pairs_violating_proxy": _static_old_illegal(tables, closure),
            "new_path_closed_illegal_pairs": len(closure.closed_illegal_pairs),
        },
        "decode_scan": {
            "old": {
                "illegal_entries": illegal["old"]["entries"],
                "windows_with_illegal": illegal["old"]["windows"],
                "illegal_argmax": illegal["old"]["argmax"],
                "examples": illegal["old"]["examples"],
            },
            "new": {
                "illegal_entries": illegal["new"]["entries"],
                "windows_with_illegal": illegal["new"]["windows"],
                "illegal_argmax": illegal["new"]["argmax"],
                "examples": illegal["new"]["examples"],
            },
        },
    }

    closure_report = {
        "proxy_counts": closure.proxy_counts,
        "closure_surface_ids": int(closure.closure_sids.numel()),
        "excluded_pairs": {
            "pos_blocked": len(closure.pos_blocked),
            "novel_outside_vocab": len(closure.novel_outside_vocab),
            "unassemblable": len(closure.unassemblable),
        },
        "outside_closure_mass_product_space": {
            "lemma_special_rows": _round4(outside_mass["lemma_special_rows"]),
            "excluded_pairs_product": _round4(outside_mass["excluded_pairs_product"]),
            "note": "Diagnostic mass in the legacy p(lemma)*p(form) product space; the closure softmax itself sums to one over closure surfaces.",
        },
    }

    save_json(metrics_report, results_dir / "metrics.json")
    save_json(normalization_check, results_dir / "normalization_check.json")
    save_json(assembly_report, results_dir / "assembly_share.json")
    save_json(illegal_report, results_dir / "illegal_combinations.json")
    save_json(closure_report, results_dir / "closure_diagnostics.json")

    # Loss dumps in bootstrap_delta.py format.
    loss_arr = np.asarray(all_loss_old, dtype=np.float64)
    target_arr = np.asarray(all_target, dtype=np.int64)
    is_word_arr = np.asarray(all_is_word, dtype=bool)
    np.savez(
        losses_dir / "old_test_id.npz",
        loss=loss_arr, target=target_arr, is_word=is_word_arr,
        split=np.asarray("test_id"),
    )
    np.savez(
        losses_dir / "new_test_id.npz",
        loss=np.asarray(all_loss_new, dtype=np.float64),
        target=target_arr, is_word=is_word_arr, split=np.asarray("test_id"),
    )

    # Paired bootstrap via the frozen repo tool.
    bootstrap_out = results_dir / "bootstrap.json"
    bootstrap_cmd = [
        sys.executable, str(REPO_ROOT / "code" / "tools" / "bootstrap_delta.py"),
        "--baseline", str(losses_dir / "old_test_id.npz"),
        "--candidate", str(losses_dir / "new_test_id.npz"),
        "--output", str(bootstrap_out),
        "--iterations", str(args.bootstrap_iterations),
        "--seed", str(args.bootstrap_seed),
        "--label", "new logit-add closure vs old multiply assembly (Test-ID redecode sample)",
    ]
    subprocess.run(bootstrap_cmd, check=True, cwd=REPO_ROOT)

    # Snapshot: copy executed source into code_snapshot/ and record the manifest.
    manifest = collect_snapshot(
        args.run_dir, command_line=[sys.executable, "redecode_morph_assembly.py", *sys.argv[1:]]
    )
    # The driver itself is not in the default snapshot file list; add it
    # explicitly so the snapshot reproduces this redecode exactly.
    import hashlib
    driver = _CODE_DIR / "redecode_morph_assembly.py"
    dest = args.run_dir / "code_snapshot" / "redecode_morph_assembly.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(driver.read_bytes())
    manifest["files"]["redecode_morph_assembly.py"] = {
        "sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "bytes": driver.stat().st_size,
    }
    (args.run_dir / "code_snapshot" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[Save] {results_dir}")
    print(f"[Windows] {window_count}")
    return 0


def _static_old_illegal(tables, closure: ClosureResolution) -> int:
    """Count legacy-path rule-assembled pairs that violate the proxy rule set.

    Mirrors the legacy ``_pair_resolution`` enumeration but flags pairs whose
    invented form is disallowed by the POS proxy.
    """
    count = 0
    for lemma_id, forms in tables.lemma_forms.items():
        proxy = closure.proxy_by_lemma[lemma_id]
        allowed = _allowed_rule_forms(proxy)
        lemma_str = tables.lemma_strings[lemma_id]
        for form in FORM_CLASSES:
            attested = forms.get(form)
            if attested:
                continue
            realized = realize(lemma_str, form)
            if realized is None:
                continue
            if form not in allowed:
                count += 1
    return count


if __name__ == "__main__":
    raise SystemExit(main())
