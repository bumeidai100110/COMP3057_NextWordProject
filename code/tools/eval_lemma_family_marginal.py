"""Head-recheck harness: score the trained surface head under one lemma/form table.

Inference-only re-evaluation of an already trained M2 checkpoint. Only the
encoder (embedding + LSTM) and the retained surface output head are used for
the primary metrics; the trained lemma head and form head are excluded from
every new-table pass. They are restored solely for an optional legacy anchor
block that reproduces the original 1,000-window diagnosis on the old table.

Primary protocol (family marginalization, surface head only):

* ``lemma_top1``: for each window, marginalize the surface softmax onto lemma
  families by summing member-surface probability mass; the family with the
  largest mass is the predicted lemma, compared with the gold lemma of the
  target surface under the loaded table.
* ``form_top1_gold_lemma``: renormalize the surface distribution inside the
  gold-lemma family, take the argmax member surface and read its form class.
  This bypasses the discredited form head entirely.
* ``joint``: lemma hit AND form hit on the same window.

Window selection matches ``code/diagnose_dead_branch.py``: the first N windows
of the canonical Test-ID ``NextWordDataset`` in dataset order, ``shuffle=False``,
context length 32, fixed seed 42. Unmapped targets (punctuation, special
tokens, digits, OOV) have no gold lemma/form and are excluded from the lemma
and form denominators; their count is reported separately.

Usage (absolute project interpreter)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' tools\\eval_lemma_family_marginal.py `
      --checkpoint ..\\runs\\2026-11-26-morph\\checkpoints\\m2.pt `
      --table-dir ..\\runs\\2026-11-26-morph\\data `
      --windows 1000 --seed 42 --context-len 32 --batch-size 64 `
      --out ..\\runs\\2026-12-03-lemma-table-v2\\head-recheck\\old_table.json `
      --include-legacy-heads
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import NextWordDataset, prepare_data  # noqa: E402
from nwlm.head_recheck import (  # noqa: E402
    FamilyTables,
    aggregate_hits,
    build_index,
    load_family_tables,
    per_class_form_accuracy,
    score_family,
    score_legacy_heads,
)
from nwlm.morph_model import DualHeadLM  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json  # noqa: E402

DEFAULT_CHECKPOINT = (
    _CODE_DIR.parent / "runs" / "2026-11-26-morph" / "checkpoints" / "m2.pt"
)
DEFAULT_TABLE_DIR = _CODE_DIR.parent / "runs" / "2026-11-26-morph" / "data"
ANCHOR_REFERENCE = (
    _CODE_DIR.parent
    / "runs"
    / "2026-12-02-morph-assembly-redecode"
    / "results"
    / "closure_coverage.json"
)

# Frozen anchors from the original 1,000-window diagnosis (mapped targets n=816).
LEGACY_ANCHORS = {
    "lemma_top1": 0.2230,
    "form_top1_gold_lemma": 0.9596,
    "joint": 0.2218,
    "mapped_targets": 816,
}

REQUIRED_BACKBONE_KEYS = (
    "embedding.weight",
    "lstm.weight_ih_l0",
    "lstm.weight_hh_l0",
    "lstm.bias_ih_l0",
    "lstm.bias_hh_l0",
    "lstm.weight_ih_l1",
    "lstm.weight_hh_l1",
    "lstm.bias_ih_l1",
    "lstm.bias_hh_l1",
    "output.weight",
    "output.bias",
)

SPLIT_NAMES = ("test_id", "test_ood", "val")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--split", choices=SPLIT_NAMES, default="test_id")
    parser.add_argument("--windows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Force device; auto picks CUDA when available, else CPU.",
    )
    parser.add_argument(
        "--include-legacy-heads",
        action="store_true",
        help="Also score the restored lemma/form heads for anchor calibration.",
    )
    return parser.parse_args(argv)


def _git_head() -> str:
    for git_cmd in ("git", r"D:\Desktop\作业\Git\cmd\git.exe"):
        try:
            result = subprocess.run(
                [git_cmd, "rev-parse", "HEAD"],
                cwd=_CODE_DIR.parent,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            continue
    return "unknown"


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return get_device()
    return torch.device(choice)


def _load_checkpoint_model(
    checkpoint: dict,
    vocab_size: int,
    cfg: Config,
    device: torch.device,
    restore_label_heads: bool,
) -> tuple[DualHeadLM, dict[str, list[str]]]:
    """Rebuild the M2 model and restore backbone + surface head weights.

    The state dict is loaded with ``strict=False`` so a label-head shape
    mismatch cannot block the backbone restore. Missing / unexpected keys are
    recorded explicitly; every required backbone and surface-head key must be
    present, otherwise the harness raises instead of silently scoring an
    untrained encoder.

    Unless ``restore_label_heads`` is set, the old-table lemma and form head
    weights are filtered out before loading: those heads were trained against
    the legacy 6,844-way lemma space, are incompatible with a new table, and
    must not drive any primary metric.
    """
    lemma_size = int(checkpoint["tables"]["lemma_size"])
    model = DualHeadLM(vocab_size, lemma_size, cfg)
    state = dict(checkpoint["model_state_dict"])

    excluded_label_head_keys: list[str] = []
    if not restore_label_heads:
        excluded_label_head_keys = sorted(
            key for key in state
            if key.startswith("lemma_head.") or key.startswith("form_head.")
        )
        for key in excluded_label_head_keys:
            del state[key]

    missing, unexpected = model.load_state_dict(state, strict=False)

    missing_required = [key for key in REQUIRED_BACKBONE_KEYS if key not in checkpoint["model_state_dict"]]
    if missing_required:
        raise RuntimeError(f"Checkpoint missing required backbone keys: {missing_required}")

    model.to(device)
    model.eval()
    report = {
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected),
        "excluded_label_head_keys": excluded_label_head_keys,
        "restored_label_heads": restore_label_heads,
    }
    return model, report


def _anchor_reference() -> dict:
    """Read the frozen original anchors when the forensic JSON is available."""
    reference = dict(LEGACY_ANCHORS)
    if ANCHOR_REFERENCE.exists():
        payload = json.loads(ANCHOR_REFERENCE.read_text(encoding="utf-8"))
        head = payload.get("head_sharpness", {})
        if "lemma_head" in head:
            reference["lemma_top1"] = head["lemma_head"].get("top1_hit")
        if "form_head_teacher_lemma" in head:
            reference["form_top1_gold_lemma"] = head["form_head_teacher_lemma"].get("top1_hit")
        if "joint_lemma_and_form_teacher_hit" in head:
            reference["joint"] = head["joint_lemma_and_form_teacher_hit"]
        reference["source"] = str(ANCHOR_REFERENCE)
    else:
        reference["source"] = "embedded LEGACY_ANCHORS (forensic JSON absent)"
    return reference


def _confusion_misses(
    mapped: torch.Tensor,
    gold_lemma: torch.Tensor,
    pred_lemma: torch.Tensor,
    targets: torch.Tensor,
    pred_top_surface: torch.Tensor,
    tables: FamilyTables,
    top_k: int = 50,
) -> dict:
    """Aggregate lemma-confusion misses into a sorted counter."""
    counter: Counter[tuple[int, int]] = Counter()
    examples: dict[tuple[int, int], dict[str, str]] = {}
    mapped_list = mapped.tolist()
    gold_list = gold_lemma.tolist()
    pred_list = pred_lemma.tolist()
    target_list = targets.tolist()
    top_surface_list = pred_top_surface.tolist()
    vocab = tables.surface_by_string
    vocab_by_id = {sid: surface for surface, sid in vocab.items()}

    for i, is_mapped in enumerate(mapped_list):
        if not is_mapped:
            continue
        if pred_list[i] == gold_list[i]:
            continue
        key = (int(gold_list[i]), int(pred_list[i]))
        counter[key] += 1
        if key not in examples:
            examples[key] = {
                "gold_lemma": tables.lemma_strings[gold_list[i]],
                "pred_lemma": tables.lemma_strings[pred_list[i]],
                "gold_surface": vocab_by_id.get(target_list[i], str(target_list[i])),
                "pred_top_surface": vocab_by_id.get(
                    top_surface_list[i], str(top_surface_list[i])
                ),
            }

    misses = []
    for (gold_id, pred_id), count in counter.most_common(top_k):
        row = {"count": count}
        row.update(examples[(gold_id, pred_id)])
        misses.append(row)

    return {
        "correct": int((mapped & (pred_lemma == gold_lemma)).sum().item()),
        "wrong": int((mapped & (pred_lemma != gold_lemma)).sum().item()),
        "top_misses": misses,
        "top_k": top_k,
    }


def _resolve_repo_path(path: Path) -> Path:
    """Resolve a CLI path to an absolute path (relative to the launch cwd)."""
    return path.resolve()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)

    args.checkpoint = _resolve_repo_path(args.checkpoint)
    args.table_dir = _resolve_repo_path(args.table_dir)
    args.out = _resolve_repo_path(args.out)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.table_dir.exists():
        raise FileNotFoundError(f"Table directory not found: {args.table_dir}")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = Config.from_dict(checkpoint.get("config", {}))
    cfg = Config(
        data_dir=BOOKS_DIR,
        context_len=args.context_len,
        batch_size=args.batch_size,
        seed=args.seed,
        min_freq=cfg.min_freq,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        attention_heads=cfg.attention_heads,
        morph_readout=cfg.morph_readout,
        attention_view=cfg.attention_view,
    )

    data = prepare_data(cfg, verbose=False)
    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")

    model, load_report = _load_checkpoint_model(
        checkpoint,
        data.vocab.vocab_size,
        cfg,
        device,
        restore_label_heads=args.include_legacy_heads,
    )
    load_report["restored_label_heads"] = bool(args.include_legacy_heads)

    tables = load_family_tables(args.table_dir, data.vocab)
    index = build_index(tables, data.vocab.vocab_size, device)

    segments = {
        "test_id": data.test_id_segments,
        "test_ood": data.test_ood_segments,
        "val": data.val_segments,
    }[args.split]
    dataset = NextWordDataset(segments, cfg.context_len, return_raw=True)
    window_count = min(args.windows, len(dataset))
    indices = list(range(window_count))

    # Per-batch accumulation tensors (family protocol).
    family_records: dict[str, list[torch.Tensor]] = {
        "target": [],
        "mapped": [],
        "gold_lemma": [],
        "gold_form": [],
        "pred_lemma": [],
        "pred_form": [],
        "pred_top_surface": [],
        "lemma_hit": [],
        "form_hit": [],
        "joint_hit": [],
    }
    legacy_records: dict[str, list[torch.Tensor]] = {
        "mapped": [],
        "lemma_hit": [],
        "form_hit": [],
        "joint_hit": [],
    }

    with torch.no_grad():
        for start in range(0, window_count, args.batch_size):
            batch_idx = indices[start : start + args.batch_size]
            contexts, targets, raws = [], [], []
            for i in batch_idx:
                context, target, raw, _ctx_raw, _book = dataset[i]
                contexts.append(context)
                targets.append(int(target))
                raws.append(raw)
            context_t = torch.stack(contexts).to(device)
            target_t = torch.tensor(targets, dtype=torch.long, device=device)

            hidden = model.readout_hidden(context_t)
            surface_logits = model.output(hidden)
            probs = torch.softmax(surface_logits, dim=-1)

            family = score_family(probs, target_t, tables, index)
            family_records["target"].append(target_t.cpu())
            for key in family_records:
                if key == "target":
                    continue
                family_records[key].append(family[key].cpu())

            if args.include_legacy_heads:
                legacy = score_legacy_heads(model, hidden, target_t, index)
                for key in legacy_records:
                    legacy_records[key].append(legacy[key].cpu())

    def _stack(records: dict[str, list[torch.Tensor]], key: str) -> torch.Tensor:
        return torch.cat(records[key], dim=0) if records[key] else torch.empty(0)

    mapped = _stack(family_records, "mapped")
    gold_lemma = _stack(family_records, "gold_lemma")
    gold_form = _stack(family_records, "gold_form")
    pred_lemma = _stack(family_records, "pred_lemma")
    pred_form = _stack(family_records, "pred_form")
    pred_top_surface = _stack(family_records, "pred_top_surface")
    lemma_hit = _stack(family_records, "lemma_hit")
    form_hit = _stack(family_records, "form_hit")
    joint_hit = _stack(family_records, "joint_hit")
    target_t = _stack(family_records, "target")

    family_metrics = {
        "lemma_top1": aggregate_hits(lemma_hit, mapped),
        "form_top1_gold_lemma": aggregate_hits(form_hit, mapped),
        "joint": aggregate_hits(joint_hit, mapped),
        "per_class_form": per_class_form_accuracy(gold_form, pred_form, mapped),
        "lemma_confusion": _confusion_misses(
            mapped, gold_lemma, pred_lemma, target_t, pred_top_surface, tables
        ),
    }

    legacy_block: dict[str, object] | None = None
    if args.include_legacy_heads:
        leg_mapped = _stack(legacy_records, "mapped")
        leg_lemma = _stack(legacy_records, "lemma_hit")
        leg_form = _stack(legacy_records, "form_hit")
        leg_joint = _stack(legacy_records, "joint_hit")
        anchors = _anchor_reference()

        def _legacy_block(hits: torch.Tensor, anchor_key: str) -> dict:
            block = aggregate_hits(hits, leg_mapped)
            reference = anchors.get(anchor_key)
            block["reference"] = reference
            block["delta_vs_reference"] = (
                None if reference is None or block["rate"] is None
                else round(block["rate"] - float(reference), 4)
            )
            block["matches_reference_4dp"] = (
                reference is not None and block["rate_4dp"] == round(float(reference), 4)
            )
            return block

        legacy_block = {
            "definition": (
                "Original head-based diagnosis: lemma head argmax over real lemma "
                "rows; form head conditioned on the true lemma (teacher forcing), "
                "9-way softmax argmax form class. Mirrors "
                "code/diagnose_dead_branch.py on the same windows."
            ),
            "lemma_top1": _legacy_block(leg_lemma, "lemma_top1"),
            "form_top1_gold_lemma": _legacy_block(leg_form, "form_top1_gold_lemma"),
            "joint": _legacy_block(leg_joint, "joint"),
            "anchor_reference": anchors,
        }

    table_stats = tables.family_stats()
    payload = {
        "experiment": "head-recheck family marginalization",
        "provenance": {
            "git_commit": _git_head(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "device": str(device),
            "seed": args.seed,
            "split": args.split,
            "context_len": args.context_len,
            "batch_size": args.batch_size,
            "windows_requested": args.windows,
            "windows_used": window_count,
            "dataset_size": len(dataset),
            "checkpoint": str(args.checkpoint),
            "table_dir": str(args.table_dir),
            "command_line": [sys.executable, *sys.argv],
        },
        "checkpoint": {
            "vocab_size": data.vocab.vocab_size,
            "legacy_lemma_size": int(checkpoint["tables"]["lemma_size"]),
            "parameters": count_parameters(model),
            "load_report": load_report,
        },
        "window_selection": {
            "rule": (
                "First N windows of NextWordDataset(<split>_segments, "
                "context_len=32, return_raw=True), dataset order, shuffle=False; "
                "matches code/diagnose_dead_branch.py."
            ),
            "windows_used": window_count,
            "dataset_size": len(dataset),
        },
        "table": {
            "dir": str(args.table_dir),
            **table_stats,
            "coverage": tables.coverage,
            "surface_id_mismatches": tables.surface_id_mismatches,
            "unknown_forms": tables.unknown_forms,
            "compression_note": (
                "A table that assigns every surface its own lemma makes lemma "
                "top-1 degenerate and inflated: lemma prediction collapses onto "
                "surface prediction while the gold lemma is the surface itself. "
                "Read the old-vs-new lemma delta together with lemma_count and "
                "compression_ratio_surfaces_per_lemma."
            ),
        },
        "metrics": {
            "windows": {
                "n": window_count,
                "mapped": int(mapped.sum().item()),
                "unmapped": int((~mapped).sum().item()),
            },
            "family_marginal": family_metrics,
            "legacy_head_anchor": legacy_block,
        },
    }

    ensure_dir(args.out.parent)
    save_json(payload, args.out)
    print(f"[Save] {args.out}")
    print(
        f"[Family] n={family_metrics['lemma_top1']['n']} | "
        f"lemma top1 {family_metrics['lemma_top1']['rate_4dp']} | "
        f"form top1 {family_metrics['form_top1_gold_lemma']['rate_4dp']} | "
        f"joint {family_metrics['joint']['rate_4dp']}"
    )
    if legacy_block is not None:
        print(
            f"[Legacy] lemma {legacy_block['lemma_top1']['rate_4dp']} "
            f"(ref {legacy_block['lemma_top1']['reference']}) | "
            f"form {legacy_block['form_top1_gold_lemma']['rate_4dp']} "
            f"(ref {legacy_block['form_top1_gold_lemma']['reference']}) | "
            f"joint {legacy_block['joint']['rate_4dp']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
