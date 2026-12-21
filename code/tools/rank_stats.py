"""Per-position target-rank distribution for finished arms (read-only inference).

Reuses the v2 corpus pipeline and the same target / mask conventions as
``nwlm.evaluation``: the fixed Test-ID / Test-OOD splits, ``NextWordDataset``
windows, PAD / UNK handling, and the punctuation-based words-only split. No
training step, no optimizer, no hyperparameter change, no checkpoint mutation.

Denominators
------------
``overall``
    Every valid in-vocab target position. Excludes:
      * PAD targets (PAD_ID);
      * OOV targets whose raw token is absent from ``vocab.stoi`` (there is
        no in-vocab row to rank against);
      * the first token of each segment, which ``NextWordDataset`` never emits
        as a target.

``word``
    ``overall`` positions minus punctuation targets. The punctuation id set is
    the same ``punctuation_ids(vocab)`` set the existing ``word_target`` subset
    uses; everything excluded from ``overall`` stays excluded here.

Ranks are 1-based competition ranks on descending log-probability: tied scores
share the smallest rank (``rank = 1 + #entries with a strictly greater
score``).

Usage::

    python code/tools/rank_stats.py
    python code/tools/rank_stats.py --arm A01_tied256_base_s42
    python code/tools/rank_stats.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    PAD_ID,
    NextWordDataset,
    Vocabulary,
    make_loader,
    prepare_data,
    prepare_data_v2,
    punctuation_ids,
)
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import get_device, load_json  # noqa: E402

ROOT = _TOOLS_DIR.parents[1]
RUNS_DIR = ROOT / "runs" / "2026-12-03-corpus-v2"
REGISTRY_PATH = ROOT / "state" / "arm_registry.json"
REPORT_PATH = ROOT / "report" / "ARM_RANK_TABLE.md"

SPLITS = ("id", "ood")
SPLIT_SEGMENTS = {"id": "test_id_segments", "ood": "test_ood_segments"}
DENOMINATORS = ("overall", "word")

OVERALL_RULE = (
    "Included: in-vocab target positions from the fixed NextWordDataset windows. "
    "Excluded: PAD targets; OOV targets whose raw token is not in vocab.stoi; "
    "the first token of each segment (never emitted as a target by "
    "NextWordDataset)."
)
WORD_RULE = (
    "Included: overall positions whose target id is not a punctuation id (same "
    "punctuation_ids set as the existing word_target subset). Excluded: "
    "everything excluded from overall, plus punctuation targets."
)


# ---------------------------------------------------------------------------
# Pure rank / statistics helpers (unit-tested without a model or corpus)
# ---------------------------------------------------------------------------


def competition_rank(scores: torch.Tensor, target: int) -> int:
    """1-based competition rank of ``target`` under descending scores.

    Tied scores share the smallest rank: rank = 1 + count of entries with a
    strictly greater score.
    """
    target_score = scores[target]
    return int((scores > target_score).sum().item()) + 1


def target_in_vocab(target_id: int, target_raw: str, vocab: Vocabulary) -> bool:
    """A position enters the overall denominator only when its target is in vocab."""
    if target_id == PAD_ID:
        return False
    return target_raw in vocab.stoi


def summarize_ranks(ranks: list[int]) -> dict[str, Any]:
    """Median / p25 / p75 / MRR for one denominator, rounded to 4 decimals."""
    if not ranks:
        return {"n": 0, "median": None, "p25": None, "p75": None, "mrr": None}
    arr = np.asarray(ranks, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75], method="linear")
    mrr = float((1.0 / arr).mean())
    return {
        "n": int(arr.size),
        "median": round(float(q50), 4),
        "p25": round(float(q25), 4),
        "p75": round(float(q75), 4),
        "mrr": round(mrr, 4),
    }


# ---------------------------------------------------------------------------
# Checkpoint / model loading
# ---------------------------------------------------------------------------


def _list_epoch_checkpoints(checkpoint_dir: Path) -> list[Path]:
    return sorted(checkpoint_dir.glob("epoch_*.pt"))


def select_checkpoint(checkpoint_dir: Path) -> tuple[Path, dict[str, Any], str]:
    """Pick the best epoch snapshot, falling back to ``both.pt``.

    Epoch payloads each carry the tracked ``best_val_loss`` up to that epoch;
    the minimum recorded loss identifies the arm's best snapshot. State dict
    key is ``best_state_dict`` for epoch snapshots and ``model_state_dict`` for
    the legacy ``both.pt``.
    """
    best_path: Path | None = None
    best_loss = float("inf")
    for path in _list_epoch_checkpoints(checkpoint_dir):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        loss = float(payload.get("best_val_loss", float("inf")))
        if loss < best_loss:
            best_path, best_loss = path, loss
    if best_path is not None:
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        return best_path, payload, "best_state_dict"

    both_path = checkpoint_dir / "both.pt"
    if both_path.exists():
        payload = torch.load(both_path, map_location="cpu", weights_only=False)
        return both_path, payload, "model_state_dict"
    raise FileNotFoundError(f"no checkpoint under {checkpoint_dir}")


def _prepare_bundle(cfg: Config):
    if cfg.subset_file is not None or cfg.corpus_manifest is not None:
        return prepare_data_v2(cfg, verbose=False)
    return prepare_data(cfg, download=False, verbose=False)


def load_arm(run_dir: Path, device: torch.device) -> tuple[Any, Config, str, dict[str, Any]]:
    checkpoint_dir = run_dir / "checkpoints"
    ckpt_path, payload, state_key = select_checkpoint(checkpoint_dir)
    cfg = Config.from_dict(payload["config"])
    data = _prepare_bundle(cfg)
    model = build_model(data.vocab.vocab_size, cfg).to(device)
    model.load_state_dict(payload[state_key], strict=True)
    model.freeze_pad_row()
    model.eval()
    return model, cfg, ckpt_path.name, data


# ---------------------------------------------------------------------------
# Per-split scan
# ---------------------------------------------------------------------------


@torch.no_grad()
def scan_split(
    model: Any,
    data: Any,
    cfg: Config,
    split: str,
    vocab: Vocabulary,
    punct_ids: set[int],
    device: torch.device,
) -> dict[str, list[int]]:
    segments = getattr(data, SPLIT_SEGMENTS[split])
    dataset = NextWordDataset(segments, cfg.context_len, return_raw=True)
    loader = make_loader(
        dataset,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    punct_tensor = torch.tensor(sorted(punct_ids), dtype=torch.long, device=device)

    overall_ranks: list[int] = []
    word_ranks: list[int] = []
    for batch in loader:
        context = batch[0].to(device)
        target = batch[1].to(device)
        target_raw = batch[2]
        log_probs = model(context)
        target_scores = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        ranks = (log_probs > target_scores.unsqueeze(1)).sum(dim=1) + 1

        for index in range(target.size(0)):
            target_id = int(target[index].item())
            raw = target_raw[index]
            if not target_in_vocab(target_id, raw, vocab):
                continue
            rank = int(ranks[index].item())
            overall_ranks.append(rank)
            if not torch.isin(target[index], punct_tensor):
                word_ranks.append(rank)

    return {"overall": overall_ranks, "word": word_ranks}


def _build_record(
    arm_id: str,
    checkpoint: str,
    split: str,
    denominator: str,
    ranks: list[int],
) -> dict[str, Any]:
    stats = summarize_ranks(ranks)
    return {
        "arm_id": arm_id,
        "checkpoint": checkpoint,
        "split": split,
        "denominator": denominator,
        "n": stats["n"],
        "median": stats["median"],
        "p25": stats["p25"],
        "p75": stats["p75"],
        "mrr": stats["mrr"],
        "mask_rule": OVERALL_RULE if denominator == "overall" else WORD_RULE,
    }


def evaluate_arm(arm: dict[str, Any], device: torch.device, force: bool) -> dict[str, Any]:
    arm_id = arm["id"]
    run_dir = RUNS_DIR / arm["dir"]
    results_dir = run_dir / "results"
    output_path = results_dir / "rank_stats.json"
    if output_path.exists() and not force:
        cached = load_json(output_path)
        print(f"[Skip] {arm_id}: {output_path} already present")
        return cached

    model, cfg, checkpoint, data = load_arm(run_dir, device)
    punct_ids = punctuation_ids(data.vocab)

    records: list[dict[str, Any]] = []
    for split in SPLITS:
        ranks_by_denom = scan_split(model, data, cfg, split, data.vocab, punct_ids, device)
        for denominator in DENOMINATORS:
            records.append(
                _build_record(arm_id, checkpoint, split, denominator, ranks_by_denom[denominator])
            )

    payload = {
        "arm_id": arm_id,
        "checkpoint": checkpoint,
        "controlled_variable": arm.get("controlled_variable"),
        "arch": arm.get("arch"),
        "mechanism": arm.get("mechanism"),
        "seed": arm.get("seed"),
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp_path.replace(output_path)
    print(f"[Save] {arm_id}: {output_path} ({len(records)} records)")
    return payload


def select_arms(registry: dict[str, Any], only: list[str]) -> list[dict[str, Any]]:
    arms = [a for a in registry["arms"] if a.get("status") in {"done", "eval_pending"}]
    if only:
        arms = [a for a in arms if a["id"] in only]
    return [a for a in arms if (RUNS_DIR / a["dir"]).is_dir()]


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_report(payloads: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Arm Rank Distribution",
        "",
        "Per-position target rank on Test-ID / Test-OOD; generated by "
        "``code/tools/rank_stats.py``. Ranks are 1-based competition ranks on "
        "descending log-probability; tied scores share the smallest rank.",
        "",
        "## Denominator definitions",
        "",
        f"- **overall**: {OVERALL_RULE}",
        f"- **word**: {WORD_RULE}",
        "",
        "## Test-ID overall summary",
        "",
        "| Arm | Control variable | n | median | p25 | p75 | MRR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _find(payload: dict[str, Any], split: str, denom: str) -> dict[str, Any]:
        for record in payload["records"]:
            if record["split"] == split and record["denominator"] == denom:
                return record
        return {}

    for payload in payloads:
        row = _find(payload, "id", "overall")
        lines.append(
            "| {arm} | {cv} | {n} | {median} | {p25} | {p75} | {mrr} |".format(
                arm=payload["arm_id"],
                cv=payload.get("controlled_variable") or "",
                n=_fmt(row.get("n")),
                median=_fmt(row.get("median")),
                p25=_fmt(row.get("p25")),
                p75=_fmt(row.get("p75")),
                mrr=_fmt(row.get("mrr")),
            )
        )

    lines += [
        "",
        "## Full long table",
        "",
        "| Arm | Split | Denominator | n | median | p25 | p75 | MRR |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for payload in payloads:
        for record in payload["records"]:
            lines.append(
                "| {arm} | {split} | {denom} | {n} | {median} | {p25} | {p75} | {mrr} |".format(
                    arm=payload["arm_id"],
                    split=record["split"],
                    denom=record["denominator"],
                    n=_fmt(record["n"]),
                    median=_fmt(record["median"]),
                    p25=_fmt(record["p25"]),
                    p75=_fmt(record["p75"]),
                    mrr=_fmt(record["mrr"]),
                )
            )
    return "\n".join(lines) + "\n"


def collect_payloads() -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for path in sorted(RUNS_DIR.glob("a0*/results/rank_stats.json")):
        payloads.append(load_json(path))
    payloads.sort(key=lambda item: item["arm_id"])
    return payloads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", default=[], help="restrict to one arm id")
    parser.add_argument("--force", action="store_true", help="rewrite existing rank_stats.json")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="render the markdown report from existing rank_stats.json files",
    )
    args = parser.parse_args(argv)

    registry = load_json(REGISTRY_PATH)
    device = get_device()

    if not args.report_only:
        arms = select_arms(registry, args.arm)
        for arm in arms:
            evaluate_arm(arm, device, force=args.force)

    payloads = collect_payloads()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(payloads), encoding="utf-8")
    print(f"[Save] Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
