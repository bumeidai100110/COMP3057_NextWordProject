"""Read-only head-recheck: lemma/form family tables and marginalization scorer.

This module backs the head-recheck experiment that scores an already-trained
surface head under two different lemma/form label tables. It deliberately
depends only on ``lemma_vocab.json`` and ``surface_map.json``; the legacy
``form_table.json`` aggregate is not required.

Two scoring protocols are implemented:

* Family marginalization (primary): the surface softmax is marginalized onto
  lemma families by summing member-surface probability mass; the form call is
  conditioned on the gold lemma by renormalizing the surface distribution
  inside that family. The trained lemma/form heads are never consulted.
* Legacy head anchor (calibration only): the trained lemma head and the
  teacher-conditioned form head are scored exactly as the original 1,000-window
  diagnosis did, so the harness can prove its window selection reproduces the
  frozen 0.2230 / 0.9596 anchors before any new-table number is read.

No training, no fine-tuning and no model surgery happens here; every function
runs under ``torch.no_grad()`` at the call site.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .morphology import FORM_CLASSES
from .utils import load_json

FORM_INDEX: dict[str, int] = {form: index for index, form in enumerate(FORM_CLASSES)}


@dataclass(frozen=True)
class FamilyTables:
    """Lemma / surface grouping read straight from the stage-2 JSON files.

    Attributes:
        lemma_size: Number of lemma rows in ``lemma_vocab.json``.
        lemma_strings: ``lemma_id -> lemma string``.
        surface_to_lemma_form: ``surface_id -> (lemma_id, form)`` for mapped
            word surfaces.
        lemma_to_surface_ids: ``lemma_id -> sorted [surface_id, ...]``.
        surface_by_string: Surface string -> vocabulary id (Stage-1 vocab).
        coverage: Raw ``coverage`` block from ``surface_map.json``.
        surface_id_mismatches: Entries whose stored ``surface_id`` disagrees
            with the Stage-1 vocabulary id for the same string.
        unknown_forms: Form literals not present in ``FORM_CLASSES``.
    """

    lemma_size: int
    lemma_strings: list[str]
    surface_to_lemma_form: dict[int, tuple[int, str]]
    lemma_to_surface_ids: dict[int, list[int]]
    surface_by_string: dict[str, int]
    coverage: dict[str, Any]
    surface_id_mismatches: list[dict[str, Any]]
    unknown_forms: list[str]

    @property
    def mapped_surfaces(self) -> int:
        return len(self.surface_to_lemma_form)

    def family_stats(self) -> dict[str, Any]:
        """Compression diagnostics that qualify how readable lemma top-1 is."""
        family_sizes = [len(ids) for ids in self.lemma_to_surface_ids.values()]
        singleton = sum(1 for size in family_sizes if size == 1)
        multi = sum(1 for size in family_sizes if size >= 2)
        lemma_count = self.lemma_size
        mapped = self.mapped_surfaces
        return {
            "lemma_count": lemma_count,
            "mapped_surfaces": mapped,
            "singleton_lemmas": singleton,
            "multi_member_lemmas": multi,
            "empty_families": sum(1 for size in family_sizes if size == 0),
            "mean_family_size": (mapped / lemma_count) if lemma_count else None,
            "compression_ratio_surfaces_per_lemma": (mapped / lemma_count) if lemma_count else None,
            "max_family_size": max(family_sizes) if family_sizes else 0,
        }


def load_family_tables(table_dir: str | Path, vocab: Any) -> FamilyTables:
    """Read and validate lemma/surface tables from a directory.

    Args:
        table_dir: Directory holding ``lemma_vocab.json`` and
            ``surface_map.json``.
        vocab: Stage-1 vocabulary exposing ``stoi`` and ``itos``.

    Returns:
        Populated :class:`FamilyTables`.

    Raises:
        FileNotFoundError: If either required JSON file is missing.
        ValueError: If lemma ids are not contiguous or a surface entry points
            at an unknown lemma id.
    """
    table_dir = Path(table_dir)
    lemma_path = table_dir / "lemma_vocab.json"
    surface_path = table_dir / "surface_map.json"
    if not lemma_path.exists():
        raise FileNotFoundError(f"Missing lemma table: {lemma_path}")
    if not surface_path.exists():
        raise FileNotFoundError(f"Missing surface map: {surface_path}")

    lemma_payload = load_json(lemma_path)
    surface_payload = load_json(surface_path)

    lemmas = lemma_payload["lemmas"]
    lemma_size = int(lemma_payload["size"])
    lemma_strings = [""] * lemma_size
    lemma_ids_seen: set[int] = set()
    for row in lemmas:
        lemma_id = int(row["lemma_id"])
        lemma_ids_seen.add(lemma_id)
        lemma_strings[lemma_id] = row["lemma"]
    expected_ids = set(range(lemma_size))
    if lemma_ids_seen != expected_ids:
        missing = sorted(expected_ids - lemma_ids_seen)[:5]
        raise ValueError(f"lemma ids are not contiguous; missing={missing}")

    surface_by_string = dict(vocab.stoi)
    surface_to_lemma_form: dict[int, tuple[int, str]] = {}
    mismatches: list[dict[str, Any]] = []
    unknown_forms: list[str] = []

    for entry in surface_payload["entries"]:
        surface = entry["surface"]
        stored_id = int(entry["surface_id"])
        lemma_id = int(entry["lemma_id"])
        form = entry["form"]
        if lemma_id < 0 or lemma_id >= lemma_size:
            raise ValueError(f"surface {surface!r} points at unknown lemma {lemma_id}")
        vocab_id = surface_by_string.get(surface)
        if vocab_id is not None and vocab_id != stored_id:
            mismatches.append(
                {"surface": surface, "stored_id": stored_id, "vocab_id": vocab_id}
            )
        if form not in FORM_INDEX and form not in unknown_forms:
            unknown_forms.append(form)
        surface_to_lemma_form[stored_id] = (lemma_id, form)

    lemma_to_surface_ids: dict[int, list[int]] = {
        lemma_id: [] for lemma_id in range(lemma_size)
    }
    for surface_id, (lemma_id, _form) in surface_to_lemma_form.items():
        lemma_to_surface_ids[lemma_id].append(surface_id)
    for lemma_id in lemma_to_surface_ids:
        lemma_to_surface_ids[lemma_id].sort()

    return FamilyTables(
        lemma_size=lemma_size,
        lemma_strings=lemma_strings,
        surface_to_lemma_form=surface_to_lemma_form,
        lemma_to_surface_ids=lemma_to_surface_ids,
        surface_by_string=surface_by_string,
        coverage=dict(surface_payload.get("coverage", {})),
        surface_id_mismatches=mismatches,
        unknown_forms=unknown_forms,
    )


@dataclass
class TableIndex:
    """Device tensors backing the batch scorer."""

    lemma_of: torch.Tensor
    form_of: torch.Tensor
    mapped_ids: torch.Tensor
    lemma_size: int


def build_index(tables: FamilyTables, vocab_size: int, device: torch.device) -> TableIndex:
    """Build per-vocab-id lemma/form index tensors on ``device``."""
    lemma_of = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    form_of = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    for surface_id, (lemma_id, form) in tables.surface_to_lemma_form.items():
        lemma_of[surface_id] = lemma_id
        form_of[surface_id] = FORM_INDEX.get(form, -1)
    mapped_ids = torch.tensor(
        sorted(tables.surface_to_lemma_form), dtype=torch.long, device=device
    )
    return TableIndex(
        lemma_of=lemma_of,
        form_of=form_of,
        mapped_ids=mapped_ids,
        lemma_size=tables.lemma_size,
    )


def score_family(
    probs: torch.Tensor,
    targets: torch.Tensor,
    tables: FamilyTables,
    index: TableIndex,
) -> dict[str, torch.Tensor]:
    """Score the surface softmax under the family-marginalization protocol.

    Args:
        probs: Surface probabilities ``(batch, vocab_size)`` (softmax output).
        targets: Target surface ids ``(batch,)``.
        tables: Loaded family tables.
        index: Device index tensors from :func:`build_index`.

    Returns:
        Dictionary with boolean/long tensors ``mapped``, ``gold_lemma``,
        ``gold_form``, ``pred_lemma``, ``pred_form``, ``lemma_hit``,
        ``form_hit``, ``joint_hit`` and ``pred_top_surface``. Unmapped rows
        carry ``-1`` labels and ``False`` hits.
    """
    batch = targets.size(0)
    device = probs.device
    vocab_size = probs.size(1)

    gold_lemma = index.lemma_of[targets]
    gold_form = index.form_of[targets]
    mapped = gold_lemma >= 0

    # Family mass: sum surface probability over every member of each lemma.
    fam_mass = torch.zeros(batch, index.lemma_size, device=device)
    if index.mapped_ids.numel() > 0:
        member_lemmas = index.lemma_of[index.mapped_ids]
        fam_mass.index_add_(
            1,
            member_lemmas,
            probs[:, index.mapped_ids],
        )
    pred_lemma = fam_mass.argmax(dim=1)

    # Form call conditioned on the gold lemma: renormalize inside the family.
    pred_form = torch.full((batch,), -1, dtype=torch.long, device=device)
    pred_top_surface = torch.full((batch,), -1, dtype=torch.long, device=device)
    for i in range(batch):
        if not bool(mapped[i]):
            continue
        members = tables.lemma_to_surface_ids[int(gold_lemma[i].item())]
        if not members:
            continue
        member_tensor = torch.tensor(members, dtype=torch.long, device=device)
        member_probs = probs[i, member_tensor]
        top_local = int(member_probs.argmax(dim=0).item())
        top_sid = members[top_local]
        pred_top_surface[i] = top_sid
        pred_form[i] = int(index.form_of[top_sid].item())

    lemma_hit = pred_lemma.eq(gold_lemma) & mapped
    form_hit = pred_form.eq(gold_form) & mapped
    joint_hit = lemma_hit & form_hit

    return {
        "mapped": mapped,
        "gold_lemma": gold_lemma,
        "gold_form": gold_form,
        "pred_lemma": pred_lemma,
        "pred_form": pred_form,
        "pred_top_surface": pred_top_surface,
        "lemma_hit": lemma_hit,
        "form_hit": form_hit,
        "joint_hit": joint_hit,
        "vocab_size": vocab_size,
    }


def score_legacy_heads(
    model: torch.nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    index: TableIndex,
) -> dict[str, torch.Tensor]:
    """Reproduce the original head-based diagnosis on the mapped targets.

    This mirrors ``code/diagnose_dead_branch.py`` exactly: the lemma head
    argmax over real lemma rows, and the form head conditioned on the true
    lemma. It exists only to calibrate the harness against the frozen
    0.2230 / 0.9596 anchors on the old table; it is never used for a
    new-table pass.
    """
    from .morph_model import LEMMA_ROW_OFFSET  # local import to avoid cycle

    lemma_logits = model.lemma_head(hidden)
    lemma_probs = F.softmax(lemma_logits[:, LEMMA_ROW_OFFSET:], dim=-1)
    pred_lemma = lemma_probs.argmax(dim=-1)

    gold_lemma = index.lemma_of[targets]
    gold_form = index.form_of[targets]
    mapped = gold_lemma >= 0
    teacher_lemma = gold_lemma.clamp(min=0)

    form_logits = model.form_logits_for_lemma(hidden, teacher_lemma)
    pred_form = form_logits.argmax(dim=-1)

    lemma_hit = pred_lemma.eq(gold_lemma) & mapped
    form_hit = pred_form.eq(gold_form) & mapped
    joint_hit = lemma_hit & form_hit

    return {
        "mapped": mapped,
        "gold_lemma": gold_lemma,
        "gold_form": gold_form,
        "pred_lemma": pred_lemma,
        "pred_form": pred_form,
        "lemma_hit": lemma_hit,
        "form_hit": form_hit,
        "joint_hit": joint_hit,
    }


def _rate(correct: int, n: int) -> float | None:
    return (correct / n) if n else None


def _round4(value: float | None) -> float | None:
    return round(float(value), 4) if value is not None else None


def _fmt4(value: float | None) -> str | None:
    """Format a rate with exactly four decimals (trailing zeros kept)."""
    return f"{value:.4f}" if value is not None else None


def aggregate_hits(
    hits: torch.Tensor, mapped: torch.Tensor
) -> dict[str, Any]:
    """Count hits on mapped targets and return rate plus 4-decimal rate."""
    n = int(mapped.sum().item())
    correct = int((hits & mapped).sum().item())
    rate = _rate(correct, n)
    return {
        "n": n,
        "correct": correct,
        "rate": rate,
        "rate_4dp": _round4(rate),
        "rate_str": _fmt4(rate),
    }


def per_class_form_accuracy(
    gold_form: torch.Tensor,
    pred_form: torch.Tensor,
    mapped: torch.Tensor,
) -> dict[str, dict[str, Any]]:
    """Per-form-class accuracy under whichever protocol produced the labels."""
    out: dict[str, dict[str, Any]] = {}
    for form in FORM_CLASSES:
        idx = FORM_INDEX[form]
        class_mask = mapped & gold_form.eq(idx)
        n = int(class_mask.sum().item())
        correct = int((pred_form.eq(idx) & class_mask).sum().item())
        accuracy = _rate(correct, n)
        out[form] = {"n": n, "correct": correct, "accuracy": accuracy,
                     "accuracy_4dp": _round4(accuracy),
                     "accuracy_str": _fmt4(accuracy)}
    unknown = int((mapped & gold_form.eq(-1)).sum().item())
    if unknown:
        out["<unknown>"] = {"n": unknown, "correct": None, "accuracy": None,
                            "accuracy_4dp": None, "accuracy_str": None}
    return out
