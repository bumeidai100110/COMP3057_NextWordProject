"""Stage-4 decode-path unit checks: assembly fallback, dropping of
unassemblable pairs, top-k ordering, lemma row offset, composed normalization,
``<unk>`` passthrough mass and the empty-context path.

Standalone: no pytest dependency, every assertion prints its name and measured
value, and the process exits 1 on the first failing assertion. All models here
are small fakes; no trained checkpoint is required.

Run with the project interpreter::

  & 'D:\\Anything\\python\\python.exe' code\\tests\\test_morph_decode.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import torch  # noqa: E402

from nwlm.morph_decode import (  # noqa: E402
    DecodeTables,
    compose_distribution,
    decode_step,
    encode,
)
from nwlm.morphology import FORM_CLASSES, realize  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one assertion with its measured value."""
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def _make_tables() -> DecodeTables:
    """Tiny three-lemma table for controlled decode checks."""
    return DecodeTables(
        lemma_size=3,
        lemma_strings=["go", "see", "run"],
        surface_to_lemma_form={4: (0, "base"), 5: (0, "s"), 6: (1, "irregular-past")},
        lemma_forms={
            0: {"base": ["go"], "s": ["goes"]},
            1: {"irregular-past": ["saw"]},
            2: {"base": ["run"]},
        },
        surface_by_string={
            "<pad>": 0,
            "<unk>": 1,
            ".": 2,
            ",": 3,
            "go": 4,
            "goes": 5,
            "saw": 6,
            "run": 7,
        },
        pair_attested={(0, "base"), (0, "s"), (1, "irregular-past"), (2, "base")},
    )


class _FakeModel(torch.nn.Module):
    """Deterministic stand-in exposing the heads decode_step calls."""

    def __init__(self, lemma_logits: torch.Tensor, form_logits: torch.Tensor):
        super().__init__()
        self._lemma_logits = lemma_logits
        self._form_logits = form_logits

    def encode(self, context: torch.Tensor) -> torch.Tensor:
        return torch.zeros(context.size(0), 8)

    def lemma_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._lemma_logits.unsqueeze(0)

    def form_logits_for_lemma(
        self, hidden: torch.Tensor, lemma_ids: torch.Tensor
    ) -> torch.Tensor:
        return self._form_logits.unsqueeze(0)


def main() -> int:
    tables = _make_tables()

    # --- 1. Assembly fallback: absent pair is rule-realized, flagged. --------
    # Lemma 0 base attested; lemma 2 form "s" has no table row -> realize.
    lemma_logits = torch.tensor(
        [[2.0, 1.0, 0.5, 1.5, 0.0]], dtype=torch.float32
    )
    form_logits = torch.zeros(len(FORM_CLASSES), dtype=torch.float32)
    model = _FakeModel(lemma_logits[0], form_logits)
    candidates = decode_step(model, tables, torch.zeros(32, dtype=torch.long), top_k=20)
    surfaces = {c.surface for c in candidates}

    check(
        "assembly::table_hit_present",
        "go" in surfaces,
        f"candidates={[c.surface for c in candidates]}",
    )
    runs = [c for c in candidates if c.surface == "runs"]
    check(
        "assembly::rule_assembled_novel_string",
        len(runs) == 1 and runs[0].assembled and runs[0].surface_id is None,
        f"runs={runs[0] if runs else None}",
    )

    # --- 2. Unified realizer: irregular-past assembles from the static map. ---
    check(
        "realize::irregular_past_assembles_from_map",
        realize("see", "irregular-past") == "saw",
        f"saw -> {realize('see', 'irregular-past')}",
    )
    from nwlm.morph_decode import _pair_resolution

    _, _, _, novel_pairs, unassemblable, _ = _pair_resolution(tables, vocab_size=12)
    check(
        "realize::no_unassemblable_in_mapped_table",
        len(unassemblable) == 0,
        f"unassemblable={unassemblable}",
    )

    # A lemma absent from the irregular map still leaves its irregular-past
    # pair unassemblable; that pair is recorded, not faked.
    gap_tables = DecodeTables(
        lemma_size=1,
        lemma_strings=["zzqx"],
        surface_to_lemma_form={4: (0, "base")},
        lemma_forms={0: {"base": ["zzqx"]}},
        surface_by_string={"<pad>": 0, "<unk>": 1, "zzqx": 4},
        pair_attested={(0, "base")},
    )
    _, _, _, _, gap_unassemblable, _ = _pair_resolution(gap_tables, vocab_size=5)
    check(
        "realize::unassemblable_pair_recorded",
        len(gap_unassemblable) > 0
        and all(form == "irregular-past" for _lemma, form in gap_unassemblable),
        f"gap_unassemblable={gap_unassemblable}",
    )
    check(
        "realize::attested_and_map_irregular_present",
        "saw" in surfaces and "went" in surfaces,
        f"candidates={[c.surface for c in candidates]}",
    )

    # --- 3. Top-k ordering follows joint score descending. --------------------
    scores = [c.score for c in candidates]
    check(
        "ordering::scores_descending",
        scores == sorted(scores, reverse=True),
        f"scores={[round(s, 6) for s in scores]}",
    )
    capped = decode_step(model, tables, torch.zeros(32, dtype=torch.long))
    check(
        "ordering::top_k_capped",
        len(capped) <= 5,
        f"len={len(capped)}",
    )

    # --- 4. Lemma argmax row is shifted back by LEMMA_ROW_OFFSET. -------------
    # Row 3 is lemma_id 1 ("see"); make it the dominant lemma row.
    offset_logits = torch.tensor(
        [[0.0, 0.0, 0.0, 5.0, 0.0]], dtype=torch.float32
    )
    offset_model = _FakeModel(offset_logits[0], form_logits)
    offset_candidates = decode_step(offset_model, tables, torch.zeros(32, dtype=torch.long))
    top = offset_candidates[0]
    check(
        "lemma_offset::argmax_row_minus_2",
        top.lemma == "see",
        f"top={top.surface}/{top.lemma}/{top.form}",
    )

    # --- 5. Composed distribution normalizes to a proper simplex. -------------
    B, V = 2, 12
    lemma_logits_full = torch.randn(B, tables.lemma_size + 2)
    form_probs_all = torch.softmax(torch.randn(B, tables.lemma_size, 9), dim=-1)
    flat_probs = torch.softmax(torch.randn(B, V), dim=-1)
    composed = compose_distribution(lemma_logits_full, form_probs_all, tables, flat_probs)
    sums = composed["composed_probs"].sum(dim=1)
    max_dev = float((sums - 1.0).abs().max().item())
    check(
        "composed::normalizes_to_one",
        max_dev < 1e-9,
        f"max_abs_dev={max_dev:.3e} sums={sums.tolist()}",
    )

    # --- 6. <unk> passthrough mass survives into the composed distribution. --
    flat_fixed = torch.full((1, V), 0.02)
    flat_fixed[0, 1] = 0.5  # <unk> row
    flat_fixed = flat_fixed / flat_fixed.sum()
    lemma_logits_one = torch.zeros(1, tables.lemma_size + 2)
    form_one = torch.softmax(torch.zeros(1, tables.lemma_size, 9), dim=-1)
    composed_one = compose_distribution(lemma_logits_one, form_one, tables, flat_fixed)
    unk_prob = float(composed_one["composed_probs"][0, 1].item())
    check(
        "unk::passthrough_probability_positive",
        unk_prob > 0.0,
        f"p_composed(<unk>)={unk_prob:.6f}",
    )
    check(
        "unk::share_reported",
        abs(composed_one["unk_mass_share"][0] - unk_prob) < 1e-9,
        f"share={composed_one['unk_mass_share'][0]:.6f} p={unk_prob:.6f}",
    )

    # --- 7. Empty / all-pad context does not crash. ---------------------------
    empty_hidden = encode(model, torch.tensor([], dtype=torch.long))
    check(
        "empty_context::hidden_finite",
        torch.isfinite(empty_hidden).all().item() and empty_hidden.shape[0] == 1,
        f"shape={tuple(empty_hidden.shape)}",
    )
    empty_candidates = decode_step(model, tables, torch.tensor([], dtype=torch.long))
    check(
        "empty_context::decode_no_crash",
        isinstance(empty_candidates, list) and len(empty_candidates) <= 5,
        f"len={len(empty_candidates)}",
    )

    print("=" * 78)
    if failures:
        print(f"DECODE TEST FAILED: {len(failures)} assertion(s): {failures}")
        return 1
    print("ALL DECODE ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
