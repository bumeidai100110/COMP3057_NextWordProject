"""Lemma-map artifact loading and per-target lemma supervision arrays.

The lemma map is a frozen product built over the v2 surface vocabulary. This
module reads it fail-closed and derives the three per-target supervision
arrays required by SPEC section 3.2:

  * ``lemma_target``: lemma row id for every surface token.
  * ``lemma_mask``: 1 when the position enters the lemma CE, 0 when the
    surface is a non-word token that must be masked out.
  * ``fallback``: 1 for identity-fallback positions and for masked non-word
    positions, so the fallback share is never silently dropped.

The lemma label size ``L`` is read from the artifact; no constant for L
appears in product code. The head reserves two extra rows (PAD / UNK) beyond
the real lemma labels, so the model-side lemma vocabulary size is ``L + 2``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .config import PROJECT_ROOT
from .errors import DataError

if TYPE_CHECKING:
    from .data import Vocabulary

#: Reserved head rows beyond the real lemma labels: row 0 is the PAD lemma
#: row and row 1 is the UNK lemma row, mirroring the surface vocabulary.
RESERVED_LEMMA_ROWS = 2

NON_WORD_BUCKETS = (
    "digits",
    "punctuation",
    "roman_numerals",
    "special_tokens",
    "other_non_word",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class LemmaMap:
    """Resolved lemma map with supervision arrays aligned to the surface vocab."""

    lemma_itos: list[str]
    lemma_target: list[int]
    lemma_mask: list[int]
    fallback: list[int]
    source_by_surface: dict[str, str]
    gate_passed: bool
    vocab_file: str
    vocab_sha256: str

    @property
    def lemma_label_size(self) -> int:
        """Real lemma head rows L, read from the artifact."""
        return len(self.lemma_itos)

    @property
    def lemma_vocab_size(self) -> int:
        """Model-side lemma head rows: L plus the reserved PAD / UNK rows."""
        return self.lemma_label_size + RESERVED_LEMMA_ROWS

    def target_for(self, surface_id: int) -> int:
        return self.lemma_target[surface_id]

    def mask_for(self, surface_id: int) -> int:
        return self.lemma_mask[surface_id]


def _resolve_payload_path(map_path: Path) -> Path:
    """Accept either the artifact directory or the payload JSON itself."""
    if map_path.is_dir():
        return map_path / "surface_to_lemma.json"
    return map_path


def load_lemma_map(map_path: Path | str, vocab: Vocabulary) -> LemmaMap:
    """Load and validate a lemma-map artifact fail-closed.

    Raises :class:`DataError` when the payload is missing, corrupt, recorded
    against a different surface vocabulary, or its recorded vocabulary hash
    does not match the current frozen vocabulary file.
    """
    payload_path = _resolve_payload_path(Path(map_path))
    if not payload_path.exists():
        raise DataError(
            f"lemma map artifact missing: {payload_path}. Expected: a directory "
            "with surface_to_lemma.json or the payload JSON itself."
        )
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DataError(f"lemma map payload corrupt: {payload_path}: {error}") from error

    recorded_v = payload.get("V")
    if recorded_v != vocab.vocab_size:
        raise DataError(
            f"lemma map V={recorded_v!r} does not match frozen vocab "
            f"V={vocab.vocab_size}; refusing to start."
        )

    recorded_sha = payload.get("vocab_sha256")
    vocab_path = payload.get("vocab_file")
    if vocab_path is not None:
        vocab_file = Path(vocab_path)
        if not vocab_file.is_absolute():
            vocab_file = PROJECT_ROOT / vocab_file
        current_sha = _sha256_file(vocab_file)
        if recorded_sha != current_sha:
            raise DataError(
                "lemma map vocab_sha256 does not match the current frozen "
                f"vocabulary ({vocab_path}); rebuild the map against this vocab."
            )

    lemma_itos = payload.get("lemma_itos")
    if not isinstance(lemma_itos, list) or not lemma_itos:
        raise DataError("lemma map payload has no lemma_itos list")
    surface_map = payload.get("map")
    sources = payload.get("sources", {})
    if not isinstance(surface_map, dict):
        raise DataError("lemma map payload has no map table")

    special_buckets: set[str] = set()
    buckets = payload.get("special", {}).get("buckets", {})
    for bucket in NON_WORD_BUCKETS:
        special_buckets.update(buckets.get(bucket, []))

    lemma_target: list[int] = []
    lemma_mask: list[int] = []
    fallback: list[int] = []
    source_by_surface: dict[str, str] = {}
    for sid in range(vocab.vocab_size):
        sid_str = str(sid)
        surface = vocab.itos[sid]
        source = sources.get(sid_str, "identity")
        source_by_surface[surface] = source
        lemma_id = int(surface_map.get(sid_str, 0))
        lemma_target.append(lemma_id)
        if surface in special_buckets:
            lemma_mask.append(0)
            fallback.append(1)
        elif source == "identity":
            lemma_mask.append(1)
            fallback.append(1)
        else:
            lemma_mask.append(1)
            fallback.append(0)

    gate = payload.get("coverage", {}).get("gate", {})
    gate_passed = bool(gate.get("passed", False))

    return LemmaMap(
        lemma_itos=lemma_itos,
        lemma_target=lemma_target,
        lemma_mask=lemma_mask,
        fallback=fallback,
        source_by_surface=source_by_surface,
        gate_passed=gate_passed,
        vocab_file=str(vocab_file) if vocab_path is not None else "",
        vocab_sha256=str(recorded_sha or ""),
    )


def lemma_target_stats(
    segments: list, lemma_map: LemmaMap
) -> dict[str, int | float]:
    """Count mapped / fallback / masked targets over the supplied segments.

    Counts are computed over actual segment tokens, so the fallback share
    reflects the served training stream rather than the type table.
    """
    mapped = 0
    fallback = 0
    masked_nonword = 0
    total = 0
    for segment in segments:
        for sid in segment.ids:
            total += 1
            if lemma_map.lemma_mask[sid] == 0:
                masked_nonword += 1
                fallback += 1
            elif lemma_map.fallback[sid] == 1:
                fallback += 1
            else:
                mapped += 1
    return {
        "lemma_label_size": lemma_map.lemma_label_size,
        "lemma_vocab_size": lemma_map.lemma_vocab_size,
        "total_target_tokens": total,
        "mapped_tokens": mapped,
        "fallback_tokens": fallback,
        "masked_nonword_tokens": masked_nonword,
        "fallback_share": round(fallback / total, 4) if total else 0.0,
        "gate_passed": lemma_map.gate_passed,
    }
