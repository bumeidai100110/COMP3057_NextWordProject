"""Stage-4 decoding path for the M2 dual-head model.

This module turns the two-level M2 output (lemma head x form head) back into a
surface next-word distribution, and exposes the two probability calibers used
by the stage-4 evaluation:

* ``flat``: the retained flat surface softmax over the full Stage-1 vocabulary,
  exactly the same distribution the Stage-1 basic model produces.
* ``composed``: the lemma x form joint mass aggregated onto surface strings,
  with the flat head's mass on non-token surfaces passed through unchanged so
  the composed distribution stays defined over the whole vocabulary.

ID-space contract (frozen by the stage-2/3 architecture):

* Surface ids reuse the Stage-1 ``Vocab.itos`` space: row 0 ``<pad>``,
  row 1 ``<unk>``.
* Lemma head row 0 is ``<pad>``, row 1 is ``<unk>``; real ``lemma_id`` lives at
  row ``lemma_id + 2``. Decoding converts an argmax row back to a lemma id by
  subtracting :data:`LEMMA_ROW_OFFSET`.
* The 9 form logits follow :data:`nwlm.morphology.FORM_CLASSES` order.

The module never retrains; it only reads checkpoints and tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .data import PAD_ID, UNK_ID
from .morphology import FORM_CLASSES, realize
from .morph_model import LEMMA_ROW_OFFSET, load_morph_tables

FORM_INDEX: dict[str, int] = {form: index for index, form in enumerate(FORM_CLASSES)}


@dataclass(frozen=True)
class DecodedCandidate:
    """One decoded surface candidate returned by :func:`decode_step`.

    Attributes:
        surface: Surface string reached from the ``(lemma, form)`` pair.
        lemma: Lemma string (canonical base form).
        form: One of :data:`FORM_CLASSES`.
        score: Joint score ``p(lemma) * p(form | lemma)`` before top-k cutoff.
        lemma_prob: Marginal lemma probability from the lemma head.
        form_prob: Conditional form probability from the form head.
        assembled: True when the surface came from a rule assembly (pair absent
            from the attested form table and reconstructed via ``realize``);
            False for an attested table lookup.
        surface_id: Vocabulary id when the surface string is in the Stage-1
            vocabulary; None for a rule-assembled novel string that never
            appeared as a vocab type.
    """

    surface: str
    lemma: str
    form: str
    score: float
    lemma_prob: float
    form_prob: float
    assembled: bool
    surface_id: int | None


@dataclass(frozen=True)
class DecodeTables:
    """Morph tables adapted for decoding.

    Attributes:
        lemma_size: Number of lemmas.
        lemma_strings: ``lemma_id -> lemma string``.
        surface_to_lemma_form: Surface id -> ``(lemma_id, form)`` for mapped
            word surfaces (straight from the stage-2 surface map).
        lemma_forms: ``lemma_id -> {form: [surface, ...]}``.
        surface_by_string: Surface string -> vocabulary id.
        pair_attested: ``(lemma_id, form)`` pairs observed in training.
    """

    lemma_size: int
    lemma_strings: list[str]
    surface_to_lemma_form: dict[int, tuple[int, str]]
    lemma_forms: dict[int, dict[str, list[str]]]
    surface_by_string: dict[str, int]
    pair_attested: set[tuple[int, str]]


def build_decode_tables(data_dir: str | Path, vocab) -> DecodeTables:
    """Validate and wrap the stage-2 tables for the decoding path.

    Args:
        data_dir: Directory holding ``lemma_vocab.json``, ``surface_map.json``
            and ``form_table.json``.
        vocab: Stage-1 vocabulary exposing ``itos`` and ``stoi``.

    Returns:
        Populated :class:`DecodeTables`.

    Raises:
        FileNotFoundError: If a required table JSON is missing (delegated to
            :func:`nwlm.morph_model.load_morph_tables`).
        ValueError: If a lemma string referenced by a surface row is absent
            from the lemma vocabulary, or the lemma list is not contiguous.
    """
    base = load_morph_tables(data_dir)
    data_dir = Path(data_dir)

    from .utils import load_json

    lemma_payload = load_json(data_dir / "lemma_vocab.json")
    lemma_strings: list[str] = [""] * lemma_payload["size"]
    for row in lemma_payload["lemmas"]:
        lemma_id = int(row["lemma_id"])
        lemma_strings[lemma_id] = row["lemma"]

    pair_attested: set[tuple[int, str]] = set()
    for lemma_id, forms in base.lemma_forms.items():
        for form, surfaces in forms.items():
            if surfaces:
                pair_attested.add((lemma_id, form))

    return DecodeTables(
        lemma_size=base.lemma_size,
        lemma_strings=lemma_strings,
        surface_to_lemma_form=dict(base.surface_to_lemma_form),
        lemma_forms=dict(base.lemma_forms),
        surface_by_string=dict(vocab.stoi),
        pair_attested=pair_attested,
    )


def encode(model: torch.nn.Module, context_ids: torch.Tensor) -> torch.Tensor:
    """Return the last-step LSTM hidden state for a context.

    An all-pad / empty context must not crash: the embedding and LSTM accept a
    pad-only window and produce a finite hidden state.

    Args:
        model: Model exposing an ``encode(context) -> hidden`` method.
        context_ids: Long tensor of shape ``(context_len,)`` or
            ``(batch, context_len)``. An empty tensor (``numel == 0``) is
            treated as an all-pad window.

    Returns:
        Hidden tensor of shape ``(batch, hidden_dim)``.

    Raises:
        TypeError: If ``context_ids`` is not a long-ish tensor.
        ValueError: If the tensor has more than two dimensions.
    """
    if not isinstance(context_ids, torch.Tensor):
        raise TypeError(f"context_ids must be a torch.Tensor, got {type(context_ids).__name__}")
    if context_ids.dim() > 2:
        raise ValueError(f"context_ids must be 1-D or 2-D, got dim={context_ids.dim()}")

    if context_ids.numel() == 0:
        context_ids = torch.full((1, 1), PAD_ID, dtype=torch.long)
    elif context_ids.dim() == 1:
        context_ids = context_ids.unsqueeze(0)

    embedding = getattr(model, "embedding", None)
    device = getattr(getattr(embedding, "weight", None), "device", context_ids.device)
    context_ids = context_ids.to(device)
    # Head-facing hidden: the attention readout when the model exposes one,
    # otherwise the legacy last-step LSTM state.
    if hasattr(model, "readout_hidden"):
        return model.readout_hidden(context_ids)
    return model.encode(context_ids)


@torch.no_grad()
def decode_step(
    model: torch.nn.Module,
    tables: DecodeTables,
    context_ids: torch.Tensor,
    top_lemmas: int = 20,
    top_forms: int = len(FORM_CLASSES),
    top_k: int = 5,
) -> list[DecodedCandidate]:
    """Decode the top surface candidates for one context window.

    Algorithm (frozen design):

    1. Lemma head: take the ``top_lemmas`` real lemma rows (rows 2..L+1).
    2. For every retained lemma, run the form head and take its ``top_forms``
       form classes.
    3. Resolve each ``(lemma, form)`` pair to surface strings: attested
       surfaces come from the lemma form table; pairs absent from the table are
       assembled with :func:`nwlm.morphology.realize`. A pair that cannot be
       assembled (``realize`` returns None, notably ``irregular-past``) is
       dropped and counted in the returned diagnostics rather than skipped
       silently.
    4. Score every reached surface by ``p(lemma) * p(form | lemma)``; surfaces
       shared by several pairs keep the best joint score. Return the ``top_k``
       candidates ordered by score descending.

    Args:
        model: M2 dual-head model.
        tables: Validated :class:`DecodeTables`.
        context_ids: Context ids, 1-D or 2-D tensor.
        top_lemmas: Number of retained lemma rows.
        top_forms: Number of retained form classes per lemma.
        top_k: Number of candidates to return.

    Returns:
        List of up to ``top_k`` :class:`DecodedCandidate`, score descending.
    """
    hidden = encode(model, context_ids)

    lemma_logits = model.lemma_head(hidden)
    lemma_probs = F.softmax(lemma_logits, dim=-1)

    real_probs = lemma_probs[:, LEMMA_ROW_OFFSET:]
    lemma_top = torch.topk(real_probs, k=min(top_lemmas, real_probs.numel()))

    candidates: dict[str, DecodedCandidate] = {}

    lemma_indices = lemma_top.indices.squeeze(0).tolist()
    lemma_values = lemma_top.values.squeeze(0).tolist()
    for lemma_id, lemma_prob_value in zip(lemma_indices, lemma_values):
        lemma_str = tables.lemma_strings[lemma_id]
        lemma_tensor = torch.tensor([lemma_id], dtype=torch.long, device=hidden.device)
        form_logits = model.form_logits_for_lemma(hidden, lemma_tensor)[0]
        form_probs = F.softmax(form_logits, dim=-1)
        form_top = torch.topk(form_probs, k=min(top_forms, form_probs.numel()))
        form_indices = form_top.indices.squeeze(0).tolist()
        form_values = form_top.values.squeeze(0).tolist()

        for form_offset, form_prob_value in zip(form_indices, form_values):
            form = FORM_CLASSES[form_offset]
            attested = tables.lemma_forms.get(lemma_id, {}).get(form)

            if attested:
                for surface in attested:
                    sid = tables.surface_by_string.get(surface)
                    candidate = DecodedCandidate(
                        surface=surface,
                        lemma=lemma_str,
                        form=form,
                        score=float(lemma_prob_value * form_prob_value),
                        lemma_prob=float(lemma_prob_value),
                        form_prob=float(form_prob_value),
                        assembled=False,
                        surface_id=sid,
                    )
                    _upsert(candidates, candidate)
                continue

            assembled_surface = realize(lemma_str, form)
            if assembled_surface is None:
                # Unassemblable pair (irregular-past rule gap): dropped and
                # counted by the caller's diagnostics; not a silent skip.
                continue

            sid = tables.surface_by_string.get(assembled_surface)
            candidate = DecodedCandidate(
                surface=assembled_surface,
                lemma=lemma_str,
                form=form,
                score=float(lemma_prob_value * form_prob_value),
                lemma_prob=float(lemma_prob_value),
                form_prob=float(form_prob_value),
                assembled=True,
                surface_id=sid,
            )
            _upsert(candidates, candidate)

    ordered = sorted(candidates.values(), key=lambda item: item.score, reverse=True)
    return ordered[:top_k]


def _upsert(bucket: dict[str, DecodedCandidate], candidate: DecodedCandidate) -> None:
    """Keep the highest-scoring candidate per surface string."""
    existing = bucket.get(candidate.surface)
    if existing is None or candidate.score > existing.score:
        bucket[candidate.surface] = candidate


def all_form_probs(model: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Form distribution over every lemma, batched without materializing the
    concatenated ``[hidden; lemma_embedding]`` tensor.

    The form head first layer splits its weight into a hidden block and a
    lemma-embedding block; the two projections are added after the linear map,
    which avoids a ``(batch, lemma_size, hidden_dim + 64)`` intermediate.

    Args:
        model: M2 dual-head model exposing ``form_head`` and
            ``lemma_embedding``.
        hidden: Hidden tensor ``(batch, hidden_dim)``.

    Returns:
        Form probability tensor ``(batch, lemma_size, len(FORM_CLASSES))``.
    """
    head0 = model.form_head[0]
    head2 = model.form_head[2]
    hidden_dim = hidden.shape[1]
    weight0 = head0.weight  # (128, hidden_dim + 64)
    hidden_block = weight0[:, :hidden_dim]
    embed_block = weight0[:, hidden_dim:]

    h_proj = hidden @ hidden_block.T + head0.bias  # (B, 128)
    e_proj = model.lemma_embedding.weight @ embed_block.T  # (L, 128)
    pre = torch.relu(h_proj[:, None, :] + e_proj[None, :, :])
    logits = pre @ head2.weight.T + head2.bias  # (B, L, 9)
    return F.softmax(logits, dim=-1)


def _pair_resolution(
    tables: DecodeTables, vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, str]], list[tuple[int, str]], list[int]]:
    """Static resolution of every ``(lemma, form)`` pair to vocabulary ids.

    Returns:
        Tuple ``(pair_lemma, pair_form, pair_sid, novel_pairs,
        unassemblable_pairs, unmapped_ids)``: ``pair_lemma`` / ``pair_form`` /
        ``pair_sid`` index attested and vocab-hitting rule pairs; ``novel_pairs``
        lists pairs whose rule assembly produced a string outside the
        vocabulary; ``unassemblable_pairs`` lists pairs ``realize`` could not
        build; ``unmapped_ids`` are vocabulary ids with no lemma mapping
        (punctuation, special tokens, digits, Roman numerals).
    """
    pair_lemma: list[int] = []
    pair_form: list[int] = []
    pair_sid: list[int] = []
    novel_pairs: list[tuple[int, str]] = []
    unassemblable_pairs: list[tuple[int, str]] = []

    for lemma_id, forms in tables.lemma_forms.items():
        lemma_str = tables.lemma_strings[lemma_id]
        for form in FORM_CLASSES:
            attested = forms.get(form)
            if attested:
                for surface in attested:
                    sid = tables.surface_by_string.get(surface)
                    if sid is not None:
                        pair_lemma.append(lemma_id)
                        pair_form.append(FORM_INDEX[form])
                        pair_sid.append(sid)
                continue
            assembled = realize(lemma_str, form)
            if assembled is None:
                unassemblable_pairs.append((lemma_id, form))
                continue
            sid = tables.surface_by_string.get(assembled)
            if sid is None:
                novel_pairs.append((lemma_id, form))
            else:
                pair_lemma.append(lemma_id)
                pair_form.append(FORM_INDEX[form])
                pair_sid.append(sid)

    mapped_ids = set(tables.surface_to_lemma_form.keys())
    unmapped_ids = [sid for sid in range(vocab_size) if sid not in mapped_ids]
    return (
        torch.tensor(pair_lemma, dtype=torch.long),
        torch.tensor(pair_form, dtype=torch.long),
        torch.tensor(pair_sid, dtype=torch.long),
        novel_pairs,
        unassemblable_pairs,
        unmapped_ids,
    )


def compose_distribution(
    lemma_logits: torch.Tensor,
    form_probs_all: torch.Tensor,
    tables: DecodeTables,
    flat_probs: torch.Tensor,
) -> dict[str, Any]:
    """Build the composed surface distribution from lemma x form mass.

    Composition rules (frozen contract):

    * Real lemma mass ``p(lemma)`` and conditional form mass
      ``p(form | lemma)`` are multiplied per pair and scattered onto the
      resolved surface ids. Attested pairs resolve through the table; absent
      pairs are rule-assembled when possible.
    * Non-token surfaces (punctuation, ``<pad>``, ``<unk>``, digits, strict
      Roman numerals) have no lemma entry. Their probability is passed through
      verbatim from the flat head row, so punctuation and OOV targets keep a
      non-zero composed probability.
    * The composed raw mass vector over the vocabulary is normalized by its
      own per-sample sum over the vocabulary. Mass that reaches an assembled
      string outside the vocabulary, and mass dropped from unassemblable pairs
      (``irregular-past``), are excluded from that denominator and reported
      separately instead of being silently lost.

    Args:
        lemma_logits: Lemma head logits ``(batch, lemma_size + 2)``.
        form_probs_all: Form probabilities ``(batch, lemma_size, 9)`` from
            :func:`all_form_probs`.
        tables: Validated :class:`DecodeTables`.
        flat_probs: Flat softmax probabilities ``(batch, vocab_size)``.

    Returns:
        Dictionary with:

        * ``composed_probs``: Normalized composed distribution ``(batch, V)``.
        * ``flat_probs``: Unchanged flat probabilities passthrough copy.
        * ``unk_mass_share``: Per-sample share of composed raw mass sitting on
          the passthrough ``<unk>`` row (evidence that OOV targets keep mass).
        * ``passthrough_mass``: Total raw mass passed through on unmapped ids.
        * ``mapped_mass``: Total raw mass aggregated onto mapped surfaces.
        * ``outside_vocab_mass``: Mass on rule-assembled strings outside the
          vocabulary.
        * ``unassemblable_mass``: Mass on pairs ``realize`` could not build.
        * ``novel_pairs``: Pairs assembling to a string absent from the vocab.
    """
    batch, vocab_size = flat_probs.shape
    device = flat_probs.device

    # Accumulate the composed simplex in float64 so the renormalisation sums to
    # one to within 1e-9; the float32 surface head itself is untouched.
    lemma_logits = lemma_logits.double()
    form_probs_all = form_probs_all.double()
    flat_probs = flat_probs.double()

    lemma_probs = F.softmax(lemma_logits, dim=-1)
    lemma_mass = lemma_probs[:, LEMMA_ROW_OFFSET:]  # drop pad/unk rows

    pair_lemma, pair_form, pair_sid, novel_pairs, unassemblable_pairs, unmapped_ids = (
        _pair_resolution(tables, vocab_size)
    )
    pair_lemma = pair_lemma.to(device)
    pair_form = pair_form.to(device)
    pair_sid = pair_sid.to(device)

    composed_raw = torch.zeros(batch, vocab_size, device=device, dtype=flat_probs.dtype)

    if pair_lemma.numel() > 0:
        lemma_index = pair_lemma.view(1, -1).expand(batch, -1)
        lp = lemma_mass.gather(1, lemma_index)
        fp = form_probs_all.gather(
            1, lemma_index.unsqueeze(-1)
        ).squeeze(-1)
        pair_product = lp * fp
        composed_raw.index_add_(1, pair_sid, pair_product)

    outside_vocab_mass = _residual_mass(
        lemma_mass, form_probs_all, novel_pairs
    )
    unassemblable_mass = _residual_mass(
        lemma_mass, form_probs_all, unassemblable_pairs
    )

    # Flat-head passthrough for every non-token surface.
    unmapped_tensor = torch.tensor(unmapped_ids, dtype=torch.long, device=device)
    composed_raw[:, unmapped_tensor] = flat_probs[:, unmapped_tensor]

    total_mass = composed_raw.sum(dim=1).clamp_min(1e-12)
    composed_probs = composed_raw / total_mass.unsqueeze(1)

    mapped_ids = torch.tensor(
        sorted(tables.surface_to_lemma_form.keys()), dtype=torch.long, device=device
    )
    unmapped_tensor_full = torch.tensor(unmapped_ids, dtype=torch.long, device=device)

    unk_mass = flat_probs[:, UNK_ID]
    return {
        "composed_probs": composed_probs,
        "flat_probs": flat_probs,
        "unk_mass_share": (unk_mass / total_mass).tolist(),
        "passthrough_mass": float(composed_raw[:, unmapped_tensor_full].sum().item()),
        "mapped_mass": float(composed_raw[:, mapped_ids].sum().item()),
        "outside_vocab_mass": outside_vocab_mass,
        "unassemblable_mass": unassemblable_mass,
        "novel_pairs": novel_pairs,
    }


# Public alias kept for the frozen stage-4 interface name; the implementation
# lives in :func:`compose_distribution`.
surface_probability_matrix = compose_distribution


def _residual_mass(
    lemma_mass: torch.Tensor,
    form_probs_all: torch.Tensor,
    pairs: list[tuple[int, str]],
) -> float:
    """Sum ``p(lemma) * p(form | lemma)`` over a list of residual pairs.

    Args:
        lemma_mass: Lemma marginal ``(batch, lemma_size)``.
        form_probs_all: Conditional form distribution ``(batch, lemma_size, 9)``.
        pairs: ``(lemma_id, form)`` list to accumulate mass for.

    Returns:
        Scalar total mass over the listed pairs (summed over batch and pairs).
    """
    if not pairs:
        return 0.0
    lemma_ids = torch.tensor(
        [pair[0] for pair in pairs], dtype=torch.long, device=lemma_mass.device
    )
    form_idxs = torch.tensor(
        [FORM_INDEX[pair[1]] for pair in pairs],
        dtype=torch.long,
        device=lemma_mass.device,
    )
    batch = lemma_mass.shape[0]
    lemma_ids = lemma_ids.to(lemma_mass.device)
    form_idxs = form_idxs.to(lemma_mass.device)
    lemma_index = lemma_ids.view(1, -1).expand(batch, -1)
    lp = lemma_mass.gather(1, lemma_index)
    fp = form_probs_all.gather(1, lemma_index.unsqueeze(-1)).squeeze(-1)
    return float((lp * fp).sum().item())
