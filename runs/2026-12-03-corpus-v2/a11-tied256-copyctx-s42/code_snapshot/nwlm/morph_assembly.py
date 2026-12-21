"""P1 offline redecode: logit-add single-softmax assembly with a POS-conditioned closure.

This module is inference-only. It never retrains, never touches the GPU state
and never modifies the legacy multiply-assembly path in
:mod:`nwlm.morph_decode`. The legacy :func:`nwlm.morph_decode.compose_distribution`
is kept intact so old and new paths can be scored on the same windows.

Two ideas replace the old post-hoc probability product:

* **Logit addition.** A ``(lemma, form)`` pair scores ``z_lemma + h_form`` in
  logit space instead of ``p(lemma) * p(form | lemma)``.
* **One softmax over the composable closure.** The allowed surfaces form a
  static closure per lemma; a single softmax runs over that closure, so the
  closure mass sums to one by construction. Mass that falls outside the closure
  is reported explicitly rather than silently dropped.

POS source note (recorded for the P1 report): the stage-2 tables carry no POS
tag and the corpus pipeline has no tagger. The only per-lemma evidence available
in-repo is the set of forms attested for that lemma in the training slice. The
POS proxy below is therefore inferred from attested forms; its limitations are
documented in the report and in :data:`PROXY_LIMITATIONS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .data import PAD_ID, UNK_ID
from .morph_decode import FORM_INDEX, DecodedCandidate, DecodeTables
from .morphology import FORM_CLASSES, realize

# --- POS proxy rules ---------------------------------------------------------

# Attested forms that evidence each POS class.
VERB_EVIDENCE = frozenset({"ed", "ing", "irregular-past"})
ADJ_EVIDENCE = frozenset({"er", "est", "ly"})
NOUN_EVIDENCE = frozenset({"'s"})

# Rule-inventable forms per proxy class. Observed (attested) pairs are always
# admitted regardless of the proxy; the proxy only guards rule invention.
VERB_RULE_FORMS = frozenset({"s", "ed", "ing"})
ADJ_RULE_FORMS = frozenset({"ly", "er", "est"})
NOUN_RULE_FORMS = frozenset({"'s"})

PROXY_LIMITATIONS = (
    "No POS tag exists in the stage-2 tables or in the corpus pipeline. The "
    "proxy classifies a lemma from the forms attested for it in training: "
    "ed/ing/irregular-past -> verb, er/est/ly -> adjective, 's -> noun. "
    "Homographs that share one frozen lemma sense are split neither here nor "
    "in the legacy table; a lemma matching several evidence sets is labelled "
    "mixed and receives the union of their rule forms. Attested pairs are "
    "always kept, so observed usage is never filtered out; the proxy only "
    "blocks rule-assembled inventions. Plural -s on nouns is not admitted by "
    "the noun rule set, and comparative er/est remain adjective-only."
)


def proxy_pos(attested_forms: set[str]) -> str:
    """Infer a coarse POS label from the lemma's attested form set.

    Args:
        attested_forms: Forms observed for the lemma in the stage-2 table.

    Returns:
        One of ``"verb"``, ``"adjective"``, ``"noun"``, ``"mixed"``,
        ``"other"``. ``other`` means no inflectional evidence: the lemma keeps
        its base form only.
    """
    verb = bool(attested_forms & VERB_EVIDENCE)
    adj = bool(attested_forms & ADJ_EVIDENCE)
    noun = bool(attested_forms & NOUN_EVIDENCE)
    if not (verb or adj or noun):
        return "other"
    if verb and adj and noun:
        return "mixed"
    if verb and adj:
        return "mixed"
    if verb and noun:
        return "mixed"
    if adj and noun:
        return "mixed"
    if verb:
        return "verb"
    if adj:
        return "adjective"
    return "noun"


def _allowed_rule_forms(proxy: str) -> frozenset[str]:
    """Return the rule-inventable form set for a proxy class."""
    allowed: set[str] = set()
    if proxy in {"verb", "mixed"}:
        allowed |= VERB_RULE_FORMS
    if proxy in {"adjective", "mixed"}:
        allowed |= ADJ_RULE_FORMS
    if proxy in {"noun", "mixed"}:
        allowed |= NOUN_RULE_FORMS
    return frozenset(allowed)


@dataclass(frozen=True)
class ClosureResolution:
    """Static POS-conditioned closure resolved once per checkpoint.

    Attributes:
        pair_lemma: Lemma id for every closure pair.
        pair_form: Form index for every closure pair.
        pair_sid: Vocabulary surface id for every closure pair.
        pair_assembled: True when the surface was rule-invented rather than
            looked up in the attested table.
        pair_proxy: Proxy label of the source lemma.
        closure_sids: Unique vocabulary ids reachable through the closure.
        proxy_by_lemma: Proxy label per lemma id.
        proxy_counts: Tally of proxy labels across lemmas.
        pos_blocked: ``(lemma_id, form)`` pairs excluded because the proxy
            does not allow rule invention for that form.
        novel_outside_vocab: Assembled strings that never entered the vocabulary.
        unassemblable: Pairs ``realize`` could not build (irregular-past).
        closed_illegal_pairs: Rule-invented closed pairs whose form violates
            the proxy rule set. This must be empty by construction.
    """

    pair_lemma: torch.Tensor
    pair_form: torch.Tensor
    pair_sid: torch.Tensor
    pair_assembled: list[bool]
    pair_proxy: list[str]
    closure_sids: torch.Tensor
    proxy_by_lemma: list[str]
    proxy_counts: dict[str, int]
    pos_blocked: list[tuple[int, str]]
    novel_outside_vocab: list[tuple[int, str]]
    unassemblable: list[tuple[int, str]]
    closed_illegal_pairs: list[tuple[int, str]]


def resolve_closure(tables: DecodeTables) -> ClosureResolution:
    """Resolve the POS-conditioned composable closure for all lemmas.

    Args:
        tables: Validated decode tables.

    Returns:
        Populated :class:`ClosureResolution`.
    """
    proxy_by_lemma: list[str] = []
    proxy_counts: dict[str, int] = {}
    pair_lemma: list[int] = []
    pair_form: list[int] = []
    pair_sid: list[int] = []
    pair_assembled: list[bool] = []
    pair_proxy: list[str] = []
    pos_blocked: list[tuple[int, str]] = []
    novel_outside_vocab: list[tuple[int, str]] = []
    unassemblable: list[tuple[int, str]] = []

    for lemma_id in range(tables.lemma_size):
        lemma_str = tables.lemma_strings[lemma_id]
        attested_map = tables.lemma_forms.get(lemma_id, {})
        attested_forms = set(attested_map.keys())
        proxy = proxy_pos(attested_forms)
        proxy_by_lemma.append(proxy)
        proxy_counts[proxy] = proxy_counts.get(proxy, 0) + 1
        allowed = _allowed_rule_forms(proxy)

        for form in FORM_CLASSES:
            attested = attested_map.get(form)
            if attested:
                # Observed usage: admitted even when the proxy would not allow
                # inventing this form.
                for surface in attested:
                    sid = tables.surface_by_string.get(surface)
                    if sid is not None:
                        pair_lemma.append(lemma_id)
                        pair_form.append(FORM_INDEX[form])
                        pair_sid.append(sid)
                        pair_assembled.append(False)
                        pair_proxy.append(proxy)
                continue

            realized = realize(lemma_str, form)
            if realized is None:
                unassemblable.append((lemma_id, form))
                continue

            if form not in allowed:
                pos_blocked.append((lemma_id, form))
                continue

            sid = tables.surface_by_string.get(realized)
            if sid is None:
                novel_outside_vocab.append((lemma_id, form))
                continue

            pair_lemma.append(lemma_id)
            pair_form.append(FORM_INDEX[form])
            pair_sid.append(sid)
            pair_assembled.append(True)
            pair_proxy.append(proxy)

    closure_sids = sorted(set(pair_sid))
    return ClosureResolution(
        pair_lemma=torch.tensor(pair_lemma, dtype=torch.long),
        pair_form=torch.tensor(pair_form, dtype=torch.long),
        pair_sid=torch.tensor(pair_sid, dtype=torch.long),
        pair_assembled=pair_assembled,
        pair_proxy=pair_proxy,
        closure_sids=torch.tensor(closure_sids, dtype=torch.long),
        proxy_by_lemma=proxy_by_lemma,
        proxy_counts=proxy_counts,
        pos_blocked=pos_blocked,
        novel_outside_vocab=novel_outside_vocab,
        unassemblable=unassemblable,
        closed_illegal_pairs=[],
    )


def all_form_logits(model: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Form logits over every lemma, batched like :func:`all_form_probs`.

    Args:
        model: M2 dual-head model exposing ``form_head`` and
            ``lemma_embedding``.
        hidden: Hidden tensor ``(batch, hidden_dim)``.

    Returns:
        Form logits tensor ``(batch, lemma_size, len(FORM_CLASSES))``.
    """
    head0 = model.form_head[0]
    head2 = model.form_head[2]
    hidden_dim = hidden.shape[1]
    weight0 = head0.weight
    hidden_block = weight0[:, :hidden_dim]
    embed_block = weight0[:, hidden_dim:]

    h_proj = hidden @ hidden_block.T + head0.bias
    e_proj = model.lemma_embedding.weight @ embed_block.T
    pre = torch.relu(h_proj[:, None, :] + e_proj[None, :, :])
    logits = pre @ head2.weight.T + head2.bias
    return logits


def compose_distribution_logit_add(
    lemma_logits: torch.Tensor,
    form_logits_all: torch.Tensor,
    closure: ClosureResolution,
    flat_probs: torch.Tensor,
    unmapped_ids: list[int],
) -> dict[str, Any]:
    """Logit-add assembly with one softmax over the POS-conditioned closure.

    Args:
        lemma_logits: Lemma head logits ``(batch, lemma_size + 2)``.
        form_logits_all: Form logits ``(batch, lemma_size, 9)``.
        closure: Static closure from :func:`resolve_closure`.
        flat_probs: Flat softmax probabilities ``(batch, vocab_size)``.
        unmapped_ids: Vocabulary ids with no lemma mapping (punctuation,
            special tokens, digits, Roman numerals); their flat mass is
            passed through unchanged, matching the legacy wrapper.

    Returns:
        Dictionary with ``composed_probs``, ``flat_probs`` and diagnostics:
        closure raw share, passthrough raw mass, outside-closure mass in the
        legacy product space, and closure-size statistics.
    """
    batch, vocab_size = flat_probs.shape
    device = flat_probs.device

    lemma_logits = lemma_logits.double()
    form_logits_all = form_logits_all.double()
    flat_probs = flat_probs.double()

    lemma_probs = F.softmax(lemma_logits, dim=-1)
    lemma_mass = lemma_probs[:, 2:]
    form_probs_all = F.softmax(form_logits_all, dim=-1)

    pair_lemma = closure.pair_lemma.to(device)
    pair_form = closure.pair_form.to(device)
    pair_sid = closure.pair_sid.to(device)

    # Pair logit = lemma logit + form logit. A surface reached by several
    # pairs keeps the strongest logit, matching the legacy best-score upsert.
    closure_logits = torch.full(
        (batch, vocab_size), -torch.inf, device=device, dtype=flat_probs.dtype
    )
    if pair_lemma.numel() > 0:
        lemma_index = pair_lemma.view(1, -1).expand(batch, -1)
        z = lemma_logits[:, 2:].gather(1, lemma_index)
        h = form_logits_all.gather(1, lemma_index.unsqueeze(-1)).squeeze(-1)
        pair_score = z + h
        closure_logits = closure_logits.scatter_reduce(
            1, pair_sid.view(1, -1).expand(batch, -1), pair_score, reduce="amax"
        )

    closure_ids = closure.closure_sids.to(device)
    closure_row = closure_logits[:, closure_ids]
    closure_lse = torch.logsumexp(closure_row, dim=1, keepdim=True)
    closure_probs = torch.exp(closure_row - closure_lse)

    # Assemble the full-vocab scored vector: closure softmax on mapped rows,
    # flat passthrough on unmapped rows, zero elsewhere, then one renorm over
    # the vocabulary exactly like the legacy wrapper.
    composed_raw = torch.zeros(batch, vocab_size, device=device, dtype=flat_probs.dtype)
    composed_raw[:, closure_ids] = closure_probs
    unmapped_tensor = torch.tensor(unmapped_ids, dtype=torch.long, device=device)
    composed_raw[:, unmapped_tensor] = flat_probs[:, unmapped_tensor]

    total_mass = composed_raw.sum(dim=1).clamp_min(1e-12)
    composed_probs = composed_raw / total_mass.unsqueeze(1)

    closure_raw = composed_raw[:, closure_ids].sum(dim=1)
    passthrough_raw = composed_raw[:, unmapped_tensor].sum().item()

    # Outside-closure mass, reported in the legacy product space for diagnosis.
    lemma_special_mass = float(lemma_probs[:, :2].sum().item())
    outside_pair_mass = _excluded_pair_mass(
        lemma_mass, form_probs_all, closure.pos_blocked,
        closure.novel_outside_vocab, closure.unassemblable,
    )

    return {
        "composed_probs": composed_probs,
        "flat_probs": flat_probs,
        "closure_raw_share": (closure_raw / total_mass).tolist(),
        "passthrough_mass": passthrough_raw,
        "closure_size": int(closure_ids.numel()),
        "outside_closure_mass": {
            "lemma_special_rows": lemma_special_mass,
            "excluded_pairs_product": outside_pair_mass,
        },
        "closed_illegal_pairs": closure.closed_illegal_pairs,
    }


def _excluded_pair_mass(
    lemma_mass: torch.Tensor,
    form_probs_all: torch.Tensor,
    *pair_lists: list[tuple[int, str]],
) -> float:
    """Sum ``p(lemma) * p(form | lemma)`` over excluded pair groups."""
    total = 0.0
    for pairs in pair_lists:
        if not pairs:
            continue
        lemma_ids = torch.tensor(
            [p[0] for p in pairs], dtype=torch.long, device=lemma_mass.device
        )
        form_idxs = torch.tensor(
            [FORM_INDEX[p[1]] for p in pairs],
            dtype=torch.long,
            device=lemma_mass.device,
        )
        batch = lemma_mass.shape[0]
        lemma_index = lemma_ids.view(1, -1).expand(batch, -1)
        lp = lemma_mass.gather(1, lemma_index)
        fp = form_probs_all.gather(1, lemma_index.unsqueeze(-1)).squeeze(-1)
        total += float((lp * fp).sum().item())
    return total


@torch.no_grad()
def decode_step_new(
    model: torch.nn.Module,
    tables: DecodeTables,
    closure: ClosureResolution,
    context_ids: torch.Tensor,
    top_lemmas: int = 20,
    top_k: int = 5,
) -> list[DecodedCandidate]:
    """Top-k decode over the new POS-conditioned closure.

    Mirrors :func:`nwlm.morph_decode.decode_step` but scores pairs by
    ``lemma logit + form logit`` and only admits closure pairs.

    Args:
        model: M2 dual-head model.
        tables: Validated decode tables.
        closure: Static closure.
        context_ids: Context ids, 1-D or 2-D tensor.
        top_lemmas: Number of retained lemma rows.
        top_k: Number of candidates to return.

    Returns:
        List of up to ``top_k`` :class:`DecodedCandidate`, score descending.
    """
    from .morph_decode import encode

    hidden = encode(model, context_ids)
    lemma_logits = model.lemma_head(hidden)
    lemma_probs = F.softmax(lemma_logits, dim=-1)
    real_probs = lemma_probs[:, 2:]
    lemma_top = torch.topk(real_probs, k=min(top_lemmas, real_probs.numel()))

    allowed_by_lemma = {
        lemma_id: _allowed_rule_forms(proxy)
        for lemma_id, proxy in enumerate(closure.proxy_by_lemma)
    }

    candidates: dict[str, DecodedCandidate] = {}
    lemma_indices = lemma_top.indices.squeeze(0).tolist()
    lemma_values = lemma_top.values.squeeze(0).tolist()

    for lemma_id, lemma_prob_value in zip(lemma_indices, lemma_values):
        lemma_str = tables.lemma_strings[lemma_id]
        lemma_tensor = torch.tensor([lemma_id], dtype=torch.long, device=hidden.device)
        form_logits = model.form_logits_for_lemma(hidden, lemma_tensor)[0]
        form_top = torch.topk(form_logits, k=min(len(FORM_CLASSES), form_logits.numel()))
        form_indices = form_top.indices.squeeze(0).tolist()
        form_values = form_top.values.squeeze(0).tolist()
        allowed = allowed_by_lemma[lemma_id]

        for form_offset, form_logit_value in zip(form_indices, form_values):
            form = FORM_CLASSES[form_offset]
            attested = tables.lemma_forms.get(lemma_id, {}).get(form)
            if attested:
                for surface in attested:
                    sid = tables.surface_by_string.get(surface)
                    score = float(lemma_logits[0, lemma_id + 2].item() + form_logit_value)
                    candidate = DecodedCandidate(
                        surface=surface,
                        lemma=lemma_str,
                        form=form,
                        score=score,
                        lemma_prob=float(lemma_prob_value),
                        form_prob=float(F.softmax(form_logits, dim=-1)[form_offset].item()),
                        assembled=False,
                        surface_id=sid,
                    )
                    _upsert(candidates, candidate)
                continue

            if form not in allowed:
                continue
            assembled_surface = realize(lemma_str, form)
            if assembled_surface is None:
                continue
            sid = tables.surface_by_string.get(assembled_surface)
            score = float(lemma_logits[0, lemma_id + 2].item() + form_logit_value)
            candidate = DecodedCandidate(
                surface=assembled_surface,
                lemma=lemma_str,
                form=form,
                score=score,
                lemma_prob=float(lemma_prob_value),
                form_prob=float(F.softmax(form_logits, dim=-1)[form_offset].item()),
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
