"""Stage-3 morphology model definitions: M2 dual-head LM and the M1 control.

This module owns two trainable variants that keep the original next-word task
definition untouched:

* :class:`DualHeadLM` (M2) reuses the frozen basic backbone (token embedding,
  two-layer LSTM, dropout) and adds a lemma head plus a form head on top of the
  same hidden state. The original surface output head is retained so the
  surface prediction stays directly comparable to the Stage-1 basic checkpoint.
* :class:`FamilyRegularizedLM` (M1) keeps the flat surface softmax of the basic
  model; the only extra term is an O(V) L2 pull-together penalty over output
  rows that share a lemma. It is the fallback control: it has no second layer
  and therefore no second-layer failure mode.

ID space contract (frozen by the stage-2 / stage-3 architecture contract):

* Row 0 of the lemma head is ``<pad>``, row 1 is ``<unk>``; real lemma rows
  start at index 2, i.e. lemma ``lemma_id`` lives at row ``lemma_id + 2``.
* The 9 form logits follow :data:`nwlm.morphology.FORM_CLASSES` order exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID, UNK_ID
from .models import DualViewAttentionReadout
from .morphology import FORM_CLASSES
from .utils import load_json

LEMMA_ROW_OFFSET = 2
LEMMA_PAD_ROW = PAD_ID
LEMMA_UNK_ROW = UNK_ID
FORM_INDEX: dict[str, int] = {form: index for index, form in enumerate(FORM_CLASSES)}


def lambda_at_epoch(epoch: int) -> float:
    """Return the form-loss weight ``lambda`` for a 1-based epoch index.

    Schedule (frozen contract M2.6): epochs 1-4 are fixed at 0.1; epochs 5-10
    ramp linearly from 0.1 to 1.0; epoch 11 onward stay at 1.0. The weight must
    never start from 0, otherwise the form head receives no early gradient.

    Args:
        epoch: 1-based epoch number.

    Returns:
        Scheduled lambda weight for that epoch.

    Raises:
        ValueError: If ``epoch`` is not a positive integer (0, negative, or a
            non-integer silently returned would hide a scheduling bug).
    """
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"epoch must be a positive 1-based integer, got {epoch!r}")
    if epoch <= 4:
        return 0.1
    if epoch <= 10:
        return 0.1 + 0.9 * (epoch - 4) / 6.0
    return 1.0


@dataclass(frozen=True)
class MorphTables:
    """In-memory lemma / surface tables derived from the stage-2 JSON files.

    Attributes:
        lemma_size: Number of lemmas in ``lemma_vocab.json``.
        surface_to_lemma_form: Map from surface vocabulary id to
            ``(lemma_id, form)``. Only mapped word surfaces appear here.
        lemma_forms: Map ``lemma_id -> {form: [surface, ...]}`` straight from
            the lemma vocabulary payload.
        lemma_to_surface_ids: Map ``lemma_id -> [surface_id, ...]`` used to
            average baseline output rows when warming up the lemma head.
    """

    lemma_size: int
    surface_to_lemma_form: dict[int, tuple[int, str]]
    lemma_forms: dict[int, dict[str, list[str]]]
    lemma_to_surface_ids: dict[int, list[int]]


def load_morph_tables(data_dir: str | Path) -> MorphTables:
    """Read and validate the stage-2 lemma / form tables from JSON files.

    Args:
        data_dir: Directory containing ``lemma_vocab.json``,
            ``surface_map.json`` and ``form_table.json``.

    Returns:
        Validated :class:`MorphTables` instance.

    Raises:
        FileNotFoundError: If any required JSON file is missing.
        ValueError: If an invariant fails: non-zero unmapped surface count,
            lemma size mismatch, a lemma without a ``base`` form, an unknown
            form literal, or a lemma id that is not contiguous.
    """
    data_dir = Path(data_dir)
    lemma_path = data_dir / "lemma_vocab.json"
    surface_path = data_dir / "surface_map.json"
    form_path = data_dir / "form_table.json"
    for path in (lemma_path, surface_path, form_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing morphology table: {path}")

    lemma_payload = load_json(lemma_path)
    surface_payload = load_json(surface_path)
    form_payload = load_json(form_path)

    lemmas = lemma_payload["lemmas"]
    lemma_size = int(lemma_payload["size"])
    if lemma_size != len(lemmas):
        raise ValueError(
            f"lemma_size={lemma_size} but lemmas list has {len(lemmas)} rows"
        )

    lemma_ids_seen: set[int] = set()
    lemma_forms: dict[int, dict[str, list[str]]] = {}
    for row in lemmas:
        lemma_id = int(row["lemma_id"])
        lemma_ids_seen.add(lemma_id)
        forms = row["forms"]
        if "base" not in forms:
            raise ValueError(f"lemma {row['lemma']} (id={lemma_id}) has no base form")
        for form in forms:
            if form not in FORM_CLASSES:
                raise ValueError(
                    f"lemma {row['lemma']} uses unknown form literal {form!r}"
                )
        lemma_forms[lemma_id] = dict(forms)

    expected_ids = set(range(lemma_size))
    if lemma_ids_seen != expected_ids:
        missing = sorted(expected_ids - lemma_ids_seen)
        raise ValueError(f"lemma ids are not contiguous; missing={missing[:5]}")

    coverage = surface_payload["coverage"]
    if int(coverage["unmapped"]) != 0:
        raise ValueError(
            f"surface mapping has {coverage['unmapped']} unmapped word surfaces"
        )

    surface_to_lemma_form: dict[int, tuple[int, str]] = {}
    for entry in surface_payload["entries"]:
        surface_id = int(entry["surface_id"])
        lemma_id = int(entry["lemma_id"])
        form = entry["form"]
        if form not in FORM_CLASSES:
            raise ValueError(f"surface {entry['surface']!r} unknown form {form!r}")
        surface_to_lemma_form[surface_id] = (lemma_id, form)

    for row in form_payload:
        if row["form"] not in FORM_CLASSES:
            raise ValueError(
                f"form_table row lemma={row['lemma_id']} unknown form {row['form']!r}"
            )

    lemma_to_surface_ids: dict[int, list[int]] = {
        lemma_id: [] for lemma_id in range(lemma_size)
    }
    for surface_id, (lemma_id, _form) in surface_to_lemma_form.items():
        lemma_to_surface_ids[lemma_id].append(surface_id)
    for lemma_id in lemma_to_surface_ids:
        lemma_to_surface_ids[lemma_id].sort()

    return MorphTables(
        lemma_size=lemma_size,
        surface_to_lemma_form=surface_to_lemma_form,
        lemma_forms=lemma_forms,
        lemma_to_surface_ids=lemma_to_surface_ids,
    )


class DualHeadLM(nn.Module):
    """M2 model: basic backbone + lemma head + form head, surface head retained.

    The backbone is the plain Stage-1 basic LSTM (no attention, no copy gate),
    so it remains comparable to the ``2026-11-24-four-variant`` basic checkpoint.

    Outputs of :meth:`forward`:

    * ``surface_logits``: flat vocabulary logits from the retained surface head.
    * ``lemma_logits``: logits over ``lemma_size + 2`` rows (pad / unk / lemmas).
    * ``form_logits``: 9-class form logits, order matching
      :data:`FORM_CLASSES`.
    """

    def __init__(self, vocab_size: int, lemma_size: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        if cfg.morph_readout not in {"flat", "attn"}:
            raise ValueError(
                f"Unknown morph_readout {cfg.morph_readout!r}; expected 'flat' or 'attn'."
            )
        self.embedding = nn.Embedding(
            vocab_size, cfg.embed_dim, padding_idx=PAD_ID
        )
        self.lstm = nn.LSTM(
            cfg.embed_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        # Optional dual-view attention readout. It is constructed only for the
        # ``attn`` readout; the default ``flat`` path leaves no extra
        # parameters and no extra state-dict keys, so existing M2 checkpoints
        # keep their weight names, parameter count and numeric behaviour.
        self.readout = (
            DualViewAttentionReadout(
                cfg.embed_dim,
                cfg.hidden_dim,
                cfg.attention_heads,
                cfg.dropout,
                cfg.attention_view,
            )
            if cfg.morph_readout == "attn"
            else None
        )
        # Retained flat surface head, carried over from the baseline checkpoint.
        self.output = nn.Linear(cfg.hidden_dim, vocab_size)
        self.lemma_head = nn.Linear(
            cfg.hidden_dim, lemma_size + LEMMA_ROW_OFFSET
        )
        self.lemma_embedding = nn.Embedding(lemma_size, 64)
        self.form_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim + 64, 128),
            nn.ReLU(),
            nn.Linear(128, len(FORM_CLASSES)),
        )

    def encode_parts(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return embeddings, full LSTM state sequence and last-step state.

        Args:
            context: Long tensor of shape ``(batch, context_len)``.

        Returns:
            Tuple ``(token_embeddings, lstm_states, final_state)`` where
            ``final_state`` is the last-step hidden state.
        """
        token_embeddings = self.embedding(context)
        lstm_states, _ = self.lstm(token_embeddings)
        final_state = lstm_states[:, -1, :]
        return token_embeddings, lstm_states, final_state

    def encode(self, context: torch.Tensor) -> torch.Tensor:
        """Return the last-step LSTM hidden state (backward-compatible path).

        This intentionally bypasses the optional attention readout; callers
        that feed head inputs should use :meth:`readout_hidden` instead.

        Args:
            context: Long tensor of shape ``(batch, context_len)``.

        Returns:
            Hidden tensor of shape ``(batch, hidden_dim)``.
        """
        _, _, final_state = self.encode_parts(context)
        return final_state

    def readout_hidden(self, context: torch.Tensor) -> torch.Tensor:
        """Hidden state consumed by the surface / lemma / form heads.

        With ``morph_readout="flat"`` this is exactly the last-step LSTM state;
        with ``"attn"`` it is the dual-view attention readout fused onto that
        state.

        Args:
            context: Long tensor of shape ``(batch, context_len)``.

        Returns:
            Hidden tensor of shape ``(batch, hidden_dim)``.
        """
        token_embeddings, lstm_states, final_state = self.encode_parts(context)
        if self.readout is None:
            return final_state
        readout, _aux = self.readout(
            token_embeddings, lstm_states, final_state, context
        )
        return readout

    def form_logits_for_lemma(
        self, hidden: torch.Tensor, lemma_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute form logits from hidden states and a lemma embedding lookup.

        Args:
            hidden: Hidden tensor ``(batch, hidden_dim)``.
            lemma_ids: Lemma ids used to look up ``E_lemma``; teacher-forced
                lemma ids at training time, predicted lemma ids at inference.

        Returns:
            Form logits tensor ``(batch, len(FORM_CLASSES))``.
        """
        form_input = torch.cat([hidden, self.lemma_embedding(lemma_ids)], dim=-1)
        return self.form_head(form_input)

    def forward(
        self,
        context: torch.Tensor,
        lemma_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the dual-head forward pass.

        Args:
            context: Long tensor ``(batch, context_len)``.
            lemma_ids: Optional teacher-forced lemma ids ``(batch,)``. When
                ``None``, the form head consumes the predicted lemma embedding
                (argmax of the lemma head), which is the inference path.

        Returns:
            Tuple ``(surface_logits, lemma_logits, form_logits)``.
        """
        hidden = self.readout_hidden(context)
        hidden = self.dropout(hidden)
        surface_logits = self.output(hidden)
        lemma_logits = self.lemma_head(hidden)
        if lemma_ids is None:
            # Inference path: argmax over lemma rows first converts the row
            # index back to a lemma id before the E_lemma lookup.
            lemma_ids = (lemma_logits.argmax(dim=-1) - LEMMA_ROW_OFFSET).clamp(min=0)
        form_logits = self.form_logits_for_lemma(hidden, lemma_ids)
        return surface_logits, lemma_logits, form_logits


class FamilyRegularizedLM(nn.Module):
    """M1 control: flat basic softmax plus an O(V) word-family L2 penalty.

    The model itself keeps the single flat surface output head; the family
    regularisation term (:meth:`family_penalty`) pulls the output rows of
    surfaces sharing a lemma toward their group mean. It never constructs a
    V x V matrix; the penalty uses grouped sums over the ``V x hidden`` weight.
    """

    def __init__(
        self,
        vocab_size: int,
        cfg: Config,
        family_groups: list[list[int]],
    ):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(
            vocab_size, cfg.embed_dim, padding_idx=PAD_ID
        )
        self.lstm = nn.LSTM(
            cfg.embed_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.output = nn.Linear(cfg.hidden_dim, vocab_size)
        self.family_groups = family_groups

    def encode(self, context: torch.Tensor) -> torch.Tensor:
        """Return the last-step LSTM hidden state for a batch of contexts."""
        token_embeddings = self.embedding(context)
        lstm_states, _ = self.lstm(token_embeddings)
        return lstm_states[:, -1, :]

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Return flat log-softmax surface log probabilities."""
        hidden = self.encode(context)
        hidden = self.dropout(hidden)
        logits = self.output(hidden)
        return F.log_softmax(logits, dim=-1)

    def family_penalty(self) -> torch.Tensor:
        """Mean within-group variance of output rows grouped by lemma.

        For every lemma group with at least two member surfaces, the squared
        L2 distance of each member row to the group mean is averaged inside
        the group; the reported penalty is the mean of those per-group
        variances over multi-member groups. Singleton groups contribute zero.

        Returns:
            Scalar penalty tensor. It is exactly zero when no group has two or
            more members; gradients flow through the grouped member rows.
        """
        weight = self.output.weight
        member_ids: list[int] = []
        group_ids: list[int] = []
        for group_index, members in enumerate(self.family_groups):
            if len(members) >= 2:
                member_ids.extend(members)
                group_ids.extend([group_index] * len(members))

        if not member_ids:
            return torch.zeros((), device=weight.device, dtype=weight.dtype)

        member_tensor = torch.tensor(member_ids, device=weight.device)
        group_tensor = torch.tensor(group_ids, device=weight.device)
        group_count = len(self.family_groups)

        group_sum = torch.zeros(
            group_count, weight.size(1), device=weight.device, dtype=weight.dtype
        )
        counts = torch.zeros(group_count, device=weight.device, dtype=weight.dtype)
        group_sum.index_add_(0, group_tensor, weight[member_tensor])
        counts.index_add_(
            0, group_tensor, torch.ones_like(member_tensor, dtype=weight.dtype)
        )
        group_mean = group_sum / counts.unsqueeze(1)

        member_mean = group_mean[group_tensor]
        deviation = weight[member_tensor] - member_mean
        member_sq = (deviation * deviation).sum(dim=1)

        group_var = torch.zeros(group_count, device=weight.device, dtype=weight.dtype)
        group_var.index_add_(0, group_tensor, member_sq)
        group_var = group_var / counts.clamp_min(1.0)
        active = (counts >= 2).to(dtype=weight.dtype)
        return (group_var * active).sum() / active.sum().clamp_min(1.0)


def warm_start_from_basic(
    model: DualHeadLM,
    ckpt_path: str | Path,
    tables: MorphTables,
    seed: int = 42,
) -> dict:
    """Copy backbone and surface head weights from the basic checkpoint into M2.

    Loading is ``strict=False`` by design: the new lemma head, lemma embedding
    and form head do not exist in the baseline checkpoint, while every baseline
    backbone / surface row should transfer. Loaded, missing and unexpected keys
    are all recorded explicitly; nothing is dropped silently.

    Lemma-head initialisation (contract M2.7): for each lemma, the baseline
    surface output rows of every mapped surface under that lemma are averaged
    and written to lemma row ``lemma_id + 2``. The two special rows copy the
    baseline pad and unk surface rows directly.

    Fallback strategy for lemmas with no mapped surface (their base surface is
    rule-generated and never appeared in the stage-1 vocabulary): such a lemma
    row is initialised to the global mean of all baseline surface output rows
    (and the global mean bias), instead of a random vector; the lemma ids
    receiving this fallback are returned in ``fallback_lemmas`` and counted in
    ``fallback_used``.

    The lemma embedding table and the form head are freshly initialised from a
    dedicated :class:`torch.Generator` seeded by ``seed``; they never inherit
    baseline weights.

    Args:
        model: The M2 model to populate in place.
        ckpt_path: Path to the baseline ``basic.pt`` checkpoint (read-only).
        tables: Validated stage-2 tables.
        seed: Seed for the deterministic fresh init of the new heads.

    Returns:
        Provenance dictionary with ``source``, ``loaded_keys``,
        ``missing_keys``, ``unexpected_keys``, ``lemma_rows_initialized``,
        ``fallback_used`` and ``fallback_lemmas``.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    basic_state = checkpoint["model_state_dict"]
    model_state = model.state_dict()

    loaded_keys: list[str] = []
    unexpected_keys: list[str] = []
    for key, tensor in basic_state.items():
        if key in model_state and model_state[key].shape == tensor.shape:
            with torch.no_grad():
                model_state[key].copy_(tensor)
            loaded_keys.append(key)
        else:
            unexpected_keys.append(key)
    missing_keys = [key for key in model_state if key not in basic_state]

    basic_weight = basic_state["output.weight"]
    basic_bias = basic_state["output.bias"]
    global_row = basic_weight.mean(dim=0)
    global_bias = basic_bias.mean(dim=0)

    fallback_lemmas: list[int] = []
    for lemma_id, surface_ids in tables.lemma_to_surface_ids.items():
        row = lemma_id + LEMMA_ROW_OFFSET
        if surface_ids:
            row_weight = basic_weight[surface_ids].mean(dim=0)
            row_bias = basic_bias[surface_ids].mean(dim=0)
        else:
            row_weight = global_row
            row_bias = global_bias
            fallback_lemmas.append(lemma_id)
        with torch.no_grad():
            model.lemma_head.weight[row].copy_(row_weight)
            model.lemma_head.bias[row].copy_(row_bias)

    with torch.no_grad():
        model.lemma_head.weight[LEMMA_PAD_ROW].copy_(basic_weight[PAD_ID])
        model.lemma_head.bias[LEMMA_PAD_ROW].copy_(basic_bias[PAD_ID])
        model.lemma_head.weight[LEMMA_UNK_ROW].copy_(basic_weight[UNK_ID])
        model.lemma_head.bias[LEMMA_UNK_ROW].copy_(basic_bias[UNK_ID])

    # Fresh deterministic init for the new heads. Re-seeding the global RNG
    # here keeps the init reproducible; the training loop re-seeds itself in
    # the CLI before the first optimizer step.
    torch.manual_seed(seed)
    nn.init.normal_(model.lemma_embedding.weight, mean=0.0, std=0.1)
    for layer in model.form_head:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(layer.weight, a=5 ** 0.5)
            nn.init.zeros_(layer.bias)

    return {
        "source": str(ckpt_path),
        "loaded_keys": loaded_keys,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "lemma_rows_initialized": tables.lemma_size,
        "fallback_used": len(fallback_lemmas),
        "fallback_lemmas": fallback_lemmas,
    }
