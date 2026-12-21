"""Neural next-word models: LSTM baseline, dual-view attention and copy head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID, UNK_ID
from .errors import ConfigError


def sinusoidal_table(length: int, dim: int) -> torch.Tensor:
    """Fixed sinusoidal positions, shape ``[length, dim]``.

    Standard transformer frequencies. Registered as a non-persistent buffer by
    the caller, so it never enters a checkpoint and cannot drift between runs.
    """
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    inverse = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim)
    table[:, 0::2] = torch.sin(positions * inverse)
    table[:, 1::2] = torch.cos(positions * inverse[: table[:, 1::2].shape[1]])
    return table


def manual_multi_head(
    module: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    log_tau: torch.Tensor | None = None,
    key_positions: torch.Tensor | None = None,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-head attention that exposes the score matrix.

    ``nn.MultiheadAttention`` hides the pre-softmax scores, so a temperature or a
    key-side positional term cannot be injected through it. This path reuses the
    module's own ``in_proj`` and ``out_proj`` weights, so the parameter layout - and
    therefore every existing checkpoint - is untouched. With ``log_tau = None`` and
    ``key_positions = None`` it reproduces the native call up to dropout placement.

    Returns the projected output ``[B, 1, D]`` and the head-averaged weights ``[B, T]``.
    """
    embed_dim = module.embed_dim
    heads = module.num_heads
    head_dim = embed_dim // heads
    weight = module.in_proj_weight
    bias = module.in_proj_bias

    query_proj = F.linear(query, weight[:embed_dim], bias[:embed_dim])
    key_proj = F.linear(key, weight[embed_dim : 2 * embed_dim], bias[embed_dim : 2 * embed_dim])
    value_proj = F.linear(value, weight[2 * embed_dim :], bias[2 * embed_dim :])

    batch, length = key.shape[0], key.shape[1]
    if key_positions is not None:
        key_proj = key_proj + key_positions[:length].unsqueeze(0)
    query_proj = query_proj.reshape(batch, -1, heads, head_dim).transpose(1, 2)
    key_proj = key_proj.reshape(batch, length, heads, head_dim).transpose(1, 2)
    value_proj = value_proj.reshape(batch, length, heads, head_dim).transpose(1, 2)

    scores = torch.matmul(query_proj, key_proj.transpose(-2, -1)) / math.sqrt(head_dim)
    if log_tau is not None:
        scores = scores * torch.exp(log_tau).view(1, heads, 1, 1)
    if key_padding_mask is not None:
        scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e9)

    weights = F.softmax(scores, dim=-1)
    weights = F.dropout(weights, p=dropout, training=module.training)
    attended = torch.matmul(weights, value_proj)
    attended = attended.transpose(1, 2).reshape(batch, -1, embed_dim)
    output = module.out_proj(attended)
    return output, weights.mean(dim=1)


class WeightDrop(nn.Module):
    """DropConnect wrapper around an RNN's recurrent ``weight_hh_l*`` matrices.

    The raw recurrent weights stay owned by the wrapped module; on every forward
    pass a fresh dropout mask is drawn and held fixed for that whole batch. The
    cell itself is not modified (AWD-LSTM style weight drop).
    """

    def __init__(self, module: nn.Module, hh_names: list[str], dropout: float):
        super().__init__()
        self.module = module
        self.hh_names = list(hh_names)
        self.dropout = dropout

    def _current_weights(self) -> list[torch.Tensor]:
        if self.training and self.dropout > 0.0:
            return [
                F.dropout(getattr(self.module, name), p=self.dropout, training=True)
                for name in self.hh_names
            ]
        return [getattr(self.module, name) for name in self.hh_names]

    def forward(self, *args, **kwargs) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        raw = [getattr(self.module, name) for name in self.hh_names]
        dropped = self._current_weights()
        # Write straight into the parameter dict: nn.RNN.__setattr__ rejects a
        # plain Tensor in a parameter slot, but the cell math is untouched and
        # autograd still flows back to the raw registered weight through the
        # dropout op. The raw leaf parameter is restored immediately after the
        # RNN forward so `parameters()` never sees a non-leaf Tensor; the
        # dropped tensor stays alive through the saved autograd graph.
        for name, weight in zip(self.hh_names, dropped, strict=True):
            self.module._parameters[name] = weight
        try:
            return self.module(*args, **kwargs)
        finally:
            for name, original in zip(self.hh_names, raw, strict=True):
                self.module._parameters[name] = original


class DualViewAttentionReadout(nn.Module):
    """Attend to lexical embeddings and contextual LSTM states, then gate them."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        view: str = "both",
        context_len: int = 32,
        temperature: bool = False,
        pos_encoding: bool = False,
    ):
        super().__init__()
        if view not in {"both", "lexical", "contextual"}:
            raise ConfigError(
                f"Unknown attention view: {view!r}. Expected one of "
                "{'both', 'lexical', 'contextual'}. Actual: rejected view. "
                "Next step: set attention_view to a listed value in the config."
            )
        self.view = view
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout

        # Two repairs from the readout diagnosis, each behind its own switch so the
        # probe can attribute the effect: a per-head temperature sharpens the
        # softmax, a fixed sinusoidal term gives the keys a sense of distance.
        self.temperature = temperature
        self.pos_encoding = pos_encoding
        if temperature:
            self.head_log_tau = nn.Parameter(torch.zeros(num_heads))
        else:
            self.register_parameter("head_log_tau", None)
        if pos_encoding:
            self.register_buffer(
                "pos_lexical", sinusoidal_table(context_len, embed_dim), persistent=False
            )
            self.register_buffer(
                "pos_contextual", sinusoidal_table(context_len, hidden_dim), persistent=False
            )
        else:
            self.register_buffer("pos_lexical", None, persistent=False)
            self.register_buffer("pos_contextual", None, persistent=False)

        self.lexical_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.contextual_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.lexical_query = nn.Linear(hidden_dim, embed_dim)
        self.contextual_query = nn.Linear(hidden_dim, hidden_dim)
        self.lexical_projection = nn.Linear(embed_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def _attend(
        self,
        module: nn.MultiheadAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the native call unless a repair needs the score matrix."""
        if not self.temperature and not self.pos_encoding:
            return module(query, key, value, key_padding_mask=mask, need_weights=True)
        return manual_multi_head(
            module,
            query,
            key,
            value,
            key_padding_mask=mask,
            log_tau=self.head_log_tau if self.temperature else None,
            key_positions=positions,
            dropout=self.dropout_p,
        )

    def forward(
        self,
        token_embeddings: torch.Tensor,
        lstm_states: torch.Tensor,
        final_state: torch.Tensor,
        context_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        padding_mask = context_ids.eq(PAD_ID)
        aux: dict = {}

        lexical_context = None
        if self.view in {"both", "lexical"}:
            lexical_query = self.lexical_query(final_state).unsqueeze(1)
            lexical_context, lexical_attention = self._attend(
                self.lexical_attention,
                lexical_query,
                token_embeddings,
                token_embeddings,
                padding_mask,
                self.pos_lexical,
            )
            lexical_context = self.lexical_projection(lexical_context.squeeze(1))
            aux["lexical_attention"] = lexical_attention

        contextual_context = None
        if self.view in {"both", "contextual"}:
            contextual_query = self.contextual_query(final_state).unsqueeze(1)
            contextual_context, contextual_attention = self._attend(
                self.contextual_attention,
                contextual_query,
                lstm_states,
                lstm_states,
                padding_mask,
                self.pos_contextual,
            )
            contextual_context = contextual_context.squeeze(1)
            aux["contextual_attention"] = contextual_attention

        if self.view == "both":
            gate = torch.sigmoid(
                self.gate(torch.cat([lexical_context, contextual_context], dim=-1))
            )
            fused = gate * lexical_context + (1.0 - gate) * contextual_context
            aux["gate"] = gate
            # Pull the fusion back towards equal weight. The diagnosis read a gate
            # pinned at 0.8893, which multiplies the contextual view down to almost
            # nothing; the penalty is what stops it drifting there again.
            aux["gate_penalty"] = ((gate - 0.5) ** 2).mean()
        elif self.view == "lexical":
            fused = lexical_context
        else:
            fused = contextual_context

        readout = self.norm(final_state + self.dropout(fused))
        return readout, aux


def compute_copy_aux_loss(
    context: torch.Tensor,
    target: torch.Tensor,
    copy_attention: torch.Tensor,
) -> torch.Tensor:
    """Pointer-supervision auxiliary loss for the copy head (A12).

    The loss pushes the copy attention mass onto the context positions whose id
    equals the target, on rows where such a match exists. It reads the
    ``copy_attention`` distribution already produced by the copy head and adds
    no parameter.

    Numerator / denominator (per batch, row-level over the batch):

      * Rows entering the denominator (eligible): the target is neither
        ``PAD_ID`` nor ``UNK_ID`` (OOV / out-of-vocabulary), and the target id
        occurs at at least one non-PAD position in the context window. The
        dataset serves only internal windows, so no segment-boundary or
        sentence-initial target reaches this loss.
      * Rows excluded: target absent from the context, target == ``PAD_ID``,
        target == ``UNK_ID``. PAD context positions are never counted as a
        positive match even when the target is a padding id.
      * Per eligible row the supervised mass is the copy-attention weight on
        every matched position; the row loss is
        ``-log(matched mass + 1e-12)``. The reported aux is the mean over the
        eligible rows.
      * When the denominator is zero the aux is an exact zero scalar: there is
        no division by an empty row and no log over an unmatched row, so a
        whole batch with no match produces no NaN.

    Shapes: ``context`` ``[B, T]`` long, ``target`` ``[B]`` long,
    ``copy_attention`` ``[B, T]`` probability.
    """

    matched = context.eq(target.unsqueeze(1)) & context.ne(PAD_ID)
    eligible = target.ne(PAD_ID) & target.ne(UNK_ID) & matched.any(dim=1)
    denom = int(eligible.sum().item())
    if denom == 0:
        return torch.zeros(
            (), device=copy_attention.device, dtype=copy_attention.dtype
        )
    matched_mass = (copy_attention * matched).sum(dim=1)
    row_loss = -torch.log(matched_mass.clamp_min(1e-12))
    return row_loss[eligible].mean()


def compute_open_vocab_copy_loss(
    log_probs: torch.Tensor,
    target: torch.Tensor,
    p_generate: torch.Tensor,
    copy_attention: torch.Tensor,
    oov_match: torch.Tensor,
    oov_weight: float = 1.0,
) -> torch.Tensor:
    """NLL loss with pointer-generator supervision for copyable OOV targets.

    Standard closed-vocab training maps every OOV target to ``UNK_ID``, so the
    copy head never learns to copy unseen names/words from context. When an OOV
    target occurs in the context window (``oov_match`` is True at those context
    positions), this loss replaces the ``<unk>`` NLL on that row with
    ``oov_weight * -log((1 - p_gen) * sum(copy_attention * oov_match))``,
    directly training the model to lower ``p_gen`` and point to the matching
    OOV context slot.
    """
    per_loss = F.nll_loss(log_probs, target, reduction="none")
    copyable = target.eq(UNK_ID) & oov_match.any(dim=1)
    if not copyable.any():
        return per_loss.mean()

    matched_copy_prob = (copy_attention * oov_match.to(copy_attention.dtype)).sum(dim=1)
    p_copy_gate = 1.0 - p_generate.squeeze(-1)
    p_open = (p_copy_gate * matched_copy_prob).clamp_min(1e-12)
    open_loss = oov_weight * (-torch.log(p_open))
    combined = torch.where(copyable, open_loss, per_loss)
    return combined.mean()


def compute_lemma_aux_loss(
    lemma_logits: torch.Tensor,
    lemma_target: torch.Tensor,
    lemma_mask: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary lemma classification CE for the A13 lemma head.

    Rows where the lemma mask is zero (non-word surfaces) are excluded from
    both the loss and the accuracy denominator. When no row is eligible the
    aux is an exact zero scalar: there is no division by an empty row, so a
    whole batch with only masked targets produces no NaN, mirroring
    :func:`compute_copy_aux_loss`.

    Shapes: ``lemma_logits`` ``[B, L]`` raw logits, ``lemma_target`` ``[B]``
    lemma row ids, ``lemma_mask`` ``[B]`` 1 on supervised positions.
    """
    eligible = lemma_mask.bool()
    denom = int(eligible.sum().item())
    if denom == 0:
        return torch.zeros((), device=lemma_logits.device, dtype=lemma_logits.dtype)
    log_probs = F.log_softmax(lemma_logits, dim=-1)
    return F.nll_loss(log_probs[eligible], lemma_target[eligible])


class CopyHead(nn.Module):
    """Pointer-copy output head: mix vocabulary generation with context copying."""

    def __init__(
        self,
        hidden_dim: int,
        embed_dim: int,
        zero_pad: bool = False,
        embed_score: bool = False,
        residual_embed: bool = False,
        ctx_key: bool = False,
    ):
        super().__init__()
        self.zero_pad = zero_pad
        self.embed_score = embed_score
        self.residual_embed = residual_embed
        self.ctx_key = ctx_key
        self.generation_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        if embed_score:
            # D1: the keys are rows of the tied shared embedding, so the old
            # hidden-state key MLP and the scalar score are dropped entirely.
            # Only the query transform is kept; its bias stays off because the
            # approved parameter anchor fixes the query side to the old
            # bias-free projection.
            self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.score = nn.Linear(hidden_dim, 1, bias=False)
        if residual_embed or ctx_key:
            # D2 / A11: the old additive MLP score stays in place; this branch
            # adds a zero-init embedding-space residual on top of it. The
            # existing MLP modules above drew from the global RNG stream in
            # their original order, so the branch must not shift that stream:
            # its query matrix initialises from an independent fixed-seed
            # generator, and the saved global state is restored before
            # construction finishes.
            # alpha and log_tau are zero scalars and consume no randomness.
            saved_rng = torch.random.get_rng_state()
            self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
            branch_gen = torch.Generator()
            branch_gen.manual_seed(0)
            nn.init.kaiming_uniform_(self.W_q.weight, a=math.sqrt(5), generator=branch_gen)
            self.alpha = nn.Parameter(torch.zeros(()))
            self.log_tau = nn.Parameter(torch.zeros(()))
            if ctx_key:
                # A11 low-rank contextual key term: V compresses the per-position
                # LSTM state to rank 32, U projects back to the embedding width.
                # V draws a small N(0, 0.01) sample from the independent branch
                # generator; U stays zero. Zero U and zero V freeze each other:
                # dL/dU ~ tanh(V h) = 0 and dL/dV ~ U^T = 0, so the pair would
                # never leave zero on the first backward. The save/restore RNG
                # wrapper keeps this non-zero draw off the baseline global stream.
                self.ctx_v = nn.Linear(hidden_dim, 32, bias=False)
                self.ctx_u = nn.Linear(32, embed_dim, bias=False)
                nn.init.normal_(self.ctx_v.weight, mean=0.0, std=0.01, generator=branch_gen)
                nn.init.zeros_(self.ctx_u.weight)
            torch.random.set_rng_state(saved_rng)

    def forward(
        self,
        logits: torch.Tensor,
        lstm_states: torch.Tensor,
        final_state: torch.Tensor,
        context_ids: torch.Tensor,
        embedding: nn.Embedding,
    ) -> tuple[torch.Tensor, dict]:
        if self.embed_score:
            keys = embedding(context_ids)
            query = torch.tanh(self.W_q(final_state)).unsqueeze(1)
            scores = torch.matmul(query, keys.transpose(1, 2)).squeeze(1)
            scores = scores / math.sqrt(keys.size(-1))
        else:
            projected_keys = self.key_projection(lstm_states)
            projected_query = self.query_projection(final_state).unsqueeze(1)
            scores = self.score(torch.tanh(projected_keys + projected_query)).squeeze(-1)
            if self.residual_embed or self.ctx_key:
                keys = embedding(context_ids)
                if self.ctx_key:
                    # Key-side contextual correction: the static embedding row
                    # is augmented with a low-rank readout of the same per-position
                    # LSTM states the query side already consumes.
                    keys = keys + self.ctx_u(torch.tanh(self.ctx_v(lstm_states)))
                query = torch.tanh(self.W_q(final_state)).unsqueeze(1)
                q_norm = F.normalize(query, p=2, dim=-1)
                k_norm = F.normalize(keys, p=2, dim=-1)
                cos = torch.matmul(q_norm, k_norm.transpose(1, 2)).squeeze(1)
                tau = torch.exp(self.log_tau)
                scores = scores + self.alpha * cos / tau
        scores = scores.masked_fill(context_ids.eq(PAD_ID), -1e9)
        copy_attention = F.softmax(scores, dim=-1)

        copy_context = torch.bmm(copy_attention.unsqueeze(1), lstm_states).squeeze(1)
        last_embedding = embedding(context_ids[:, -1])
        p_generate = torch.sigmoid(
            self.generation_gate(torch.cat([final_state, copy_context, last_embedding], dim=-1))
        ).squeeze(-1)

        p_vocab = F.softmax(logits, dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        p_copy.scatter_add_(1, context_ids, copy_attention)
        if self.zero_pad:
            p_copy[:, PAD_ID] = 0.0
        p_copy = p_copy / p_copy.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_next = p_generate.unsqueeze(1) * p_vocab + (1.0 - p_generate).unsqueeze(1) * p_copy
        log_probs = torch.log(p_next.clamp_min(1e-12))
        return log_probs, {
            "p_generate": p_generate,
            "copy_attention": copy_attention,
            "p_vocab": p_vocab,
            "p_copy": p_copy,
        }


class InterlayerAttention(nn.Module):
    """Causal layer-to-layer residual: layer 1 attends to layer 0 states.

    The query is the upper state itself, so the only trainable projections are
    the lower-side key/value matrices plus a scalar residual gate. The gate
    starts at zero, which makes the residual term vanish by construction: at
    init the fused upper state equals the raw upper state regardless of how
    the projections were initialised.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.key_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, h_upper: torch.Tensor, h_lower: torch.Tensor) -> torch.Tensor:
        query = h_upper
        keys = self.key_proj(h_lower)
        values = self.value_proj(h_lower)
        scores = torch.matmul(query, keys.transpose(-2, -1)) / math.sqrt(h_upper.size(-1))
        length = scores.size(-1)
        # A token may only look at lower-layer states up to its own position.
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=scores.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, -1e9)
        weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(weights, values)
        return h_upper + self.alpha * attended


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tied = bool(cfg.tie_weights)
        # The D1 embed-score head reads keys from the shared matrix, so it has
        # no meaning on an untied model; fail closed instead of silently falling
        # back to the old additive scorer.
        copy_switches = (
            cfg.copy_embed_score,
            cfg.copy_embed_residual,
            cfg.copy_ctx_key,
        )
        if sum(bool(on) for on in copy_switches) > 1:
            raise ConfigError(
                "copy_embed_score, copy_embed_residual and copy_ctx_key are "
                "mutually exclusive: one replaces the MLP copy score, one adds "
                "an embedding residual on top of it, one adds a low-rank "
                "contextual key term. Next step: keep only one flag."
            )
        if cfg.copy_embed_score and not self.tied:
            raise ConfigError(
                "copy_embed_score requires tie_weights: the copy keys must be "
                "rows of the shared embedding matrix. Next step: enable "
                "--tie-weights or drop --copy-embed-score."
            )
        if cfg.copy_embed_residual and not self.tied:
            raise ConfigError(
                "copy_embed_residual requires tie_weights: the copy keys must "
                "be rows of the shared embedding matrix. Next step: enable "
                "--tie-weights or drop --copy-embed-residual."
            )
        if cfg.copy_ctx_key and not self.tied:
            raise ConfigError(
                "copy_ctx_key requires tie_weights: the copy keys start from "
                "rows of the shared embedding matrix. Next step: enable "
                "--tie-weights or drop --copy-ctx-key."
            )
        # Weight tying requires the embedding and hidden widths to match; the
        # tied branch aligns the embedding width to hidden_dim.
        embed_dim = cfg.resolved_embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        # Contract: the built storage width must equal the resolved width.
        assert self.embedding.embedding_dim == embed_dim, (
            f"embedding width {self.embedding.embedding_dim} != resolved {embed_dim}"
        )
        # Audit A1: the shared embedding starts from N(0,1), which inflates the
        # tied output logit scale ~27.7x versus an untied Linear head. The
        # uniform_01 switch applies the AWD-LSTM U(-0.1, 0.1) scheme to the
        # tied shared matrix here; the untied head receives the same scheme
        # after its Linear is built below, so a tied arm and its untied
        # same-width control differ only in sharing. Default "default" leaves
        # the historical N(0,1) path untouched.
        if self.tied and cfg.tied_output_init == "uniform_01":
            with torch.no_grad():
                nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
                self.embedding.weight[PAD_ID].zero_()
        self.interlayer = None
        if cfg.interlayer_attn:
            # The two stacked single-layer LSTMs exist only so the layer-0
            # time states are reachable by the inter-layer module; off arms
            # keep the native single nn.LSTM below, with unchanged keys and
            # numerics.
            if cfg.num_layers != 2:
                raise ConfigError(
                    f"interlayer_attn requires num_layers == 2; "
                    f"got num_layers={cfg.num_layers}. Next step: disable "
                    "interlayer_attn or keep two LSTM layers."
                )
            self.lstm_layer0 = nn.LSTM(
                embed_dim, cfg.hidden_dim, num_layers=1, dropout=0.0, batch_first=True
            )
            self.lstm_layer1 = nn.LSTM(
                cfg.hidden_dim, cfg.hidden_dim, num_layers=1, dropout=0.0, batch_first=True
            )
            self.interlayer = InterlayerAttention(cfg.hidden_dim)
        else:
            self.lstm = nn.LSTM(
                embed_dim,
                cfg.hidden_dim,
                num_layers=cfg.num_layers,
                dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
                batch_first=True,
            )
        self.dropout = nn.Dropout(cfg.dropout)
        self.readout = (
            DualViewAttentionReadout(
                embed_dim,
                cfg.hidden_dim,
                cfg.attention_heads,
                cfg.dropout,
                cfg.attention_view,
                cfg.context_len,
                cfg.attn_temperature,
                cfg.attn_pos_encoding,
            )
            if cfg.use_attention
            else None
        )
        self.copy_head = (
            CopyHead(
                cfg.hidden_dim,
                embed_dim,
                zero_pad=cfg.zero_copy_pad,
                embed_score=cfg.copy_embed_score,
                residual_embed=cfg.copy_embed_residual,
                ctx_key=cfg.copy_ctx_key,
            )
            if cfg.use_copy
            else None
        )
        # Output head. Tying aliases the embedding storage directly; only a
        # vocabulary bias is learned. No adaptation Linear is inserted.
        if self.tied:
            self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.output = nn.Linear(cfg.hidden_dim, vocab_size)
            self.output_bias = None
            # Match the tied U(-0.1, 0.1) scheme so C0 (untied@256) and
            # C1 (tied@256) share one initialization scheme and differ only in
            # sharing. Default "default" keeps the Kaiming head untouched.
            if cfg.tied_output_init == "uniform_01":
                nn.init.uniform_(self.output.weight, -0.1, 0.1)

        # Optional learnable logit temperature on the tied head. Off by default
        # so the historical tied numerics are unchanged.
        if cfg.learnable_logit_scale and self.tied:
            self.output_scale = nn.Parameter(torch.ones(()))
        else:
            self.output_scale = None

        # A13 lemma-form branch: the lemma head predicts the lemma class; the
        # softmax-weighted lemma embedding row forms the predicted lemma
        # representation, and the form head projects it back into the readout
        # width. The conditioned readout feeds the tied surface head, so the
        # form logits depend on the lemma representation rather than sitting
        # on a second independent softmax.
        self.lemma_head = None
        self.lemma_embedding = None
        self.form_head = None
        if cfg.lemma_form:
            if not self.tied:
                raise ConfigError(
                    "lemma_form requires tie_weights: the conditioning branch "
                    "feeds the tied readout head."
                )
            if cfg.lemma_vocab_size <= 0:
                raise ConfigError(
                    "lemma_form requires a positive lemma_vocab_size (lemma head rows)."
                )
            self.lemma_head = nn.Linear(cfg.hidden_dim, cfg.lemma_vocab_size)
            self.lemma_embedding = nn.Embedding(cfg.lemma_vocab_size, cfg.lemma_repr_dim)
            self.form_head = nn.Linear(cfg.lemma_repr_dim, cfg.hidden_dim)

        self._check_resolved_dims(embed_dim)

        # A2: DropConnect on the recurrent hidden-to-hidden weights, wrapped in
        # place so the RNN keeps a single registered submodule.
        if cfg.weight_drop > 0.0:
            if cfg.interlayer_attn:
                self.lstm_layer0 = WeightDrop(self.lstm_layer0, ["weight_hh_l0"], cfg.weight_drop)
                self.lstm_layer1 = WeightDrop(self.lstm_layer1, ["weight_hh_l0"], cfg.weight_drop)
            else:
                hh_names = [f"weight_hh_l{i}" for i in range(cfg.num_layers)]
                self.lstm = WeightDrop(self.lstm, hh_names, cfg.weight_drop)

        # A3: DOC two-way gate over the per-layer final states.
        if cfg.doc_mixture:
            self.doc_gate = nn.Linear(cfg.hidden_dim * 2, 2)
        else:
            self.doc_gate = None

        self._gate_penalty: torch.Tensor | None = None

    @property
    def output_weight(self) -> torch.Tensor:
        """Shared storage: the tied matrix aliases the embedding weight."""
        if self.tied:
            return self.embedding.weight
        return self.output.weight

    def aux_loss(self) -> torch.Tensor:
        """Regulariser on the fusion gate, zero when the readout is absent."""
        if self._gate_penalty is not None:
            return self._gate_penalty
        return torch.zeros((), device=self.output_weight.device)

    def freeze_pad_row(self) -> None:
        """Keep the PAD embedding row exactly zero after every optimiser step."""
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()

    def _check_resolved_dims(self, embed_dim: int) -> None:
        """Assert every derived layer consumes the resolved embedding width.

        The failure message prints both the built dimension and the expected
        resolved value, so a width drift can be diagnosed without rerunning a
        forward pass.
        """
        hidden = self.cfg.hidden_dim

        def check(name: str, actual: int, expected: int) -> None:
            assert actual == expected, (
                f"{name}: built dim {actual} != resolved dim {expected} "
                f"(resolved embed_dim={embed_dim}, hidden_dim={hidden})"
            )

        check("embedding.embedding_dim", self.embedding.embedding_dim, embed_dim)
        if self.cfg.interlayer_attn:
            check("lstm_layer0.input_size", self.lstm_layer0.input_size, embed_dim)
            check("lstm_layer1.input_size", self.lstm_layer1.input_size, hidden)
        else:
            check("lstm.input_size", self.lstm.input_size, embed_dim)
        if self.readout is not None:
            check(
                "readout.lexical_query.in_features",
                self.readout.lexical_query.in_features,
                hidden,
            )
            check(
                "readout.lexical_query.out_features",
                self.readout.lexical_query.out_features,
                embed_dim,
            )
            check(
                "readout.lexical_projection.in_features",
                self.readout.lexical_projection.in_features,
                embed_dim,
            )
            check(
                "readout.lexical_projection.out_features",
                self.readout.lexical_projection.out_features,
                hidden,
            )
        if self.copy_head is not None:
            check(
                "copy_head.generation_gate[0].in_features",
                self.copy_head.generation_gate[0].in_features,
                2 * hidden + embed_dim,
            )

    def param_breakdown(self) -> dict[str, int]:
        """Per-module trainable parameter counts for the run manifest."""
        groups = {
            "embedding": 0,
            "lstm": 0,
            "readout": 0,
            "copy_head": 0,
            "output": 0,
            "output_bias": 0,
            "doc_gate": 0,
            "interlayer": 0,
            "lemma_head": 0,
            "lemma_embedding": 0,
            "form_head": 0,
            "other": 0,
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            numel = param.numel()
            if name.startswith("embedding."):
                groups["embedding"] += numel
            elif name.startswith(("lstm.", "lstm_layer0.", "lstm_layer1.")):
                groups["lstm"] += numel
            elif name.startswith("readout."):
                groups["readout"] += numel
            elif name.startswith("copy_head."):
                groups["copy_head"] += numel
            elif name.startswith("interlayer."):
                groups["interlayer"] += numel
            elif name.startswith("lemma_head."):
                groups["lemma_head"] += numel
            elif name.startswith("lemma_embedding."):
                groups["lemma_embedding"] += numel
            elif name.startswith("form_head."):
                groups["form_head"] += numel
            elif name == "output_bias":
                groups["output_bias"] += numel
            elif name.startswith("output."):
                groups["output"] += numel
            elif name.startswith("doc_gate."):
                groups["doc_gate"] += numel
            else:
                groups["other"] += numel
        return groups

    def sample_bptt_len(self) -> int:
        """Random truncated BPTT length for this batch (randomized BPTT)."""
        lo = max(1, self.cfg.rnn_min_len)
        hi = max(lo, self.cfg.rnn_max_len)
        return int(torch.randint(lo, hi + 1, (1,)).item())

    def encode(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        token_embeddings = self.embedding(context)
        if self.cfg.embedding_dropout > 0.0:
            token_embeddings = F.dropout(
                token_embeddings, p=self.cfg.embedding_dropout, training=self.training
            )
        if self.cfg.variational_dropout > 0.0 and self.training:
            batch, _, dim = token_embeddings.shape
            mask = token_embeddings.new_empty(batch, 1, dim).bernoulli_(
                1.0 - self.cfg.variational_dropout
            )
            mask = mask / (1.0 - self.cfg.variational_dropout)
            token_embeddings = token_embeddings * mask
        if self.cfg.interlayer_attn:
            h0, (h_n0, _) = self.lstm_layer0(token_embeddings)
            # The native multi-layer LSTM drops out every non-last layer's
            # output before the next layer; reproduce that inter-layer dropout
            # explicitly so the split stack matches the native stack layer by
            # layer.
            h0 = F.dropout(h0, p=self.cfg.dropout, training=self.training)
            h1, (h_n1, _) = self.lstm_layer1(h0)
            if self.interlayer is not None:
                h1 = self.interlayer(h1, h0)
            h_n = torch.stack([h_n0, h_n1], dim=0)
            final_state = h1[:, -1, :]
            return token_embeddings, h1, final_state, h_n
        lstm_states, (h_n, _) = self.lstm(token_embeddings)
        final_state = lstm_states[:, -1, :]
        return token_embeddings, lstm_states, final_state, h_n

    def regularisation_loss(self, states: torch.Tensor) -> torch.Tensor:
        """AR on the hidden activations and TAR on consecutive hidden states."""
        loss = states.new_zeros(())
        if self.cfg.ar_weight > 0.0:
            loss = loss + self.cfg.ar_weight * (states**2).mean()
        if self.cfg.tar_weight > 0.0 and states.size(1) > 1:
            delta = states[:, 1:, :] - states[:, :-1, :]
            loss = loss + self.cfg.tar_weight * (delta**2).mean()
        return loss

    @staticmethod
    def _mask_pad_column(logits: torch.Tensor) -> torch.Tensor:
        pad_mask = torch.zeros(logits.size(-1), dtype=torch.bool, device=logits.device)
        pad_mask[PAD_ID] = True
        return logits.masked_fill(pad_mask, -1e9)

    def _doc_output(self, h_n: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Layer-wise shared-embedding logits combined by a learned gate."""
        layer_logits = []
        for layer in range(h_n.size(0)):
            h = h_n[layer]
            layer_logits.append(
                F.log_softmax(self._mask_pad_column(F.linear(h, self.embedding.weight)), dim=-1)
            )
        stacked = torch.stack(layer_logits, dim=-1)  # [B, V, K]
        gate_input = torch.cat([h_n[0], h_n[-1]], dim=-1)
        pi = F.softmax(self.doc_gate(gate_input), dim=-1)  # [B, K]
        mixed = torch.logsumexp(pi.unsqueeze(1) + stacked, dim=-1)
        return mixed, {"doc_pi": pi}

    def forward_with_aux(self, context: torch.Tensor) -> tuple[torch.Tensor, dict]:
        token_embeddings, lstm_states, final_state, h_n = self.encode(context)
        aux: dict = {}
        self._last_reg_loss = self.regularisation_loss(lstm_states)

        if self.readout is not None:
            readout, attention_aux = self.readout(
                token_embeddings, lstm_states, final_state, context
            )
            aux.update(attention_aux)
            self._gate_penalty = attention_aux.get("gate_penalty")
        else:
            readout = final_state

        conditioned = readout
        if self.lemma_head is not None:
            lemma_logits = self.lemma_head(readout)
            lemma_dist = F.softmax(lemma_logits, dim=-1)
            lemma_repr = lemma_dist @ self.lemma_embedding.weight
            conditioned = readout + self.form_head(lemma_repr)
            aux["lemma_logits"] = lemma_logits

        if self.doc_gate is not None:
            log_probs, doc_aux = self._doc_output(h_n)
            aux.update(doc_aux)
            main_logits = log_probs
        elif self.tied:
            logits = F.linear(self.dropout(conditioned), self.embedding.weight) + self.output_bias
            if self.output_scale is not None:
                logits = logits * self.output_scale
            logits = self._mask_pad_column(logits)
            log_probs = F.log_softmax(logits, dim=-1)
            main_logits = logits
        else:
            logits = self.output(self.dropout(conditioned))
            logits = self._mask_pad_column(logits)
            log_probs = F.log_softmax(logits, dim=-1)
            main_logits = logits

        if self.copy_head is not None:
            copy_source = (
                readout
                if (self.readout is not None and self.cfg.copy_reads_readout)
                else final_state
            )
            log_probs, copy_aux = self.copy_head(
                main_logits, lstm_states, copy_source, context, self.embedding
            )
            aux.update(copy_aux)

        return log_probs, aux

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        log_probs, _ = self.forward_with_aux(context)
        return log_probs


def build_model(vocab_size: int, cfg: Config) -> LSTMLanguageModel:
    return LSTMLanguageModel(vocab_size, cfg)
