"""Neural next-word models: LSTM baseline, dual-view attention and copy head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID


def sinusoidal_table(length: int, dim: int) -> torch.Tensor:
    """Fixed sinusoidal positions, shape ``[length, dim]``.

    Standard transformer frequencies. Registered as a non-persistent buffer by
    the caller, so it never enters a checkpoint and cannot drift between runs.
    """
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    inverse = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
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
            raise ValueError(f"Unknown attention view: {view}")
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
            return module(
                query, key, value, key_padding_mask=mask, need_weights=True
            )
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


class CopyHead(nn.Module):
    """Pointer-copy output head: mix vocabulary generation with context copying."""

    def __init__(self, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        self.generation_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        logits: torch.Tensor,
        lstm_states: torch.Tensor,
        final_state: torch.Tensor,
        context_ids: torch.Tensor,
        embedding: nn.Embedding,
    ) -> tuple[torch.Tensor, dict]:
        projected_keys = self.key_projection(lstm_states)
        projected_query = self.query_projection(final_state).unsqueeze(1)
        scores = self.score(torch.tanh(projected_keys + projected_query)).squeeze(-1)
        scores = scores.masked_fill(context_ids.eq(PAD_ID), -1e9)
        copy_attention = F.softmax(scores, dim=-1)

        copy_context = torch.bmm(copy_attention.unsqueeze(1), lstm_states).squeeze(1)
        last_embedding = embedding(context_ids[:, -1])
        p_generate = torch.sigmoid(
            self.generation_gate(
                torch.cat([final_state, copy_context, last_embedding], dim=-1)
            )
        ).squeeze(-1)

        p_vocab = F.softmax(logits, dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        p_copy.scatter_add_(1, context_ids, copy_attention)
        p_copy = p_copy / p_copy.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_next = (
            p_generate.unsqueeze(1) * p_vocab
            + (1.0 - p_generate).unsqueeze(1) * p_copy
        )
        log_probs = torch.log(p_next.clamp_min(1e-12))
        return log_probs, {
            "p_generate": p_generate,
            "copy_attention": copy_attention,
            "p_vocab": p_vocab,
            "p_copy": p_copy,
        }


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            cfg.embed_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.readout = (
            DualViewAttentionReadout(
                cfg.embed_dim,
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
        self.copy_head = CopyHead(cfg.hidden_dim, cfg.embed_dim) if cfg.use_copy else None
        self.output = nn.Linear(cfg.hidden_dim, vocab_size)
        self._gate_penalty: torch.Tensor | None = None

    def aux_loss(self) -> torch.Tensor:
        """Regulariser on the fusion gate, zero when the readout is absent."""
        if self._gate_penalty is not None:
            return self._gate_penalty
        return torch.zeros((), device=self.output.weight.device)

    def encode(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        token_embeddings = self.embedding(context)
        lstm_states, _ = self.lstm(token_embeddings)
        final_state = lstm_states[:, -1, :]
        return token_embeddings, lstm_states, final_state

    def forward_with_aux(self, context: torch.Tensor) -> tuple[torch.Tensor, dict]:
        token_embeddings, lstm_states, final_state = self.encode(context)
        aux: dict = {}

        if self.readout is not None:
            readout, attention_aux = self.readout(
                token_embeddings, lstm_states, final_state, context
            )
            aux.update(attention_aux)
            self._gate_penalty = attention_aux.get("gate_penalty")
        else:
            readout = final_state

        logits = self.output(self.dropout(readout))

        if self.copy_head is not None:
            copy_source = (
                readout
                if (self.readout is not None and self.cfg.copy_reads_readout)
                else final_state
            )
            log_probs, copy_aux = self.copy_head(
                logits, lstm_states, copy_source, context, self.embedding
            )
            aux.update(copy_aux)
        else:
            log_probs = F.log_softmax(logits, dim=-1)

        return log_probs, aux

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        log_probs, _ = self.forward_with_aux(context)
        return log_probs


def build_model(vocab_size: int, cfg: Config) -> LSTMLanguageModel:
    return LSTMLanguageModel(vocab_size, cfg)
