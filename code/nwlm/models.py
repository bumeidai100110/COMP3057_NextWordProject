"""Neural next-word models: LSTM baseline, dual-view attention and copy head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID


class DualViewAttentionReadout(nn.Module):
    """Attend to lexical embeddings and contextual LSTM states, then gate them."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        view: str = "both",
    ):
        super().__init__()
        if view not in {"both", "lexical", "contextual"}:
            raise ValueError(f"Unknown attention view: {view}")
        self.view = view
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
        self.dropout = nn.Dropout(dropout)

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
            lexical_context, lexical_attention = self.lexical_attention(
                lexical_query,
                token_embeddings,
                token_embeddings,
                key_padding_mask=padding_mask,
                need_weights=True,
            )
            lexical_context = self.lexical_projection(lexical_context.squeeze(1))
            aux["lexical_attention"] = lexical_attention

        contextual_context = None
        if self.view in {"both", "contextual"}:
            contextual_query = self.contextual_query(final_state).unsqueeze(1)
            contextual_context, contextual_attention = self.contextual_attention(
                contextual_query,
                lstm_states,
                lstm_states,
                key_padding_mask=padding_mask,
                need_weights=True,
            )
            contextual_context = contextual_context.squeeze(1)
            aux["contextual_attention"] = contextual_attention

        if self.view == "both":
            gate = torch.sigmoid(
                self.gate(torch.cat([lexical_context, contextual_context], dim=-1))
            )
            fused = gate * lexical_context + (1.0 - gate) * contextual_context
            aux["gate"] = gate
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
            )
            if cfg.use_attention
            else None
        )
        self.copy_head = CopyHead(cfg.hidden_dim, cfg.embed_dim) if cfg.use_copy else None
        self.output = nn.Linear(cfg.hidden_dim, vocab_size)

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
