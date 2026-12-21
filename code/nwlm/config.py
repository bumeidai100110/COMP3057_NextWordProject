"""Project configuration: book registry, paths and model hyper-parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

# Filesystem anchors. Every default path below is absolute and derived from the
# repository layout, so commands behave the same whatever the working directory is.
#   code/nwlm/config.py -> parents[2] == repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
BOOKS_DIR = DATA_DIR / "books"
CANDIDATES_DIR = DATA_DIR / "candidates"
RUNS_DIR = PROJECT_ROOT / "runs"

#: Default v2 40-book corpus manifest. Used when neither ``corpus_manifest``
#: nor an environment override supplies a path.
CORPUS_MANIFEST = DATA_DIR / "corpus" / "manifest_v2.json"

# Run that currently backs the report. Point it at a new run only when that run
# supersedes the previous one for every headline number.
CANONICAL_RUN = RUNS_DIR / "2026-11-24-four-variant"

DEFAULT_CHECKPOINT_DIR = RUNS_DIR / "current" / "checkpoints"
DEFAULT_RESULTS_DIR = RUNS_DIR / "current" / "results"

GUTENBERG_CACHE_URL = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
GUTENBERG_PAGE_URL = "https://www.gutenberg.org/ebooks/{book_id}"


@dataclass(frozen=True)
class Book:
    book_id: int
    title: str
    author: str
    role: str

    @property
    def filename(self) -> str:
        return f"pg{self.book_id}.txt"

    @property
    def download_url(self) -> str:
        return GUTENBERG_CACHE_URL.format(book_id=self.book_id)

    @property
    def page_url(self) -> str:
        return GUTENBERG_PAGE_URL.format(book_id=self.book_id)


BOOKS: tuple[Book, ...] = (
    Book(1342, "Pride and Prejudice", "Jane Austen", "train"),
    Book(161, "Sense and Sensibility", "Jane Austen", "train"),
    Book(158, "Emma", "Jane Austen", "train"),
    Book(141, "Mansfield Park", "Jane Austen", "train"),
    Book(121, "Northanger Abbey", "Jane Austen", "train"),
    Book(1260, "Jane Eyre", "Charlotte Bronte", "train"),
    Book(768, "Wuthering Heights", "Emily Bronte", "train"),
    Book(550, "Silas Marner", "George Eliot", "train"),
    Book(105, "Persuasion", "Jane Austen", "test"),
    Book(1400, "Great Expectations", "Charles Dickens", "test"),
)

TRAIN_BOOKS: tuple[Book, ...] = tuple(b for b in BOOKS if b.role == "train")
TEST_BOOKS: tuple[Book, ...] = tuple(b for b in BOOKS if b.role == "test")
BOOK_BY_ID: dict[int, Book] = {b.book_id: b for b in BOOKS}

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_ID_RATIO = 0.1


@dataclass
class Config:
    data_dir: Path = BOOKS_DIR
    output_dir: Path = DEFAULT_CHECKPOINT_DIR
    results_dir: Path = DEFAULT_RESULTS_DIR

    context_len: int = 32
    min_freq: int = 3

    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    attention_heads: int = 4

    batch_size: int = 128
    lr: float = 5e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    patience: int = 4
    grad_clip: float = 5.0
    seed: int = 42
    num_workers: int = 0

    # Which validation loss drives early stopping. "word" excludes punctuation
    # targets, matching the headline metric; "all" reproduces the 2026-11-24 run.
    early_stop_metric: str = "word"

    # M2 reads the M1 readout instead of the raw LSTM state. False preserves the
    # behaviour of the 2026-11-24 checkpoints; enable it for new experiments.
    copy_reads_readout: bool = False

    gen_max_len: int = 40
    gen_temperature: float = 0.8
    gen_top_k: int = 10

    use_attention: bool = False
    use_copy: bool = False
    attention_view: str = "both"

    # Inter-layer attention (layer 1 attends to layer 0 states). Off by
    # default: the native single LSTM, parameter names and numerics stay
    # unchanged; the split two-layer backbone is built only when this is on.
    interlayer_attn: bool = False

    # Batch B1 attention repairs. Each is a separate switch so a probe run can
    # attribute the effect to one mechanism instead of a bundle. All default off,
    # which keeps every existing checkpoint loadable and numerically unchanged.
    #   attn_temperature : per-head learnable log temperature before the softmax
    #   attn_pos_encoding: fixed sinusoidal term added to the keys only
    #   attn_gate_l2     : weight of the penalty pulling the fusion gate to 0.5
    attn_temperature: bool = False
    attn_pos_encoding: bool = False
    attn_gate_l2: float = 0.0

    # Readout applied between the LSTM backbone and the M2 heads. ``flat``
    # keeps the original last-step hidden state; ``attn`` routes the hidden
    # through the dual-view attention readout. ``flat`` is the default so the
    # weight keys, parameter count and numeric behaviour of existing M2
    # checkpoints are unchanged.
    morph_readout: str = "flat"

    smoke_test: bool = False
    max_train_tokens: int | None = None
    max_eval_tokens: int | None = None

    # A1 weight tying: share the embedding matrix with the output projection.
    # The embedding dimension is aligned to hidden_dim when tying is on; only a
    # vocabulary bias is learned on the output side.
    tie_weights: bool = False

    # A2 AWD-LSTM style regularisation switches. Every default stays off so the
    # canonical numeric path and every existing checkpoint remain unchanged.
    weight_drop: float = 0.0  # DropConnect on recurrent weight_hh_l*
    embedding_dropout: float = 0.0  # Dropout on the embedding output
    variational_dropout: float = 0.0  # One mask shared across the time axis
    nt_asgd: bool = False  # Non-monotonic trigger -> switch to ASGD
    nt_asgd_n: int = 5  # Non-monotonic window in epochs
    randomized_bptt: bool = False  # Random truncated BPTT length per batch
    rnn_min_len: int = 16
    rnn_max_len: int = 32
    ar_weight: float = 0.0  # Activation regularization (AR) weight
    tar_weight: float = 0.0  # Temporal activation regularization (TAR)

    # A3 deeply-contextualised output mixture (DOC): layer-wise logits combined
    # by a learned two-way gate in log-space (logsumexp).
    doc_mixture: bool = False

    # B3 data arm. Extra Gutenberg ids are appended to the training split only,
    # after the canonical 80/10/10 split of the eight training books. The
    # validation and both test splits stay exactly as they are, and the
    # vocabulary is still built from the eight base training books, so the run
    # isolates "more text" from "a different label space". None keeps the
    # canonical corpus, and every existing checkpoint still loads unchanged.
    extra_train_ids: list[int] | None = None
    extra_data_dir: Path | None = None

    # v2 corpus arm. When ``corpus_manifest`` or ``subset_file`` is set, the
    # launcher serves the 40-book manifest pipeline instead of the legacy
    # 8-base / 2-test canonical corpus. ``vocab_file`` points at the frozen v2
    # vocabulary; the training path reads it fail-closed and never rebuilds a
    # vocabulary in place.
    corpus_manifest: Path | None = None
    subset_file: Path | None = None
    vocab_file: Path | None = None

    # --- Audit-driven hardening switches (code audit 03). Every default keeps
    # the canonical 2026-11-24 / 2026-11-28 numeric path and every existing
    # checkpoint unchanged; enable per arm only under an explicit audit. ---

    # Tied-output initialisation. "default" keeps the PyTorch embedding N(0,1)
    # shared matrix (old behaviour, 27.7x inflated initial logit scale);
    # "uniform_01" re-initialises the shared matrix to U(-0.1, 0.1) in the
    # AWD-LSTM style after construction.
    tied_output_init: str = "default"
    # Learnable scalar logit multiplier (temperature) on the tied output head.
    learnable_logit_scale: bool = False
    # Split the optimizer into decay / no-decay groups: bias and LayerNorm
    # parameters are excluded from weight decay. Off: one flat group, old path.
    optimizer_param_groups: bool = False
    # ASGD running average excludes bias and LayerNorm parameters.
    asgd_exclude_norm_bias: bool = False
    # Zero the copied probability mass on the PAD vocabulary column after the
    # copy scatter-add.
    zero_copy_pad: bool = False

    # D1 copy arm: score copy nominations against rows of the tied shared
    # embedding matrix instead of the additive hidden-state MLP. The flag only
    # takes effect under weight tying; an untied model rejects it at build time
    # because there is no shared matrix to read the keys from.
    copy_embed_score: bool = False

    # D2 copy arm: keep the additive hidden-state MLP score and add a zero-init
    # embedding-space residual on top of it. The residual gate alpha starts at
    # zero and log_tau starts at zero (tau = 1), so the head is numerically
    # identical to the baseline at init. Like D1 it reads keys from the tied
    # shared matrix, so it only takes effect under weight tying.
    copy_embed_residual: bool = False

    # A11 copy arm: same zero-init residual branch as D2, but the copy key
    # receives a low-rank contextual term on the key side:
    # key = E[ctx] + U(tanh(V(h_ctx))). U/V are zero-initialised, so at init
    # the key equals the static embedding row; with alpha = 0 the head is still
    # bit-identical to the baseline. Requires weight tying.
    copy_ctx_key: bool = False

    # A12 copy arm: A11 plus a pointer-supervision auxiliary loss on the copy
    # attention. The loss adds no parameters; 0.0 disables it and leaves every
    # forward value unchanged. > 0 requires copy_ctx_key, because A12 is
    # defined as "A11 + auxiliary loss".
    copy_aux_loss: float = 0.0

    # A13 lemma-form arm: a lemma head predicts the lemma class, and the
    # predicted lemma representation conditions the surface readout fed to the
    # tied output head. The form head is not a second independent softmax. Off
    # by default; existing checkpoints load and forward unchanged.
    lemma_form: bool = False
    lemma_vocab_size: int = 0
    lemma_repr_dim: int = 64
    # A13 auxiliary lemma CE weight lambda, pre-declared at 0.5 (SPEC section 5).
    lemma_loss_weight: float = 0.5
    # Lemma-map artifact directory or payload path; resolved to the current v5
    # product when unset. The lemma label size L is read from the artifact.
    lemma_map_path: Path | None = None

    # Phase 2b upgrades: learning-rate scheduler and true open-vocab pointer-copy
    # supervision. Defaults keep every canonical checkpoint numerically unchanged.
    lr_scheduler: str = "none"
    warmup_epochs: int = 1
    min_lr: float = 1e-5
    open_vocab_copy: bool = False
    open_vocab_copy_weight: float = 1.0

    @property
    def resolved_embed_dim(self) -> int:
        """Embedding width actually built by the model.

        Tying aligns the embedding to ``hidden_dim``; the raw ``embed_dim``
        field is left untouched so historical config dumps stay comparable.
        """
        return self.hidden_dim if self.tie_weights else self.embed_dim

    @property
    def variant_name(self) -> str:
        if self.use_attention and self.use_copy:
            return "both"
        if self.use_attention:
            return "attn"
        if self.use_copy:
            return "copy"
        return "basic"

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in (
            "data_dir",
            "output_dir",
            "results_dir",
            "extra_data_dir",
            "corpus_manifest",
            "subset_file",
            "vocab_file",
            "lemma_map_path",
        ):
            if data.get(key) is not None:
                data[key] = str(data[key])
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        copied = dict(data)
        for key in (
            "data_dir",
            "output_dir",
            "results_dir",
            "extra_data_dir",
            "corpus_manifest",
            "subset_file",
            "vocab_file",
            "lemma_map_path",
        ):
            if key in copied and copied[key] is not None:
                copied[key] = Path(copied[key])
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in copied.items() if k in known})

    def to_resolved_dict(self) -> dict:
        """Config snapshot for manifests.

        ``embed_dim`` is overwritten with the actually built (resolved) width so
        any consumer reading ``config.embed_dim`` sees the real embedding
        dimension; the raw configured width is preserved as ``raw_embed_dim``.
        """
        data = self.to_dict()
        data["raw_embed_dim"] = self.embed_dim
        data["embed_dim"] = self.resolved_embed_dim
        data["resolved_embed_dim"] = self.resolved_embed_dim
        return data


def validate_config(cfg: Config) -> list[str]:
    """Range / mutual-consistency checks. Returns a list of fatal messages.

    A tied model whose raw ``embed_dim`` differs from ``hidden_dim`` is *not*
    fatal: the model resolves the width to ``hidden_dim`` and records the
    resolved value in ``resolved_embed_dim``. It is surfaced here as a note
    only, so an arm cannot silently mis-record its own embedding width.
    """
    errors: list[str] = []
    probability_fields = (
        "dropout",
        "weight_drop",
        "embedding_dropout",
        "variational_dropout",
    )
    for field in probability_fields:
        value = getattr(cfg, field)
        if not 0.0 <= value <= 1.0:
            errors.append(f"{field}={value} outside [0, 1]")
    for field in ("attn_gate_l2", "ar_weight", "tar_weight"):
        value = getattr(cfg, field)
        if value < 0.0:
            errors.append(f"{field}={value} must be >= 0")
    if cfg.tied_output_init not in {"default", "uniform_01"}:
        errors.append(f"unknown tied_output_init={cfg.tied_output_init!r}")
    if cfg.tie_weights and cfg.embed_dim != cfg.hidden_dim:
        # Recorded, not fatal: resolved width is hidden_dim.
        pass
    copy_switches = (
        ("copy_embed_score", cfg.copy_embed_score),
        ("copy_embed_residual", cfg.copy_embed_residual),
        ("copy_ctx_key", cfg.copy_ctx_key),
    )
    active = [name for name, on in copy_switches if on]
    if len(active) > 1:
        errors.append(
            "copy score switches are mutually exclusive: "
            f"{', '.join(active)}; one replaces the MLP score, one adds an "
            "embedding residual on top of it, one adds a low-rank contextual "
            "key term"
        )
    if cfg.copy_aux_loss < 0.0:
        errors.append(f"copy_aux_loss={cfg.copy_aux_loss} must be >= 0")
    if cfg.lemma_loss_weight < 0.0:
        errors.append(f"lemma_loss_weight={cfg.lemma_loss_weight} must be >= 0")
    if cfg.copy_aux_loss > 0.0 and not cfg.copy_ctx_key:
        errors.append(
            "copy_aux_loss > 0 requires copy_ctx_key: A12 is A11 plus the "
            "auxiliary loss, so --copy-aux-loss must ship with --copy-ctx-key"
        )
    if cfg.lemma_form:
        if not cfg.tie_weights:
            errors.append(
                "lemma_form requires tie_weights: the conditioning branch feeds "
                "the tied readout"
            )
        if cfg.lemma_vocab_size <= 0:
            errors.append("lemma_form requires a positive lemma_vocab_size")
    elif cfg.lemma_vocab_size != 0:
        errors.append("lemma_vocab_size is only meaningful with lemma_form enabled")
    if cfg.num_layers < 1:
        errors.append("num_layers must be >= 1")
    # The split backbone only exposes the two single-layer states this module
    # fuses; any other depth has no validated inter-layer path.
    if cfg.interlayer_attn and cfg.num_layers != 2:
        errors.append("interlayer_attn requires num_layers == 2")
    if cfg.batch_size < 1 or cfg.context_len < 1:
        errors.append("batch_size and context_len must be >= 1")
    if cfg.lr_scheduler not in {"none", "cosine"}:
        errors.append(f"unknown lr_scheduler={cfg.lr_scheduler!r}")
    if cfg.warmup_epochs < 0:
        errors.append(f"warmup_epochs={cfg.warmup_epochs} must be >= 0")
    if cfg.min_lr < 0.0:
        errors.append(f"min_lr={cfg.min_lr} must be >= 0")
    if cfg.open_vocab_copy_weight < 0.0:
        errors.append(f"open_vocab_copy_weight={cfg.open_vocab_copy_weight} must be >= 0")
    if cfg.open_vocab_copy and not cfg.use_copy:
        errors.append("open_vocab_copy requires a copy-enabled variant")
    return errors
