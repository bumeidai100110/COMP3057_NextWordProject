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

    # B3 data arm. Extra Gutenberg ids are appended to the training split only,
    # after the canonical 80/10/10 split of the eight training books. The
    # validation and both test splits stay exactly as they are, and the
    # vocabulary is still built from the eight base training books, so the run
    # isolates "more text" from "a different label space". None keeps the
    # canonical corpus, and every existing checkpoint still loads unchanged.
    extra_train_ids: list[int] | None = None
    extra_data_dir: Path | None = None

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
        for key in ("data_dir", "output_dir", "results_dir", "extra_data_dir"):
            if data.get(key) is not None:
                data[key] = str(data[key])
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        copied = dict(data)
        for key in ("data_dir", "output_dir", "results_dir", "extra_data_dir"):
            if key in copied and copied[key] is not None:
                copied[key] = Path(copied[key])
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in copied.items() if k in known})
