"""Data pipeline: download, clean, tokenise, split, vocabulary and datasets."""

from __future__ import annotations

import re
import ssl
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .config import (
    BOOKS,
    TEST_BOOKS,
    TRAIN_BOOKS,
    TRAIN_RATIO,
    VAL_RATIO,
    Book,
    Config,
)
from .errors import DataError

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"'()\-]", re.IGNORECASE)
PUNCT_TOKENS = frozenset(".,!?;:\"'()-")

PROPER_NOUN_STOPLIST = {
    "the",
    "and",
    "but",
    "for",
    "with",
    "from",
    "this",
    "that",
    "these",
    "those",
    "chapter",
    "volume",
    "book",
    "part",
    "project",
    "gutenberg",
    "illustration",
    "london",
    "england",
    "english",
}


@dataclass
class Segment:
    book_id: int
    title: str
    raw: list[str]
    ids: list[int] = field(default_factory=list)


@dataclass
class DataBundle:
    cfg: Config
    vocab: Vocabulary
    train_segments: list[Segment]
    val_segments: list[Segment]
    test_id_segments: list[Segment]
    test_ood_segments: list[Segment]
    proper_noun_ids: set[int]
    stats: dict
    token_counts: torch.Tensor


class Vocabulary:
    def __init__(self, tokens: list[str], min_freq: int = 3):
        counts = Counter(tokens)
        kept = [word for word, count in counts.most_common() if count >= min_freq]
        self.itos = [PAD_TOKEN, UNK_TOKEN] + kept
        self.stoi = {word: idx for idx, word in enumerate(self.itos)}
        self.vocab_size = len(self.itos)
        self.counts = counts
        self.token_counts = torch.zeros(self.vocab_size, dtype=torch.long)
        for word, count in counts.items():
            idx = self.stoi.get(word)
            if idx is not None:
                self.token_counts[idx] = count

    @classmethod
    def from_itos(cls, itos: list[str], token_counts: list[int] | None = None) -> Vocabulary:
        obj = cls.__new__(cls)
        obj.itos = list(itos)
        obj.stoi = {word: idx for idx, word in enumerate(obj.itos)}
        obj.vocab_size = len(obj.itos)
        obj.counts = Counter()
        if token_counts is None:
            obj.token_counts = torch.zeros(obj.vocab_size, dtype=torch.long)
        else:
            obj.token_counts = torch.tensor(token_counts, dtype=torch.long)
        return obj

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(token, UNK_ID) for token in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[idx] for idx in ids]

    def __len__(self) -> int:
        return self.vocab_size


def book_path(book: Book, data_dir: str | Path) -> Path:
    return Path(data_dir) / book.filename


def _book_available(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 10_000


def missing_books(books: tuple[Book, ...], data_dir: str | Path) -> list[Book]:
    return [book for book in books if not _book_available(book_path(book, data_dir))]


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (COMP3057 educational project)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, ssl.SSLError) as first_error:
        context = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                return response.read()
        except Exception as second_error:
            raise DataError(
                f"Could not download {url}: {first_error}. Expected: a reachable "
                "text source. Actual: download failed after the unverified-context "
                "fallback. Next step: check the network/proxy or supply the book "
                "file under the data directory."
            ) from second_error


def download_books(
    books: tuple[Book, ...] = BOOKS,
    data_dir: str | Path = ".",
    force: bool = False,
    verbose: bool = True,
) -> list[Path]:
    paths = []
    for book in books:
        path = book_path(book, data_dir)
        if _book_available(path) and not force:
            if verbose:
                print(f"[Data] Found {path}")
            paths.append(path)
            continue
        if verbose:
            print(f"[Data] Downloading {book.title} ({book.book_id})")
        payload = _download_bytes(book.download_url)
        path.write_bytes(payload)
        if verbose:
            print(f"[Data] Saved {path} ({len(payload):,} bytes)")
        paths.append(path)
    return paths


def clean_gutenberg_text(raw_text: str) -> str:
    start = START_RE.search(raw_text)
    text = raw_text[start.end() :] if start else raw_text

    end = END_RE.search(text)
    if end:
        text = text[: end.start()]

    text = re.sub(r"\[Illustration:[^\]]*\]", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.replace("\ufeff", "").replace("\r", "")
    replacements = {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2013": " - ",
        "\u2014": " - ",
        "\u2026": "...",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _is_sentence_start(tokens: list[str], index: int) -> bool:
    if index == 0:
        return True
    previous = tokens[index - 1]
    if previous in {".", "!", "?"}:
        return True
    return previous in {'"', "'"} and index >= 2 and tokens[index - 2] in {".", "!", "?"}


def tokenize_with_proper_flags(raw_text: str) -> tuple[list[str], list[bool]]:
    cased_tokens = TOKEN_RE.findall(raw_text)
    tokens = [token.lower() for token in cased_tokens]
    flags = []
    for index, token in enumerate(cased_tokens):
        is_capitalised = len(token) >= 2 and token[0].isupper()
        flags.append(
            is_capitalised
            and not _is_sentence_start(cased_tokens, index)
            and tokens[index] not in PROPER_NOUN_STOPLIST
        )
    return tokens, flags


def read_cleaned_book(book: Book, data_dir: str | Path) -> str:
    raw_text = book_path(book, data_dir).read_text(encoding="utf-8", errors="replace")
    return clean_gutenberg_text(raw_text)


def punctuation_ids(vocab: Vocabulary) -> set[int]:
    """Vocabulary ids of punctuation tokens, used for word-only metrics."""
    return {vocab.stoi[token] for token in PUNCT_TOKENS if token in vocab.stoi}


def _truncate(segment: Segment, limit: int | None) -> Segment:
    if limit is None or limit <= 0 or len(segment.raw) <= limit:
        return segment
    return Segment(
        book_id=segment.book_id,
        title=segment.title,
        raw=segment.raw[:limit],
    )


def _build_segments(cfg: Config, data_dir: str | Path) -> tuple[list[Segment], ...]:
    train_segments: list[Segment] = []
    val_segments: list[Segment] = []
    test_id_segments: list[Segment] = []
    test_ood_segments: list[Segment] = []

    if cfg.smoke_test:
        train_limit = cfg.max_train_tokens or 20_000
        eval_limit = cfg.max_eval_tokens or 5_000
    else:
        train_limit = cfg.max_train_tokens
        eval_limit = cfg.max_eval_tokens

    for book in TRAIN_BOOKS:
        cleaned = read_cleaned_book(book, data_dir)
        tokens = tokenize(cleaned)
        total = len(tokens)
        train_end = int(total * TRAIN_RATIO)
        val_end = int(total * (TRAIN_RATIO + VAL_RATIO))
        train_segments.append(
            _truncate(Segment(book.book_id, book.title, tokens[:train_end]), train_limit)
        )
        val_segments.append(
            _truncate(Segment(book.book_id, book.title, tokens[train_end:val_end]), eval_limit)
        )
        test_id_segments.append(
            _truncate(Segment(book.book_id, book.title, tokens[val_end:]), eval_limit)
        )

    for book in TEST_BOOKS:
        cleaned = read_cleaned_book(book, data_dir)
        tokens = tokenize(cleaned)
        test_ood_segments.append(_truncate(Segment(book.book_id, book.title, tokens), eval_limit))

    return train_segments, val_segments, test_id_segments, test_ood_segments


def _extra_train_segments(cfg: Config, data_dir: str | Path) -> list[Segment]:
    """Training-only segments for the B3 data arm.

    The canonical split of the eight base books is untouched: this function only
    appends the first 80 % of each extra book to the training stream, and never
    contributes validation or test material. The vocabulary is built elsewhere
    from the base books alone, so an extra book brings text, not new labels.
    """
    if not cfg.extra_train_ids:
        return []
    extra_dir = Path(cfg.extra_data_dir) if cfg.extra_data_dir else Path(data_dir)
    train_limit = (cfg.max_train_tokens or 20_000) if cfg.smoke_test else cfg.max_train_tokens
    segments: list[Segment] = []
    for book_id in cfg.extra_train_ids:
        path = extra_dir / f"pg{book_id}.txt"
        if not path.exists():
            raise DataError(
                f"extra training book pg{book_id}.txt is not in "
                f"{extra_dir.as_posix()}. Expected: an existing plain-text file. "
                f"Actual: missing path {path.as_posix()}. Next step: place the "
                "book under the extra data directory or remove its id from "
                "extra_train_ids."
            )
        cleaned = clean_gutenberg_text(path.read_text(encoding="utf-8", errors="replace"))
        tokens = tokenize(cleaned)
        train_end = int(len(tokens) * TRAIN_RATIO)
        segments.append(
            _truncate(
                Segment(int(book_id), f"extra pg{book_id}", tokens[:train_end]),
                train_limit,
            )
        )
    return segments


def _collect_proper_nouns(data_dir: str | Path) -> set[str]:
    """Types that are capitalised in at least 90% of their occurrences.

    Only the training slice of each training book is scanned, so the flags cannot
    leak capitalisation evidence from the validation or Test-ID windows. A
    type-level ratio, rather than a single mid-sentence capital, keeps common
    adverbs such as "about" or "absolutely" out of the proper-noun subset.
    """
    capitalised: Counter = Counter()
    total: Counter = Counter()
    for book in TRAIN_BOOKS:
        cleaned = read_cleaned_book(book, data_dir)
        tokens, flags = tokenize_with_proper_flags(cleaned)
        train_cut = int(len(tokens) * TRAIN_RATIO)
        for token, flag in zip(tokens[:train_cut], flags[:train_cut], strict=True):
            total[token] += 1
            if flag:
                capitalised[token] += 1
    return {
        token for token, count in total.items() if count >= 1 and capitalised[token] / count >= 0.9
    }


def _oov_stats(segments: list[Segment], vocab: Vocabulary) -> dict:
    total = 0
    oov = 0
    for segment in segments:
        total += len(segment.ids)
        oov += sum(1 for token in segment.raw if token not in vocab.stoi)
    return {
        "tokens": total,
        "oov": oov,
        "oov_rate": oov / total if total else 0.0,
    }


def prepare_data(cfg: Config, download: bool = False, verbose: bool = True) -> DataBundle:
    if download:
        download_books(BOOKS, cfg.data_dir, verbose=verbose)

    missing = missing_books(BOOKS, cfg.data_dir)
    if missing:
        lines = ["[Data] Missing books:"]
        for book in missing:
            lines.append(f"  - {book.title} ({book.book_id}): {book.download_url}")
        lines.append("Run with --download or download these files into the data directory.")
        raise DataError("\n".join(lines))

    base_train_segments, val_segments, test_id_segments, test_ood_segments = _build_segments(
        cfg, cfg.data_dir
    )
    extra_segments = _extra_train_segments(cfg, cfg.data_dir)
    train_segments = base_train_segments + extra_segments

    base_train_tokens = [token for segment in base_train_segments for token in segment.raw]
    vocab = Vocabulary(base_train_tokens, min_freq=cfg.min_freq)

    for segments in (train_segments, val_segments, test_id_segments, test_ood_segments):
        for segment in segments:
            segment.ids = vocab.encode(segment.raw)

    proper_types = _collect_proper_nouns(cfg.data_dir)
    proper_noun_ids = {vocab.stoi[word] for word in proper_types if word in vocab.stoi}

    stats = {
        "books": [
            {
                "book_id": book.book_id,
                "title": book.title,
                "author": book.author,
                "role": book.role,
                "url": book.page_url,
                "plain_text": book.download_url,
            }
            for book in BOOKS
        ],
        "download_date": "2026-10-25",
        "context_len": cfg.context_len,
        "min_freq": cfg.min_freq,
        "vocab_size": vocab.vocab_size,
        "proper_noun_types": len(proper_types),
        "proper_noun_in_vocab": len(proper_noun_ids),
        "splits": {
            "train": {
                "tokens": sum(len(s.ids) for s in train_segments),
                "books": len(train_segments),
            },
            "val": _oov_stats(val_segments, vocab),
            "test_id": _oov_stats(test_id_segments, vocab),
            "test_ood": _oov_stats(test_ood_segments, vocab),
        },
        "extra_train": {
            "books": len(extra_segments),
            "tokens": sum(len(s.raw) for s in extra_segments),
            "ids": [int(book_id) for book_id in (cfg.extra_train_ids or [])],
        },
    }

    if verbose:
        print(f"[Data] Vocabulary: {vocab.vocab_size:,} types (min_freq={cfg.min_freq})")
        for name in ("train", "val", "test_id", "test_ood"):
            split = stats["splits"][name]
            if "oov_rate" in split:
                print(
                    f"[Data] {name:>7}: {split['tokens']:,} tokens, "
                    f"OOV {split['oov']:,} ({100 * split['oov_rate']:.2f}%)"
                )
            else:
                print(f"[Data] {name:>7}: {split['tokens']:,} tokens")

    return DataBundle(
        cfg=cfg,
        vocab=vocab,
        train_segments=train_segments,
        val_segments=val_segments,
        test_id_segments=test_id_segments,
        test_ood_segments=test_ood_segments,
        proper_noun_ids=proper_noun_ids,
        stats=stats,
        token_counts=vocab.token_counts,
    )


class NextWordDataset(Dataset):
    def __init__(self, segments: list[Segment], context_len: int, return_raw: bool = False):
        self.segments = segments
        self.context_len = context_len
        self.return_raw = return_raw
        self.index: list[tuple[int, int]] = []
        for segment_index, segment in enumerate(segments):
            for start in range(len(segment.ids) - context_len):
                self.index.append((segment_index, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        segment_index, start = self.index[item]
        segment = self.segments[segment_index]
        context = segment.ids[start : start + self.context_len]
        target = segment.ids[start + self.context_len]
        context_tensor = torch.tensor(context, dtype=torch.long)
        target_tensor = torch.tensor(target, dtype=torch.long)
        if not self.return_raw:
            return context_tensor, target_tensor
        return (
            context_tensor,
            target_tensor,
            segment.raw[start + self.context_len],
            " ".join(segment.raw[start : start + self.context_len]),
            segment.book_id,
        )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator if shuffle else None,
    )


def describe_segments(segments: list[Segment]) -> str:
    lines = []
    for segment in segments:
        lines.append(f"  {segment.book_id:>5} {segment.title:<28} {len(segment.raw):>9,} tokens")
    return "\n".join(lines)
