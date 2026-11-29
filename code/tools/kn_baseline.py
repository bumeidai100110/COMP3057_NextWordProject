"""5-gram Kneser-Ney baseline aligned with the LSTM data pipeline.

The tool rebuilds the exact vocabulary, segments and 80/10/10 split through
``nwlm.data.prepare_data``, trains a 5-gram KN model on the same training
stream as the requested LSTM arm, and scores the same word-target positions
that the LSTM evaluator measures. OOV tokens are mapped to ``<unk>`` instead
of being dropped.

Two engines are supported:

* ``kenlm``  : compiled KenLM ``lmplz`` (ARPA) plus ``query`` subprocesses.
* ``python`` : self-contained modified Kneser-Ney interpolated backoff model.

Single-command usage::

    python code/tools/kn_baseline.py --books 8 --split test_id --history 32 \
        --out runs/2026-11-29-kn-baseline/kn_metrics.json

Sweep usage (writes the full metrics and ladder tables)::

    python code/tools/kn_baseline.py --sweep
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.baselines import (  # noqa: E402
    InterpolatedBigram,
    SmoothedUnigram,
    build_baselines,
)
from nwlm.config import Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    PAD_ID,
    UNK_ID,
    prepare_data,
    punctuation_ids,
)

PROJECT_ROOT = _CODE_DIR.parent
RUN_DIR = PROJECT_ROOT / "runs" / "2026-11-29-kn-baseline"
RETRY6_METRICS = (
    PROJECT_ROOT
    / "runs"
    / "2026-11-28-b3-20books-retry6"
    / "results"
    / "both_metrics.json"
)
CANONICAL_METRICS = (
    PROJECT_ROOT / "runs" / "2026-11-24-four-variant" / "results" / "both_metrics.json"
)
CACHE_DIR = PROJECT_ROOT / "data" / "candidates" / "_cache"

CPP_ROOT = Path(os.environ.get("KN_CPP_ROOT", r"D:\Desktop\作业\C++"))
KENLM_BIN_DIR = CPP_ROOT / "build" / "kenlm" / "bin"
LMPLZ_EXE = KENLM_BIN_DIR / "lmplz.exe"
QUERY_EXE = KENLM_BIN_DIR / "query.exe"

ORDER = 5
CONTEXT_LEN = 32
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 20261127
NATURAL_LOG10 = math.log(10.0)
WORD_ENTRY_RE = re.compile(r"^(\S+)=(\d+)\s+(\d+)\s+(-?[0-9.eE+-]+)\s*$")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_extra_train_ids() -> list[int]:
    """Extra book ids used by the 20-book LSTM arm (retry6 run)."""
    payload = json.loads(RETRY6_METRICS.read_text(encoding="utf-8"))
    return [int(x) for x in payload["config"]["extra_train_ids"]]


def build_bundle(books: int):
    """Rebuild the deterministic bundle for the requested data arm."""
    if books == 8:
        cfg = Config()
    elif books == 28:
        cfg = Config(
            extra_train_ids=load_extra_train_ids(),
            extra_data_dir=CACHE_DIR,
        )
    else:
        raise ValueError(f"unsupported books arm: {books}")
    return prepare_data(cfg, download=False, verbose=False)


def lstm_reference(books: int, split: str) -> dict:
    """Word-target LSTM numbers from the existing accepted runs."""
    source = RETRY6_METRICS if books == 28 else CANONICAL_METRICS
    payload = json.loads(source.read_text(encoding="utf-8"))
    subset = payload[split]["subsets"]["word_target"]
    return {
        "ppl": round(float(subset["perplexity"]), 4),
        "n": int(subset["n"]),
        "loss": round(float(subset["loss"]), 6),
        "source": source.as_posix(),
    }


# ---------------------------------------------------------------------------
# Subprocess runner with CPU time and peak RSS accounting
# ---------------------------------------------------------------------------


def run_subprocess(cmd: list[str], input_text: str | None = None) -> dict:
    """Run a command, capturing stdout, wall time, child CPU time and peak RSS."""
    started = time.process_time()
    wall_start = time.time()
    holder = {"rss": 0, "cpu": 0.0}

    proc = psutil.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    import threading

    def _poll() -> None:
        while proc.poll() is None:
            try:
                holder["rss"] = max(holder["rss"], proc.memory_info().rss)
                times = proc.cpu_times()
                holder["cpu"] = times.user + times.system
            except psutil.Error:
                pass
            time.sleep(0.2)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    stdout, stderr = proc.communicate(input=input_text)
    poller.join(timeout=2.0)
    wall_seconds = time.time() - wall_start
    parent_cpu_seconds = time.process_time() - started
    try:
        times = proc.cpu_times()
        child_cpu_seconds = times.user + times.system
        holder["rss"] = max(holder["rss"], proc.memory_info().rss)
    except psutil.Error:
        child_cpu_seconds = holder["cpu"]

    return {
        "exit_code": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "wall_minutes": round(wall_seconds / 60.0, 4),
        "cpu_minutes": round((parent_cpu_seconds + child_cpu_seconds) / 60.0, 4),
        "peak_rss_bytes": int(holder["rss"]),
        "cmd": [str(part) for part in cmd],
    }


# ---------------------------------------------------------------------------
# Pure-Python modified Kneser-Ney engine (fallback)
# ---------------------------------------------------------------------------


class PyModifiedKN:
    """Interpolated modified Kneser-Ney backoff, order 5, pure Python.

    Occurrence counts drive the top-order estimate; lower orders use KN
    continuation counts (number of distinct preceding contexts). Discounts
    are the closed-form Goodman estimates per order, falling back to 0.75.
    """

    def __init__(self, segments, order: int = ORDER, unigram_delta: float = 0.1):
        self.order = order
        self.unigram_delta = unigram_delta
        self.unigram = Counter()
        self.total = 0
        self.occ: dict[int, dict[tuple[int, ...], Counter]] = {
            o: defaultdict(Counter) for o in range(1, order + 1)
        }
        self.cont: dict[int, dict[tuple[int, ...], Counter]] = {
            o: defaultdict(Counter) for o in range(2, order + 1)
        }
        self._seen: dict[int, dict[tuple[int, ...], set[tuple[int, int]]]] = {
            o: defaultdict(set) for o in range(2, order + 1)
        }

        for segment in segments:
            ids = segment.ids
            self.unigram.update(ids)
            self.total += len(ids)
            padded = [PAD_ID] * (order - 1) + ids
            for i in range(order - 1, len(padded)):
                target = padded[i]
                for o in range(1, order + 1):
                    ctx = tuple(padded[i - o + 1 : i])
                    self.occ[o][ctx][target] += 1

        for o in range(2, order + 1):
            for ctx, counter in self.occ[o].items():
                predecessor = ctx[0]
                suffix = ctx[1:]
                for word in counter:
                    pair = (predecessor, word)
                    if pair not in self._seen[o][suffix]:
                        self._seen[o][suffix].add(pair)
                        self.cont[o][suffix][word] += 1

        self.discount: dict[int, float] = {
            o: self._estimate_discount(o) for o in range(2, order + 1)
        }

    def _estimate_discount(self, order: int) -> float:
        n1 = n2 = 0
        for counter in self.occ[order].values():
            for count in counter.values():
                if count == 1:
                    n1 += 1
                elif count == 2:
                    n2 += 1
        if n1 + 2 * n2 == 0:
            return 0.75
        discount = n1 / (n1 + 2 * n2)
        return min(max(discount, 0.0), 0.95)

    def _prob(self, word: int, history: tuple[int, ...], order: int, continuation: bool) -> float:
        if order == 1:
            count = self.unigram.get(word, 0)
            denominator = self.total + self.unigram_delta * (len(self.unigram) + 1)
            return (count + self.unigram_delta) / denominator

        ctx = tuple(history[-(order - 1) :])
        table = self.cont[order] if continuation else self.occ[order]
        counter = table.get(ctx)
        if not counter:
            return self._prob(word, history[1:], order - 1, continuation=True)

        count = counter.get(word, 0)
        denominator = sum(counter.values())
        discount = self.discount[order]
        base = max(count - discount, 0) / denominator
        lambda_weight = discount * len(counter) / denominator
        return base + lambda_weight * self._prob(
            word, history[1:], order - 1, continuation=True
        )

    def log_prob(self, history: list[int], target: int) -> float:
        probability = self._prob(target, tuple(history), self.order, False)
        return math.log(max(probability, 1e-12))


# ---------------------------------------------------------------------------
# KenLM engine wrapper
# ---------------------------------------------------------------------------


class KenLMEngine:
    """Train an ARPA 5-gram with ``lmplz`` and score with the ``query`` binary."""

    def __init__(self, work_dir: Path, order: int = ORDER):
        self.work_dir = work_dir
        self.order = order
        self.arpa: Path | None = None
        self.train_meta: dict = {}

    def train(self, train_segments, vocab, arm_tag: str) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        train_txt = self.work_dir / f"train_{arm_tag}.txt"
        lines = [
            " ".join(vocab.itos[token_id] for token_id in segment.ids)
            for segment in train_segments
        ]
        train_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        self.arpa = self.work_dir / f"model_{arm_tag}.arpa"
        tmp_dir = self.work_dir / "tmp"
        tmp_dir.mkdir(exist_ok=True)
        cmd = [
            str(LMPLZ_EXE),
            "-o",
            str(self.order),
            "--text",
            str(train_txt),
            "--arpa",
            str(self.arpa),
            "-S",
            "256M",
            "-T",
            str(tmp_dir),
            "--discount_fallback",
            "0.5",
            "1",
            "1.5",
            "--skip_symbols",
        ]
        result = run_subprocess(cmd)
        self.train_meta = result
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"lmplz failed ({result['exit_code']}): {result['stderr'][-2000:]}"
            )

    @staticmethod
    def _parse_query_stdout(
        stdout: str, expected_lines: int, history: int
    ) -> list[float]:
        """Return the target log10 probability of the last token per line.

        The KenLM ``query`` binary emits one tab-delimited entry per scored
        token; sentence ``Total:`` markers are unreliable on Windows pipes, so
        lines are reconstructed from the fixed entry count ``history + 1``.
        """
        entries: list[float] = []
        for raw_line in stdout.splitlines():
            for entry in raw_line.split("\t"):
                entry = entry.strip()
                if not entry or entry.startswith("Total:"):
                    continue
                match = WORD_ENTRY_RE.match(entry)
                if match:
                    entries.append(float(match.group(4)))

        per_line = history + 1
        if len(entries) != expected_lines * per_line:
            raise RuntimeError(
                f"query output mismatch: {len(entries)} entries for "
                f"{expected_lines} lines x {per_line} tokens"
            )
        return [
            entries[line * per_line + per_line - 1] for line in range(expected_lines)
        ]

    def score(self, query_lines: list[str], arm_tag: str, split: str, history: int) -> dict:
        assert self.arpa is not None
        cmd = [str(QUERY_EXE), "-n", "-v", "word", str(self.arpa)]
        result = run_subprocess(cmd, input_text="\n".join(query_lines) + "\n")
        target_log10 = self._parse_query_stdout(
            result["stdout"], len(query_lines), history
        )
        target_nats = [prob * NATURAL_LOG10 for prob in target_log10]
        result["target_nats"] = target_nats
        result["tag"] = f"{arm_tag}_{split}_h{history}"
        return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def collect_targets(segments, history: int, punct: set[int]) -> dict:
    """Mirror the LSTM NextWordDataset target positions, last ``history`` tokens."""
    history_list: list[list[int]] = []
    targets: list[int] = []
    is_word: list[bool] = []
    oov_target: list[bool] = []
    context_oov: list[bool] = []

    for segment in segments:
        ids = segment.ids
        for start in range(len(ids) - CONTEXT_LEN):
            target_index = start + CONTEXT_LEN
            target = ids[target_index]
            hist = ids[target_index - history : target_index]
            history_list.append(hist)
            targets.append(target)
            is_word.append(target not in punct)
            oov_target.append(target == UNK_ID)
            context_oov.append(UNK_ID in hist)

    return {
        "history": history_list,
        "targets": targets,
        "is_word": np.asarray(is_word, dtype=bool),
        "oov_target": np.asarray(oov_target, dtype=bool),
        "context_oov": np.asarray(context_oov, dtype=bool),
    }


def bootstrap_ppl(losses: np.ndarray) -> dict:
    """Percentile bootstrap 95% interval over word-target nats, same seed as the
    paired-delta tool."""
    n = losses.size
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicates = np.empty(BOOTSTRAP_ITERATIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_ITERATIONS):
        sample = losses[rng.integers(0, n, n)]
        replicates[index] = math.exp(min(float(sample.mean()), 20.0))
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {
        "method": "percentile bootstrap on word-target nats",
        "iterations": BOOTSTRAP_ITERATIONS,
        "seed": BOOTSTRAP_SEED,
        "ppl_low": round(float(low), 4),
        "ppl_high": round(float(high), 4),
    }


def summarize(losses: np.ndarray, mask: np.ndarray) -> dict:
    word_loss = losses[mask]
    n_word = int(mask.sum())
    mean_loss = float(word_loss.mean())
    ppl = math.exp(min(mean_loss, 20.0))
    interval = bootstrap_ppl(word_loss)
    return {
        "n_word": n_word,
        "mean_loss": round(mean_loss, 6),
        "ppl": round(ppl, 4),
        "ci95": interval,
    }


def evaluate_split(
    segments,
    vocab,
    punct: set[int],
    history: int,
    kn_engine,
    unigram: SmoothedUnigram,
    bigram: InterpolatedBigram,
    arm_tag: str,
    split: str,
    engine_name: str,
) -> dict:
    targets = collect_targets(segments, history, punct)
    target_ids = np.asarray(targets["targets"], dtype=np.int64)
    n_all = int(target_ids.size)

    unigram_loss = np.asarray(
        [-unigram.log_prob(int(t)) for t in target_ids], dtype=np.float64
    )
    bigram_loss = np.asarray(
        [
            -bigram.log_prob(int(history[-1]) if history else PAD_ID, int(target))
            for history, target in zip(targets["history"], target_ids)
        ],
        dtype=np.float64,
    )

    if engine_name == "kenlm":
        query_lines = [
            " ".join([vocab.itos[int(token)] for token in history] + [vocab.itos[int(target)]])
            for history, target in zip(targets["history"], target_ids)
        ]
        score_result = kn_engine.score(query_lines, arm_tag, split, history)
        kn_loss = -np.asarray(score_result["target_nats"], dtype=np.float64)
        score_meta = {
            "score_wall_minutes": score_result["wall_minutes"],
            "score_cpu_minutes": score_result["cpu_minutes"],
            "score_peak_rss_bytes": score_result["peak_rss_bytes"],
            "score_command": score_result["cmd"],
            "score_exit_code": score_result["exit_code"],
        }
    else:
        kn_loss = np.asarray(
            [-kn_engine.log_prob(history, int(target)) for history, target in zip(
                targets["history"], target_ids
            )],
            dtype=np.float64,
        )
        score_meta = {
            "score_wall_minutes": 0.0,
            "score_cpu_minutes": 0.0,
            "score_peak_rss_bytes": 0,
            "score_command": ["python", "PyModifiedKN"],
            "score_exit_code": 0,
        }

    kn_summary = summarize(kn_loss, targets["is_word"])
    uni_summary = summarize(unigram_loss, targets["is_word"])
    bi_summary = summarize(bigram_loss, targets["is_word"])

    oov_target_n = int(targets["oov_target"].sum())
    return {
        "kn": kn_summary,
        "unigram": uni_summary,
        "bigram": bi_summary,
        "n_all": n_all,
        "oov_target": {
            "n": oov_target_n,
            "rate": round(oov_target_n / max(kn_summary["n_word"], 1), 6),
        },
        "context_oov_n": int(targets["context_oov"].sum()),
        "score_meta": score_meta,
    }


# ---------------------------------------------------------------------------
# Sweep orchestration
# ---------------------------------------------------------------------------


def detect_engine(preference: str) -> str:
    if preference == "python":
        return "python"
    if preference == "kenlm":
        if not LMPLZ_EXE.exists() or not QUERY_EXE.exists():
            raise RuntimeError("KenLM binaries requested but not found")
        return "kenlm"
    return "kenlm" if LMPLZ_EXE.exists() and QUERY_EXE.exists() else "python"


def run_arm(books: int, engine_name: str, out_entries: list[dict]) -> dict:
    bundle = build_bundle(books)
    vocab = bundle.vocab
    punct = punctuation_ids(vocab)
    unigram, bigram = build_baselines(bundle.train_segments, vocab.vocab_size)

    arm_tag = "KN-8books" if books == 8 else "KN-28books"
    work_dir = RUN_DIR / f"model_{'8' if books == 8 else '28'}"

    if engine_name == "kenlm":
        engine = KenLMEngine(work_dir, ORDER)
        engine.train(bundle.train_segments, vocab, arm_tag)
        train_meta = engine.train_meta
        model_size = engine.arpa.stat().st_size if engine.arpa else 0
    else:
        started = time.process_time()
        engine = PyModifiedKN(bundle.train_segments, ORDER)
        train_meta = {
            "cpu_minutes": round((time.process_time() - started) / 60.0, 4),
            "wall_minutes": 0.0,
            "peak_rss_bytes": 0,
            "cmd": ["python", "PyModifiedKN"],
            "exit_code": 0,
        }
        model_size = 0

    splits = {
        "test_id": bundle.test_id_segments,
        "test_ood": bundle.test_ood_segments,
    }
    split_stats = bundle.stats["splits"]

    for split_name, segments in splits.items():
        for history in (CONTEXT_LEN, 4):
            result = evaluate_split(
                segments,
                vocab,
                punct,
                history,
                engine,
                unigram,
                bigram,
                arm_tag,
                split_name,
                engine_name,
            )
            split_stat = split_stats[split_name]
            entry = {
                "arm": arm_tag,
                "books": books,
                "split": split_name,
                "history": history,
                "engine": engine_name,
                "order": ORDER,
                "vocab_size": vocab.vocab_size,
                "train_tokens": sum(len(s.ids) for s in bundle.train_segments),
                "kn": result["kn"],
                "unigram": result["unigram"],
                "bigram": result["bigram"],
                "n_all": result["n_all"],
                "oov": {
                    "split_tokens": int(split_stat["tokens"]),
                    "split_oov": int(split_stat["oov"]),
                    "split_oov_rate": round(float(split_stat["oov_rate"]), 6),
                    "target_oov": result["oov_target"],
                    "context_oov_n": result["context_oov_n"],
                },
                "train": {
                    "cpu_minutes": train_meta["cpu_minutes"],
                    "wall_minutes": train_meta["wall_minutes"],
                    "peak_rss_bytes": train_meta["peak_rss_bytes"],
                    "command": train_meta["cmd"],
                    "exit_code": train_meta["exit_code"],
                    "model_size_bytes": int(model_size),
                },
                "score": result["score_meta"],
                "lstm_reference": lstm_reference(books, split_name),
            }
            out_entries.append(entry)

    return {
        "arm": arm_tag,
        "books": books,
        "engine": engine_name,
        "train_tokens": sum(len(s.ids) for s in bundle.train_segments),
        "model_size_bytes": int(model_size),
        "train_cpu_minutes": train_meta["cpu_minutes"],
    }


def build_ladder(entries: list[dict]) -> dict:
    rows = []
    for entry in entries:
        if entry["history"] != CONTEXT_LEN:
            continue
        rows.append(
            {
                "arm": entry["arm"],
                "split": entry["split"],
                "history": entry["history"],
                "unigram_ppl": entry["unigram"]["ppl"],
                "bigram_ppl": entry["bigram"]["ppl"],
                "kn5gram_ppl": entry["kn"]["ppl"],
                "kn5gram_ci95": entry["kn"]["ci95"],
                "lstm_ppl": entry["lstm_reference"]["ppl"],
                "n_word": entry["kn"]["n_word"],
                "kn_minus_lstm_ppl": round(
                    entry["kn"]["ppl"] - entry["lstm_reference"]["ppl"], 4
                ),
            }
        )
    return {
        "metric": "word_target perplexity (non-punctuation targets)",
        "history_note": "KN context is a token stream restricted to the most recent "
        "history tokens; the LSTM consumes a fixed 32-token window. Target positions "
        "and the target set are identical.",
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=int, choices=[8, 28], default=8)
    parser.add_argument("--split", choices=["test_id", "test_ood"], default="test_id")
    parser.add_argument("--history", type=int, choices=[32, 4], default=32)
    parser.add_argument("--engine", choices=["auto", "kenlm", "python"], default="auto")
    parser.add_argument("--out", help="Destination JSON for a single entry.")
    parser.add_argument("--sweep", action="store_true", help="Run every arm/split/history.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine_name = detect_engine(args.engine)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if args.sweep:
        entries: list[dict] = []
        arm_meta = []
        for books in (8, 28):
            arm_meta.append(run_arm(books, engine_name, entries))
        metrics = {
            "meta": {
                "engine": engine_name,
                "order": ORDER,
                "context_len": CONTEXT_LEN,
                "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "cpp_root": str(CPP_ROOT),
                "kenlm_bin_dir": str(KENLM_BIN_DIR),
            },
            "arms": arm_meta,
            "entries": entries,
        }
        metrics_path = RUN_DIR / "kn_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        ladder = build_ladder(entries)
        ladder_path = RUN_DIR / "ladder.json"
        ladder_path.write_text(json.dumps(ladder, indent=2) + "\n", encoding="utf-8")
        print(f"[KN] wrote {metrics_path}")
        print(f"[KN] wrote {ladder_path}")
        return 0

    entries = []
    run_arm(args.books, engine_name, entries)
    entry = next(
        e
        for e in entries
        if e["split"] == args.split and e["history"] == args.history
    )
    out_path = Path(args.out) if args.out else RUN_DIR / "single_entry.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    print(
        f"[KN] {entry['arm']} {args.split} h{args.history}: "
        f"ppl {entry['kn']['ppl']} n={entry['kn']['n_word']}"
    )
    print(f"[KN] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
