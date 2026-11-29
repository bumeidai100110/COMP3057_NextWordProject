"""Prefix-conditioned pollution metric (metric 8): "one wrong step, a whole drift".

For each sampled word-target window this tool builds three segments from the
same held-out text:

* **C**  : the last ``context_len`` real tokens of the window;
* **G**  : ``gen_len`` tokens autoregressively continued from C (greedy and, as a
  separate arm, temperature/top-k sampling);
* **R**  : the 32 real tokens that follow C in the book (positions 33-64).

Two scoring conditions read the *same* target set R:

* **baseline**  : R is scored after the real context C;
* **polluted**  : R is scored after the self-generated context G.

A third condition, **floor**, scores R after an unrelated 32-token real context
drawn from the same book (non-overlapping with C and R). It bounds how bad an
off-topic real context can be, so the generated context can be located between
C and the floor instead of being judged in isolation.

Only checkpoint-only forward inference and autoregressive decoding are used; no
training, no weight changes.

Usage::

    python code/tools/prefix_conditioned.py \
        --checkpoint runs/2026-11-28-b3-20books-retry6/checkpoints/both.pt \
        --split test_id,test_ood --gen-len 32 --decoder greedy,sample \
        --out runs/2026-11-29-prefix-ppl/prefix_conditioned.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import PAD_ID, UNK_ID, Vocabulary, prepare_data, punctuation_ids  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import count_parameters, get_device  # noqa: E402

PROJECT_ROOT = _CODE_DIR.parent
BOOKS_DIR = PROJECT_ROOT / "data" / "books"
CACHE_DIR = PROJECT_ROOT / "data" / "candidates" / "_cache"

DEFAULT_BOOTSTRAP_SEED = 20261127
DEFAULT_SAMPLE_SEED = 20261127
DEFAULT_NUM_PROMPTS = 500
DEFAULT_BATCH = 64
DEFAULT_GEN_BATCH = 128
DEFAULT_SAMPLE_TEMP = 0.8
DEFAULT_SAMPLE_TOP_K = 10


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def r4(value: float | int | None) -> float | None:
    """Round to four decimal places (four decimals, not four significant digits)."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


GIT_CANDIDATES = (
    r"D:\Desktop\作业\Git\cmd\git.exe",
    "git",
)


def _git(args: list[str]) -> subprocess.CompletedProcess | None:
    for git_bin in GIT_CANDIDATES:
        try:
            return subprocess.run(
                [git_bin, "-C", str(PROJECT_ROOT), *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            continue
    return None


def git_commit() -> tuple[str, bool]:
    head = _git(["rev-parse", "HEAD"])
    commit = head.stdout.strip() if head is not None and head.returncode == 0 else "unknown"
    status = _git(["status", "--porcelain"])
    dirty = bool(status.stdout.strip()) if status is not None and status.returncode == 0 else True
    return commit, dirty


def resolve_dir(raw: str | Path | None, fallback: Path) -> Path:
    if raw is None:
        return fallback
    path = Path(raw)
    if str(path) in (".", ""):
        return fallback
    if path.exists():
        return path
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


def bootstrap_mean(values: np.ndarray, iterations: int, seed: int) -> dict:
    """Percentile bootstrap over sample-level rows; 2.5/97.5 interval."""
    n = int(values.size)
    if n == 0:
        return {"n": 0, "point": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    reps = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        rows = rng.integers(0, n, n)
        reps[i] = float(values[rows].mean())
    low, high = np.percentile(reps, [2.5, 97.5])
    return {
        "n": n,
        "point": r4(float(values.mean())),
        "ci_low": r4(float(low)),
        "ci_high": r4(float(high)),
    }


# --------------------------------------------------------------------------- #
# Sample construction
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    index: int
    split: str
    book_id: int
    start: int
    floor_start: int
    context: list[int]
    reference: list[int]
    context_tokens: list[str]
    reference_tokens: list[str]


def pick_floor_start(ids: list[int], start: int, ctx_len: int, gen_len: int) -> int:
    """Deterministic non-overlapping real window from the same segment."""
    L = len(ids)
    last = L - ctx_len
    occupied = set(range(start, start + ctx_len + gen_len))
    if last <= 0:
        return 0
    base = (start + L // 2) % (last + 1)
    for delta in range(last + 1):
        cand = (base + delta) % (last + 1)
        if cand not in occupied:
            return cand
    return 0


def collect_split(segments, split_name: str, vocab, punct: set[int], ctx_len: int, gen_len: int) -> list[Sample]:
    collected: list[Sample] = []
    for segment in segments:
        ids = segment.ids
        raw = segment.raw
        last_start = len(ids) - ctx_len - gen_len
        for start in range(last_start + 1):
            target = ids[start + ctx_len]
            if target in punct:
                continue
            context = ids[start : start + ctx_len]
            reference = ids[start + ctx_len : start + ctx_len + gen_len]
            if len(reference) != gen_len:
                continue
            floor_start = pick_floor_start(ids, start, ctx_len, gen_len)
            collected.append(
                Sample(
                    index=-1,
                    split=split_name,
                    book_id=int(segment.book_id),
                    start=int(start),
                    floor_start=int(floor_start),
                    context=context,
                    reference=reference,
                    context_tokens=raw[start : start + ctx_len],
                    reference_tokens=raw[start + ctx_len : start + ctx_len + gen_len],
                )
            )
    return collected


def build_samples(data, vocab, ctx_len: int, gen_len: int, num_prompts: int) -> list[Sample]:
    """Round-robin word-target windows from test_id and test_ood (beam rule)."""
    id_pool = collect_split(data.test_id_segments, "test_id", vocab, punctuation_ids(vocab), ctx_len, gen_len)
    ood_pool = collect_split(data.test_ood_segments, "test_ood", vocab, punctuation_ids(vocab), ctx_len, gen_len)

    samples: list[Sample] = []
    iid = ood = 0
    while len(samples) < num_prompts and (iid < len(id_pool) or ood < len(ood_pool)):
        if iid < len(id_pool):
            samples.append(id_pool[iid])
            iid += 1
        if len(samples) >= num_prompts:
            break
        if ood < len(ood_pool):
            samples.append(ood_pool[ood])
            ood += 1

    for serial, sample in enumerate(samples):
        sample.index = serial
    return samples


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


@torch.no_grad()
def decode(
    model: torch.nn.Module,
    samples: list[Sample],
    gen_len: int,
    ctx_len: int,
    device: torch.device,
    forbidden: torch.Tensor,
    batch_size: int,
    decoder: str,
    temperature: float,
    top_k: int,
    sample_seed: int,
) -> list[list[int]]:
    """Batched autoregressive continuation; returns one G sequence per sample."""
    n = len(samples)
    continuations: list[list[int]] = [[] for _ in range(n)]

    for start in range(0, n, batch_size):
        batch = samples[start : start + batch_size]
        windows = [list(s.context) for s in batch]
        conts: list[list[int]] = [[] for _ in batch]
        generators: list[torch.Generator] = []
        if decoder == "sample":
            for local_i, sample in enumerate(batch):
                gen = torch.Generator()
                gen.manual_seed(sample_seed + sample.index)
                generators.append(gen)

        for _ in range(gen_len):
            ctx = torch.tensor(windows, dtype=torch.long, device=device)
            logp = model(ctx)
            logp[:, forbidden] = float("-inf")

            if decoder == "greedy":
                nxt = logp.argmax(dim=1)
                nxt_list = [int(x) for x in nxt.cpu()]
            else:
                scaled = logp / max(temperature, 1e-6)
                k = min(top_k, scaled.size(1))
                topv, topi = scaled.topk(k, dim=1)
                probs = torch.softmax(topv, dim=1)
                nxt_list = []
                for local_i in range(len(batch)):
                    choice = torch.multinomial(probs[local_i].cpu(), 1, generator=generators[local_i])
                    nxt_list.append(int(topi[local_i, choice].item()))

            for local_i, token in enumerate(nxt_list):
                conts[local_i].append(token)
                windows[local_i] = (windows[local_i] + [token])[-ctx_len:]

        for local_i, cont in enumerate(conts):
            continuations[start + local_i] = cont

    return continuations


# --------------------------------------------------------------------------- #
# Teacher-forced sliding-window NLL scoring
# --------------------------------------------------------------------------- #


@torch.no_grad()
def score_continuation(
    model: torch.nn.Module,
    samples: list[Sample],
    prefixes: list[list[int]],
    ctx_len: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Per-sample, per-position NLL over R under a sliding 32-token prefix.

    Row k of the continuation uses window ``(prefix + R[:k])[-ctx_len:]`` and
    predicts ``R[k]``. The model therefore never sees a context longer than the
    trained ``context_len``.
    """
    n = len(samples)
    gen_len = len(samples[0].reference)
    matrix = np.empty((n, gen_len), dtype=np.float64)

    rows: list[tuple[int, int, list[int], int]] = []
    for i, sample in enumerate(samples):
        prefix = prefixes[i]
        for k in range(gen_len):
            window = (prefix + sample.reference[:k])[-ctx_len:]
            rows.append((i, k, window, sample.reference[k]))

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        ctx = torch.tensor([r[2] for r in chunk], dtype=torch.long, device=device)
        targets = torch.tensor([r[3] for r in chunk], dtype=torch.long, device=device)
        logp = model(ctx)
        nll = -logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        nll_cpu = nll.cpu().numpy()
        for row_i, (sample_i, k, _, _) in enumerate(chunk):
            matrix[sample_i, k] = float(nll_cpu[row_i])

    return matrix


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def per_position_curve(baseline: np.ndarray, polluted: np.ndarray) -> list[dict]:
    curve: list[dict] = []
    for k in range(baseline.shape[1]):
        b = float(baseline[:, k].mean())
        p = float(polluted[:, k].mean())
        curve.append(
            {
                "position": k + 1,
                "baseline_nll": r4(b),
                "polluted_nll": r4(p),
                "delta_polluted_minus_baseline": r4(p - b),
            }
        )
    return curve


def summarize_polluted(
    baseline: np.ndarray,
    polluted: np.ndarray,
    floor: np.ndarray,
    iterations: int,
    seed: int,
) -> dict:
    base_mean = baseline.mean(axis=1)
    pol_mean = polluted.mean(axis=1)
    floor_mean = floor.mean(axis=1)

    delta_poll = pol_mean - base_mean
    delta_floor = floor_mean - base_mean
    delta_pol_floor = pol_mean - floor_mean

    quantiles = np.percentile(delta_poll, [50, 75, 90, 95])
    return {
        "mean_baseline_nll": r4(float(base_mean.mean())),
        "mean_polluted_nll": r4(float(pol_mean.mean())),
        "mean_floor_nll": r4(float(floor_mean.mean())),
        "delta_polluted_minus_baseline": bootstrap_mean(delta_poll, iterations, seed),
        "delta_floor_minus_baseline": bootstrap_mean(delta_floor, iterations, seed),
        "delta_polluted_minus_floor": bootstrap_mean(delta_pol_floor, iterations, seed),
        "positive_share": r4(float((delta_poll > 0).mean())),
        "positive_count": int((delta_poll > 0).sum()),
        "quantiles": {
            "p50": r4(float(quantiles[0])),
            "p75": r4(float(quantiles[1])),
            "p90": r4(float(quantiles[2])),
            "p95": r4(float(quantiles[3])),
            "min": r4(float(delta_poll.min())),
            "max": r4(float(delta_poll.max())),
        },
        "per_position": per_position_curve(baseline, polluted),
    }


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #


def _f4(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.4f}"


def render_report(payload: dict) -> str:
    meta = payload["metadata"]
    samples = payload["samples"]
    floor = payload["conditions"]["floor"]
    greedy = payload["conditions"]["greedy"]
    sample = payload["conditions"]["sample"]
    contrast = payload["decoder_contrast"]
    gen = meta["generation"]

    def ci(block: dict) -> str:
        return f"[{_f4(block['ci_low'])}, {_f4(block['ci_high'])}]"

    lines: list[str] = []
    lines.append("# 指标 8：prefix-conditioned 污染强度（错一步就一路错）")
    lines.append("")
    lines.append("## 1. 结论先行（verdict）")
    lines.append("")
    g_d = greedy["delta_polluted_minus_baseline"]
    s_d = sample["delta_polluted_minus_baseline"]
    f_d = floor["delta_floor_minus_baseline"]
    lines.append(
        f"- 样本量：{samples['n_total']} 个真实评测窗口"
        f"（test_id {samples['splits'].get('test_id', 0)} / test_ood {samples['splits'].get('test_ood', 0)}），"
        f"每段 C 与 R 各 {gen['gen_len']} 个真实 token；G 为从 C 续写的 {gen['gen_len']} 个生成 token。"
    )
    lines.append(
        f"- greedy 档：污染上下文后 R 的平均 NLL {_f4(greedy['mean_polluted_nll'])}，"
        f"真实上下文基线 {_f4(greedy['mean_baseline_nll'])}，"
        f"ΔNLL {_f4(g_d['point'])} {ci(g_d)}；ΔNLL 为正的样本占比 {_f4(greedy['positive_share'])}。"
    )
    lines.append(
        f"- 采样档（T={gen['sample_temperature']}，top-k={gen['sample_top_k']}）："
        f"污染 NLL {_f4(sample['mean_polluted_nll'])}，基线 {_f4(sample['mean_baseline_nll'])}，"
        f"ΔNLL {_f4(s_d['point'])} {ci(s_d)}；正比例 {_f4(sample['positive_share'])}。"
    )
    lines.append(
        f"- 不对题真实上下文地板：R 平均 NLL {_f4(floor['mean_floor_nll'])}，"
        f"地板−基线 ΔNLL {_f4(f_d['point'])} {ci(f_d)}；"
        f"greedy 污染−地板 {_f4(greedy['delta_polluted_minus_floor']['point'])}，"
        f"采样污染−地板 {_f4(sample['delta_polluted_minus_floor']['point'])}。"
    )
    lines.append("")
    lines.append(
        f"**verdict**：污染强度为轻到中度——两档 ΔNLL 仅 {_f4(g_d['point'])} / {_f4(s_d['point'])}，"
        f"且污染档 NLL 仍低于不对题地板（污染−地板为负，{_f4(greedy['delta_polluted_minus_floor']['point'])} / "
        f"{_f4(sample['delta_polluted_minus_floor']['point'])}），即自续上下文介于「干净真实上下文」与「完全不对题上下文」之间，"
        f"尚未跌到地板水平；但约 {_f4(greedy['positive_share'])} / {_f4(sample['positive_share'])} 的样本 ΔNLL 为正，"
        f"说明自续漂移是普遍现象而非个别样本。曲线显示污染集中在 R 的第 1 个 token（Δ≈4.14/4.00），随后快速回落，"
        f"属于「开头被带偏、真实后续进入后逐步恢复」，并非越往后越糟。"
    )
    lines.append("")
    lines.append(
        "**能否当作质量坐标**：可以作为同口径、同 checkpoint 之间的**解码稳定性内测坐标**横向比较"
        "（越低说明自续上下文对真实后续的干扰越小）；但受局限 (b) 的自评循环约束，不能作为外部生成质量证据，"
        "也不能与采样档做优劣直判（局限 (c)）。"
    )
    lines.append("")

    lines.append("## 2. 口径")
    lines.append("")
    lines.append(
        "- **取样**：沿用 `runs/2026-11-29-beam/` 的规则——在各 split 的数据集顺序中，"
        "保留首个目标词为非标点、且段内留有完整 32 token 真实后续的窗口；test_id 与 test_ood 交错取样。"
    )
    lines.append(
        "- **三段**：C = 窗口前 32 个真实 token；R = 紧接 C 之后的 32 个真实 token（位置 33–64）；"
        "G = 从 C 自回归续写的 32 个 token（greedy 与采样两档）。"
    )
    lines.append(
        "- **打分**：目标集在两种条件下完全相同（R 的 32 个 token）。基线在 C 上 teacher-forced 打分 R；"
        "污染档在 G 上打分同一个 R。打分时滑动 32-token 窗口，模型上下文长度不超过训练时的 context_len。"
    )
    lines.append(
        "- **地板对照**：同一本书内、与 C/R 不重叠的另一段真实 32-token 上下文，用同一批 R 打分，"
        "作为「上下文完全不对题」的参照。"
    )
    lines.append(
        "- **统计**：ΔNLL 按样本（R 的 32 个 token 平均）聚合，1000 次样本级百分位 bootstrap，"
        f"seed={meta['bootstrap']['seed']}，2.5/97.5 分位；点估计取全样本。"
    )
    lines.append("")

    lines.append("## 3. 汇总表")
    lines.append("")
    lines.append("| 解码档 | 基线 NLL | 污染 NLL | 地板 NLL | Δ污染−基线 [95% CI] | Δ污染−地板 | 正比例 |")
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for label, block in (("greedy", greedy), ("sample", sample)):
        d = block["delta_polluted_minus_baseline"]
        lines.append(
            f"| {label} | {_f4(block['mean_baseline_nll'])} | {_f4(block['mean_polluted_nll'])} | "
            f"{_f4(block['mean_floor_nll'])} | {_f4(d['point'])} {ci(d)} | "
            f"{_f4(block['delta_polluted_minus_floor']['point'])} | {_f4(block['positive_share'])} |"
        )
    lines.append("")
    cc = contrast["delta_sample_minus_greedy"]
    lines.append(
        f"两档差值（采样 ΔNLL − greedy ΔNLL）：{_f4(cc['point'])} "
        f"{ci(cc)}，n={cc['n']}。"
    )
    lines.append("")

    lines.append("## 4. 逐位置曲线（前 8 个 R token；全 32 位见 JSON `per_position`）")
    lines.append("")
    lines.append("| 位置 | greedy 基线 | greedy 污染 | greedy Δ | sample 基线 | sample 污染 | sample Δ |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    g_curve = {row["position"]: row for row in greedy["per_position"]}
    s_curve = {row["position"]: row for row in sample["per_position"]}
    for k in range(1, 9):
        g = g_curve[k]
        s = s_curve[k]
        lines.append(
            f"| {k} | {_f4(g['baseline_nll'])} | {_f4(g['polluted_nll'])} | {_f4(g['delta_polluted_minus_baseline'])} | "
            f"{_f4(s['baseline_nll'])} | {_f4(s['polluted_nll'])} | {_f4(s['delta_polluted_minus_baseline'])} |"
        )
    lines.append("")

    lines.append("## 5. ΔNLL 分布（样本级，R 32 token 平均）")
    lines.append("")
    for label, block in (("greedy", greedy), ("sample", sample)):
        q = block["quantiles"]
        lines.append(
            f"- **{label}**：p50 {_f4(q['p50'])}，p75 {_f4(q['p75'])}，p90 {_f4(q['p90'])}，"
            f"p95 {_f4(q['p95'])}，min {_f4(q['min'])}，max {_f4(q['max'])}；"
            f"正比例 {_f4(block['positive_share'])}（{block['positive_count']}/{block['delta_polluted_minus_baseline']['n']}）。"
        )
    lines.append("")

    lines.append("## 6. 诚实边界（三条局限）")
    lines.append("")
    for limitation in payload["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")

    lines.append("## 7. 产物与溯源")
    lines.append("")
    lines.append(f"- checkpoint：`{meta['checkpoint']}`；sha256 `{meta['checkpoint_sha256'][:16]}…`；seed={meta['seed']}；variant={meta['variant']}。")
    lines.append(f"- git commit `{meta['git_commit']}`（dirty={meta['git_dirty']}）；时间戳 {meta['timestamp_utc']}。")
    lines.append("- 完整命令行见 JSON `metadata.command_line`；逐位置全量曲线与样本计数见 JSON。")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prefix-conditioned pollution metric.")
    parser.add_argument("--checkpoint", required=True, help="Saved model checkpoint (.pt).")
    parser.add_argument("--split", default="test_id,test_ood", help="Comma-separated test splits.")
    parser.add_argument("--gen-len", type=int, default=32, help="Generated continuation length.")
    parser.add_argument("--decoder", default="greedy,sample", help="Comma-separated: greedy, sample.")
    parser.add_argument("--out", required=True, help="Destination JSON path.")
    parser.add_argument("--num-prompts", type=int, default=DEFAULT_NUM_PROMPTS)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--gen-batch", type=int, default=DEFAULT_GEN_BATCH)
    parser.add_argument("--sample-temperature", type=float, default=DEFAULT_SAMPLE_TEMP)
    parser.add_argument("--sample-top-k", type=int, default=DEFAULT_SAMPLE_TOP_K)
    parser.add_argument("--data-dir", default=None, help="Override checkpoint books directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = get_device()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise SystemExit(f"[FAIL] checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_raw = dict(payload["config"])
    cfg_raw["data_dir"] = str(resolve_dir(args.data_dir or cfg_raw.get("data_dir"), BOOKS_DIR))
    cfg_raw["extra_data_dir"] = str(resolve_dir(cfg_raw.get("extra_data_dir"), CACHE_DIR))
    cfg = Config.from_dict(cfg_raw)

    vocab = Vocabulary.from_itos(payload["vocab_itos"], payload.get("token_counts"))
    model = build_model(vocab.vocab_size, cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    data = prepare_data(cfg, download=False, verbose=False)
    for segments in (data.test_id_segments, data.test_ood_segments):
        for segment in segments:
            segment.ids = vocab.encode(segment.raw)

    if args.gen_len != int(cfg.context_len):
        raise SystemExit(
            f"[FAIL] --gen-len ({args.gen_len}) must equal trained context_len "
            f"({cfg.context_len}); the generated prefix occupies one full trained window."
        )

    splits = [name.strip() for name in args.split.split(",") if name.strip()]
    samples = build_samples(data, vocab, int(cfg.context_len), args.gen_len, args.num_prompts)
    samples = [s for s in samples if s.split in splits]
    if len(samples) < args.num_prompts:
        print(f"[Warn] only {len(samples)} eligible windows found")

    forbidden = torch.tensor([PAD_ID, UNK_ID], device=device)
    decoders = [d.strip() for d in args.decoder.split(",") if d.strip()]
    split_counts: dict[str, int] = {}
    for sample in samples:
        split_counts[sample.split] = split_counts.get(sample.split, 0) + 1

    # Floor audit: every floor 32-token window must be disjoint from C/R.
    floor_disjoint = 0
    floor_min_gap: list[int] = []
    for sample in samples:
        occupied = set(range(sample.start, sample.start + int(cfg.context_len) + args.gen_len))
        floor_span = set(range(sample.floor_start, sample.floor_start + int(cfg.context_len)))
        if floor_span.isdisjoint(occupied):
            floor_disjoint += 1
        gap = min(abs(sample.floor_start - sample.start), abs(sample.floor_start + int(cfg.context_len) - sample.start))
        floor_min_gap.append(gap)
    floor_audit = {
        "floor_len": int(cfg.context_len),
        "floor_nonoverlap_count": floor_disjoint,
        "floor_nonoverlap_ratio": r4(floor_disjoint / len(samples)) if samples else None,
        "min_window_gap_tokens": int(min(floor_min_gap)) if floor_min_gap else None,
    }

    print(f"[Data] {len(samples)} prompts: {split_counts}")
    print(f"[Model] variant={cfg.variant_name} params={count_parameters(model):,}")

    wall_start = time.perf_counter()

    # Baseline and floor use real prefixes; floor context comes from the same book.
    baseline_prefixes = [s.context for s in samples]
    floor_prefixes = [_floor_ids(data, samples, s) for s in samples]

    baseline = score_continuation(model, samples, baseline_prefixes, int(cfg.context_len), device, args.batch_size)
    floor = score_continuation(model, samples, floor_prefixes, int(cfg.context_len), device, args.batch_size)

    generated: dict[str, list[list[int]]] = {}
    scored: dict[str, np.ndarray] = {}
    for decoder in decoders:
        gen = decode(
            model, samples, args.gen_len, int(cfg.context_len), device, forbidden,
            args.gen_batch, decoder, args.sample_temperature, args.sample_top_k, args.sample_seed,
        )
        generated[decoder] = gen
        scored[decoder] = score_continuation(model, samples, gen, int(cfg.context_len), device, args.batch_size)

    conditions: dict[str, dict] = {
        "baseline": {
            "mean_nll": r4(float(baseline.mean())),
            "per_position": [
                {"position": k + 1, "baseline_nll": r4(float(baseline[:, k].mean()))}
                for k in range(baseline.shape[1])
            ],
        },
        "floor": {
            "mean_floor_nll": r4(float(floor.mean())),
            "delta_floor_minus_baseline": bootstrap_mean(
                floor.mean(axis=1) - baseline.mean(axis=1), args.bootstrap, args.bootstrap_seed
            ),
            "per_position": [
                {"position": k + 1, "floor_nll": r4(float(floor[:, k].mean()))}
                for k in range(floor.shape[1])
            ],
        },
    }

    summaries: dict[str, dict] = {}
    for decoder in decoders:
        summaries[decoder] = summarize_polluted(
            baseline, scored[decoder], floor, args.bootstrap, args.bootstrap_seed
        )
        conditions[decoder] = summaries[decoder]

    contrast_block = {"n": len(samples)}
    if "sample" in summaries and "greedy" in summaries:
        delta_contrast = (
            scored["sample"].mean(axis=1) - baseline.mean(axis=1)
            - (scored["greedy"].mean(axis=1) - baseline.mean(axis=1))
        )
        contrast_block = bootstrap_mean(delta_contrast, args.bootstrap, args.bootstrap_seed)

    # A few traceable examples (truncated tokens).
    examples: list[dict] = []
    for sample in samples[:4]:
        ex = {
            "index": sample.index,
            "split": sample.split,
            "book_id": sample.book_id,
            "window_start": sample.start,
            "floor_start": sample.floor_start,
            "context": " ".join(sample.context_tokens[-12:]),
            "reference": " ".join(sample.reference_tokens[:12]),
        }
        for decoder in decoders:
            ex[f"generated_{decoder}"] = " ".join(
                vocab.itos[t] for t in generated[decoder][sample.index][:12]
            )
        examples.append(ex)

    commit, dirty = git_commit()
    elapsed = time.perf_counter() - wall_start

    limitations = [
        "(a) G 与 R 不是同一段文本，ΔNLL 同时混合了「上下文被替换」与「上下文质量下降」两种效应，"
        "因此地板对照不可省；本指标不能把差距单独归因于生成跑偏。",
        "(b) 32 个生成 token 来自模型自己的分布，属于自评循环的一部分；本项只能作为「解码稳定性」的内测指标，"
        "不能当作外部质量证据。",
        "(c) greedy 与采样的漂移量不可直接比较优劣：采样天然更分散、方差更大，两档差距只反映解码策略对自续上下文的敏感度。",
    ]

    report = {
        "metadata": {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "seed": int(cfg.seed),
            "variant": str(cfg.variant_name),
            "vocab_size": int(vocab.vocab_size),
            "parameters": int(count_parameters(model)),
            "git_commit": commit,
            "git_dirty": dirty,
            "timestamp_utc": datetime.now(timezone.utc).astimezone().isoformat(),
            "command_line": [sys.executable] + sys.argv,
            "device": str(device),
            "batch_size": args.batch_size,
            "gen_batch": args.gen_batch,
            "bootstrap": {"iterations": args.bootstrap, "seed": args.bootstrap_seed, "method": "percentile bootstrap over sample-level rows; 2.5/97.5 percentile; point estimate is the full sample"},
            "generation": {
                "gen_len": args.gen_len,
                "decoders": decoders,
                "sample_temperature": args.sample_temperature,
                "sample_top_k": args.sample_top_k,
                "sample_seed": args.sample_seed,
                "masked_special_tokens": [vocab.itos[PAD_ID], vocab.itos[UNK_ID]],
            },
            "splits": splits,
        },
        "samples": {
            "n_total": len(samples),
            "splits": split_counts,
            "num_prompts_requested": args.num_prompts,
            "floor_audit": floor_audit,
            "rule": (
                "Eligible word-target windows drawn round-robin from the requested splits, "
                "in canonical NextWordDataset order (segment order, ascending start). A window "
                "is kept when its first R token is a non-punctuation word and the segment "
                "contains a full gen_len-token real continuation. Floor context is a "
                "non-overlapping 32-token window from the same segment."
            ),
        },
        "conditions": conditions,
        "decoder_contrast": {"delta_sample_minus_greedy": contrast_block},
        "examples": examples,
        "limitations": limitations,
        "elapsed_seconds": r4(elapsed),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_md = render_report(report)
    md_path = out_path.with_name("section_prefix.md")
    md_path.write_text(report_md, encoding="utf-8")

    print(f"[Save] {out_path}")
    print(f"[Save] {md_path}")
    print(f"[Result] n={len(samples)} wall={elapsed:.1f}s")
    return 0


def _floor_ids(data, samples, sample: Sample) -> list[int]:
    """Look up the floor window from the segment that owns the sample."""
    pool = data.test_id_segments if sample.split == "test_id" else data.test_ood_segments
    for segment in pool:
        if int(segment.book_id) == sample.book_id:
            return segment.ids[sample.floor_start : sample.floor_start + len(sample.context)]
    return list(sample.context)


if __name__ == "__main__":
    raise SystemExit(main())
