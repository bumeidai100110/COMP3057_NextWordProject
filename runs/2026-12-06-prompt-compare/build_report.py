"""Render report/PROMPT_COMPARISON.md from the per-arm JSON records (T-0028).

Numbers are read from the arm JSONs; nothing here is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE

ARMS = [
    "a01-tied256-base-s42", "a02-untied256-base-s42", "a03-untied128-base-s42",
    "a04-tied256-base-s43", "a05-tied256-copyembed-s42", "a06-tied256-copyresid-s42",
    "a07-tied256-interlyr-s42", "a08-tied256-interlyr-s43", "a11-tied256-copyctx-s42",
    "a14-tied256-copyctx-s43",
]

PROMPTS = [
    (1, "it is a truth universally acknowledged that"),
    (2, "pip was a young orphan"),
    (3, "mr. casaubon had never been a man of"),
    (4, "the word was quite new to her, and she repeated it aloud:"),
]


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def load(arm):
    return json.loads((OUT / f"{arm}.json").read_text(encoding="utf-8"))


def mechanism(rec) -> str:
    m = rec.get("manifest", {})
    flags = []
    if m.get("copy_embed_score"):
        flags.append("copy-embed-score")
    if m.get("copy_embed_residual"):
        flags.append("copy-residual-embed")
    if m.get("copy_ctx_key"):
        flags.append("copy-ctx-key")
    if m.get("interlayer_attn"):
        flags.append("interlayer-attn")
    if not flags:
        flags.append("standard copy score")
    return ", ".join(flags)


def main() -> None:
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    records = {arm: load(arm) for arm in ARMS}
    lines: list[str] = []

    lines.append("# Prompt Output Comparison — T-0028")
    lines.append("")
    lines.append("## Scope and decoding")
    lines.append("")
    lines.append(f"- Device: `{summary['device']}`; torch `{summary['torch_version']}`; CUDA available: `{summary['cuda_available']}`.")
    lines.append("- Greedy main table: `temperature 0`, `top-k 0`, `max-len 30`, all four prompts.")
    lines.append("  `temperature <= 0` follows the argmax branch; top-k is ignored on that branch.")
    lines.append("- Sampled column: prompt 1 only, `max-len 40`, `temperature 0.8`, `top-k 10`, fixed `seed 1234`.")
    lines.append("- Probabilities are reported to four decimals. Full top-5, continuation tokens and copy diagnostics are in the per-arm JSON under `runs/2026-12-06-prompt-compare/`.")
    lines.append("")
    lines.append("> **Qualitative evidence only: this prompt comparison is descriptive and is not used to rank arms.**")
    lines.append("> Greedy decoding is deterministic; every arm was decoded on the same GPU card with the same torch version.")
    lines.append("")

    lines.append("## Arm inventory and held-out metrics")
    lines.append("")
    lines.append("| Arm | Checkpoint | Params | Mechanism | Test-ID ppl | Test-ID top1 | Test-ID top5 | Test-ID n | Test-OOD ppl | Test-OOD top1 | Test-OOD top5 | Test-OOD n | Best val loss | Status |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for arm in ARMS:
        r = records[arm]
        met = r.get("metrics", {})
        tid = met.get("test_id") or {}
        tod = met.get("test_ood") or {}
        lines.append(
            f"| {arm} | `{r['checkpoint']}` | {met.get('parameters', '—')} | {mechanism(r)} "
            f"| {f4(tid.get('perplexity'))} | {f4(tid.get('top1'))} | {f4(tid.get('top5'))} | {tid.get('n', '—')} "
            f"| {f4(tod.get('perplexity'))} | {f4(tod.get('top1'))} | {f4(tod.get('top5'))} | {tod.get('n', '—')} "
            f"| {f4(met.get('best_val_loss'))} | {r['status']} |"
        )
    lines.append("")

    lines.append("## Greedy top-1 per prompt (word: probability)")
    lines.append("")
    header = "| Arm | " + " | ".join(f"P{pid}" for pid, _ in PROMPTS) + " |"
    lines.append(header)
    lines.append("|---|" + "---|" * len(PROMPTS))
    for arm in ARMS:
        r = records[arm]
        if r["status"] != "ok":
            lines.append(f"| {arm} | " + " | ".join("—" for _ in PROMPTS) + " |")
            continue
        cells = []
        by_pid = {p["prompt_id"]: p for p in r["greedy_prompts"]}
        for pid, _ in PROMPTS:
            t1 = by_pid[pid]["top5"][0]
            cells.append(f"{t1['word']} ({t1['probability']:.4f})")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Copy-head diagnostics")
    lines.append("")
    lines.append("All loaded checkpoints expose a copy head (`use_copy=True`). `mean_p_generate` averages the prompt-forward gate with the 30 greedy continuation steps. Prompt 3's target slot is the surface word `casaubon`; it is OOV in the vocab and encoded as `<unk>`, so the slot is matched by prompt-token position.")
    lines.append("")
    lines.append("| Arm | mean_p_generate | P3 argmax token | P3 argmax decoded | P3 argmax weight | P3 `casaubon` slot mass |")
    lines.append("|---|---:|---|---|---:|---:|")
    for arm in ARMS:
        r = records[arm]
        if r["status"] != "ok":
            lines.append(f"| {arm} | — | — | — | — | — |")
            continue
        d3 = r["greedy_prompts"][2]["copy_diagnostic"]
        lines.append(
            f"| {arm} | {f4(d3.get('mean_p_generate'))} | {d3.get('copy_attention_argmax_token', '—')} "
            f"| {d3.get('copy_attention_argmax_decoded', '—')} | {f4(d3.get('copy_attention_argmax_weight'))} "
            f"| {f4(d3.get('casaubon_mass'))} |"
        )
    lines.append("")

    lines.append("## Sampled continuation — prompt 1 (seed 1234, 40 tokens)")
    lines.append("")
    lines.append("| Arm | Unique tokens / 40 | Continuation |")
    lines.append("|---|---:|---|")
    for arm in ARMS:
        r = records[arm]
        if r["status"] != "ok":
            lines.append(f"| {arm} | — | failed: see `{arm}.json` |")
            continue
        res = r["sampled"]["result"]
        uniq = len(set(res["continuation_tokens"]))
        text = res["text"].replace("|", "\\|")
        lines.append(f"| {arm} | {uniq}/40 | {text} |")
    lines.append("")

    lines.append("## Greedy continuations — 30 tokens per prompt")
    lines.append("")
    for arm in ARMS:
        r = records[arm]
        lines.append(f"### {arm}")
        lines.append("")
        if r["status"] != "ok":
            lines.append(f"**Failed:** {r['error']['type']} — {r['error']['message']}")
            lines.append("")
            continue
        for p in r["greedy_prompts"]:
            lines.append(f"- **P{p['prompt_id']}** `{p['prompt']}`")
            lines.append(f"  - top-5: " + "; ".join(f"{t['word']} {t['probability']:.4f}" for t in p["top5"]))
            lines.append(f"  - continuation: {p['greedy_continuation']['text']}")
        lines.append("")

    lines.append("## Notes and failures")
    lines.append("")
    lines.append("- `a06-tied256-copyresid-s42` did not load: `checkpoints/both.pt` is missing; only `epoch_01.pt` … `epoch_11.pt` remain. No epoch checkpoint was substituted. The failure traceback and command are in `a06-tied256-copyresid-s42.json`.")
    lines.append("- Several greedy continuations fall into short repetition loops; this is recorded as observed behaviour, not scored against any arm.")
    lines.append("- CLI capability gaps (no `--seed`, no `mean_p_generate`, no copy-attention diagnostics, no JSON output) are listed in `NEEDS_CODE_CHANGE.md`; this run used the `nwlm` Python API directly and did not modify `code/`.")
    lines.append("")

    target = REPO / "report" / "PROMPT_COMPARISON.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {target}")


if __name__ == "__main__":
    main()
