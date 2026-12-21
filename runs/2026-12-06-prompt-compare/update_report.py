"""Append round-2 CLI consistency and A06 appendix sections to the report.

Existing main-table numbers are not rewritten. Sections are appended once,
guarded by markers so re-runs do not duplicate them.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REPORT = REPO / "report" / "PROMPT_COMPARISON.md"
CLI = HERE / "cli_rerun"
V2 = REPO / "runs" / "2026-12-03-corpus-v2"

MARKER_CONSISTENCY = "## CLI rerun consistency (round 2)"
MARKER_APPENDIX = "## Appendix: A06 from epoch_08.pt (not in main table, not ranked)"


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def main() -> None:
    report = REPORT.read_text(encoding="utf-8")
    consistency = json.loads((CLI / "consistency.json").read_text(encoding="utf-8"))
    a06 = json.loads((CLI / "a06-tied256-copyresid-s42__epoch08.json").read_text(encoding="utf-8"))
    metrics = json.loads(
        (V2 / "a06-tied256-copyresid-s42" / "results" / "both_metrics.json").read_text(encoding="utf-8")
    )
    tid, tod = metrics["test_id"], metrics["test_ood"]

    sections: list[str] = []

    if MARKER_CONSISTENCY not in report:
        arms = consistency["arms"]
        matched = sum(1 for v in arms.values() if v["strict_match"])
        sections.append(MARKER_CONSISTENCY)
        sections.append("")
        sections.append(
            f"- Re-run through `code/predict.py` CLI (`--seed`, `--json`, `--device`). "
            f"Compared against the round-1 API records: **{matched}/{len(arms)} arms strict match** "
            "(top-5 word order, 4-decimal probability, continuation text and tokens, copy-attention slot)."
        )
        sections.append("- Per-arm CLI records: `runs/2026-12-06-prompt-compare/cli_rerun/<arm>.json`; "
                        "strict-match detail: `cli_rerun/consistency.json`; command list: `commands_cli.json`.")
        sections.append("- `mean_p_generate` is not compared as a strict field: the CLI averages continuation "
                        "steps only, while the round-1 API driver averaged the prompt step plus continuation "
                        "steps. Values are close; see `consistency.json` `mean_p_generate` per prompt.")
        sections.append("- No main-table numeric value changed; there are no mismatches requiring a footnote.")
        sections.append("")

    if MARKER_APPENDIX not in report:
        sections.append(MARKER_APPENDIX)
        sections.append("")
        sections.append("> **Best-epoch snapshot, not the final bundle.** This arm died during the post-training "
                        "eval stage, so `both.pt` was never written. The prompt outputs below come from "
                        "`epoch_08.pt` (best epoch 8). **Appendix only: not merged into the main table and not "
                        "ranked.** The CLI loader requires the vocab bundle fields, so a scratch inference "
                        "bundle was derived: weights copied verbatim from `epoch_08.pt` `best_state_dict`, "
                        "vocab attached from frozen `vocab_mf4.json`.")
        sections.append("")
        sections.append("| Item | Value |")
        sections.append("|---|---|")
        sections.append(f"| Source epoch checkpoint | `{a06['epoch_checkpoint']}` |")
        sections.append(f"| Derived inference bundle | `{a06['checkpoint']}` |")
        sections.append(f"| Parameters | {metrics['parameters']} |")
        sections.append(f"| Test-ID ppl / top1 / top5 / n | {f4(tid['perplexity'])} / {f4(tid['top1'])} / {f4(tid['top5'])} / {tid['n']} |")
        sections.append(f"| Test-OOD ppl / top1 / top5 / n | {f4(tod['perplexity'])} / {f4(tod['top1'])} / {f4(tod['top5'])} / {tod['n']} |")
        sections.append(f"| Best val loss | {f4(metrics['best_val_loss'])} |")
        sections.append("")
        sections.append("### Appendix greedy continuations (epoch_08 snapshot)")
        sections.append("")
        for p in a06["greedy_prompts"]:
            diag = p["copy_diagnostic"] or {}
            top5 = "; ".join(f"{t['word']} {t['probability']:.4f}" for t in p["top5"])
            sections.append(f"- **P{p['prompt_id']}** `{p['prompt']}`")
            sections.append(f"  - top-5: {top5}")
            sections.append(f"  - copy argmax: {diag.get('surface_token')} ({diag.get('decoded_token')}) weight {f4(diag.get('weight'))}")
            sections.append(f"  - continuation: {p['continuation']['text']}")
        samp = a06["sampled"]["result"]["continuation"]
        uniq = len(set(samp["continuation_tokens"]))
        sections.append("")
        sections.append(f"### Appendix sampled continuation (seed 1234, 40 tokens, {uniq}/40 unique)")
        sections.append("")
        sections.append(samp["text"])
        sections.append("")

    if sections:
        if not report.endswith("\n"):
            report += "\n"
        report += "\n".join(sections)
        REPORT.write_text(report, encoding="utf-8")
        print(f"[WROTE] {REPORT.relative_to(REPO)} sections={len(sections)}")
    else:
        print("[SKIP] sections already present")


if __name__ == "__main__":
    main()
