"""Compare CLI rerun bundles against the round-1 API driver records (T-0028).

Strict fields: top-5 word order, 4-decimal probability, continuation text and
tokens, copy-diagnostic slot. mean_p_generate is compared separately because the
two code paths define it differently (CLI: continuation steps only; round-1
driver: prompt step + continuation steps).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE
CLI = OUT / "cli_rerun"

MAIN_ARMS = [
    "a01-tied256-base-s42", "a02-untied256-base-s42", "a03-untied128-base-s42",
    "a04-tied256-base-s43", "a05-tied256-copyembed-s42", "a07-tied256-interlyr-s42",
    "a08-tied256-interlyr-s43", "a11-tied256-copyctx-s42", "a14-tied256-copyctx-s43",
]


def r4(x):
    return None if x is None else round(float(x), 4)


def compare_top5(api, cli):
    issues = []
    api_words = [t["word"] for t in api]
    cli_words = [t["word"] for t in cli]
    if api_words != cli_words:
        issues.append(f"top5 word order differs: api={api_words} cli={cli_words}")
    for a, c in zip(api, cli):
        if r4(a["probability"]) != r4(c["probability"]):
            issues.append(
                f"probability {a['word']}: api={r4(a['probability'])} cli={r4(c['probability'])}"
            )
    return issues


def compare_diag(api, cli):
    issues = []
    if api is None and cli is None:
        return issues
    if (api is None) != (cli is None):
        issues.append(f"copy diagnostic presence differs: api={api} cli={cli}")
        return issues
    api_pos = api.get("copy_attention_argmax_position")
    cli_pos = cli.get("argmax_position")
    if api_pos != cli_pos:
        issues.append(f"argmax position differs: api={api_pos} cli={cli_pos}")
    if api.get("copy_attention_argmax_token") != cli.get("surface_token"):
        issues.append(
            f"surface token differs: api={api.get('copy_attention_argmax_token')} cli={cli.get('surface_token')}"
        )
    if api.get("copy_attention_argmax_decoded") != cli.get("decoded_token"):
        issues.append(
            f"decoded token differs: api={api.get('copy_attention_argmax_decoded')} cli={cli.get('decoded_token')}"
        )
    if r4(api.get("copy_attention_argmax_weight")) != r4(cli.get("weight")):
        issues.append(
            f"argmax weight differs: api={r4(api.get('copy_attention_argmax_weight'))} cli={r4(cli.get('weight'))}"
        )
    return issues


def compare_continuation(api_cont, cli_cont):
    issues = []
    if api_cont["text"] != cli_cont["text"]:
        issues.append(f"continuation text differs:\n  api={api_cont['text']}\n  cli={cli_cont['text']}")
    if api_cont["continuation_tokens"] != cli_cont["continuation_tokens"]:
        issues.append("continuation tokens differ")
    return issues


def main() -> None:
    report = {"arms": {}, "definition_note": (
        "mean_p_generate: CLI averages continuation steps only; round-1 API driver averaged the prompt step plus continuation steps. Values are reported, not treated as strict mismatches."
    )}
    strict_total = 0
    for arm in MAIN_ARMS:
        api = json.loads((OUT / f"{arm}.json").read_text(encoding="utf-8"))
        cli = json.loads((CLI / f"{arm}.json").read_text(encoding="utf-8"))
        arm_issues = []
        mean_pg = []

        api_prompts = {p["prompt_id"]: p for p in api["greedy_prompts"]}
        cli_prompts = {p["prompt_id"]: p for p in cli["greedy_prompts"]}
        for pid in sorted(api_prompts):
            a, c = api_prompts[pid], cli_prompts[pid]
            arm_issues += [f"P{pid} {x}" for x in compare_top5(a["top5"], c["top5"])]
            arm_issues += [f"P{pid} {x}" for x in compare_diag(a["copy_diagnostic"], c["copy_diagnostic"])]
            arm_issues += [f"P{pid} {x}" for x in compare_continuation(a["greedy_continuation"], c["continuation"])]
            mean_pg.append({"prompt_id": pid, "api": a["copy_diagnostic"].get("mean_p_generate"),
                            "cli": c.get("mean_p_generate")})

        a_samp = api["sampled"]["result"]
        c_samp = cli["sampled"]["result"]
        if "top5" in a_samp and "top5" in c_samp:
            arm_issues += [f"sampled {x}" for x in compare_top5(a_samp["top5"], c_samp["top5"])]
        arm_issues += [f"sampled {x}" for x in compare_continuation(a_samp, c_samp["continuation"])]
        mean_pg.append({"prompt_id": 1, "api": a_samp.get("mean_p_generate"), "cli": c_samp.get("mean_p_generate")})

        report["arms"][arm] = {"strict_match": not arm_issues, "issues": arm_issues, "mean_p_generate": mean_pg}
        strict_total += 1 if not arm_issues else 1
        print(f"{arm}: {'MATCH' if not arm_issues else 'DIFF'} issues={len(arm_issues)}")
        for issue in arm_issues:
            print(f"  - {issue}")

    report["summary"] = {
        "arms_compared": len(MAIN_ARMS),
        "strict_match": sum(1 for v in report["arms"].values() if v["strict_match"]),
        "strict_mismatch": sum(1 for v in report["arms"].values() if not v["strict_match"]),
    }
    (CLI / "consistency.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSUMMARY {report['summary']}")


if __name__ == "__main__":
    main()
