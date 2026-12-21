"""Colab GPU Beam Search ablation sweep across A21-v2 and A15 Basic.

Isolates beam_width (w=1, 3, 5, 8) and 3-gram blocking (norep=0 vs 3) across
the 4 canonical literary prompts from run_final_demos.py, plus A15 Basic w=1 vs w=5.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.evaluation import distinct_n, repeated_ngram_ratio  # noqa: E402
from nwlm.generation import generate_text, load_checkpoint  # noqa: E402
from nwlm.utils import get_device  # noqa: E402

PROMPTS = [
    "dorothea looked earnestly at mr casaubon when she entered the library , for she knew that",
    "jude fawley stood beside the dark window looking toward the distant lights of christminster while",
    "elizabeth could not help smiling as mr darcy spoke of his long journey through",
    "it was nearly midnight before the old gentleman opened the door and saw",
]


def _run_config(model, vocab, cfg, device, *, label: str, open_vocab: bool, beam_width: int, length_penalty: float, no_repeat: int, max_len: int) -> dict:
    t0 = time.perf_counter()
    rows = []
    for p in PROMPTS:
        res = generate_text(
            model,
            vocab,
            p,
            cfg,
            device,
            max_len=max_len,
            temperature=0.0,
            open_vocab=open_vocab,
            beam_width=beam_width,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat,
        )
        toks = res["continuation"]
        rows.append({
            "prompt": p,
            "text": res["text"],
            "distinct_1": distinct_n(toks, 1),
            "distinct_2": distinct_n(toks, 2),
            "repeated_4gram": repeated_ngram_ratio(toks, 4),
        })
    elapsed = time.perf_counter() - t0
    n = len(rows)
    return {
        "label": label,
        "open_vocab": open_vocab,
        "beam_width": beam_width,
        "no_repeat_ngram": no_repeat,
        "length_penalty": length_penalty,
        "elapsed_sec": elapsed,
        "sec_per_prompt": elapsed / n,
        "mean_distinct_1": sum(r["distinct_1"] for r in rows) / n,
        "mean_distinct_2": sum(r["distinct_2"] for r in rows) / n,
        "mean_repeated_4gram": sum(r["repeated_4gram"] for r in rows) / n,
        "prompts": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Beam Search width & no-repeat sweep.")
    parser.add_argument("--a21-ckpt", required=True, help="Path to A21-v2 checkpoint (.pt)")
    parser.add_argument("--a15-ckpt", default=None, help="Optional path to A15 basic checkpoint (.pt)")
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    device = get_device()
    print(f"[BeamSweep] device={device} | max_len={args.max_len} | length_penalty={args.length_penalty}")

    a21_model, vocab, a21_cfg, _ = load_checkpoint(Path(args.a21_ckpt), device)
    a21_specs = [
        ("A21-v2 | w=1 (Greedy)", 1, 0),
        ("A21-v2 | w=3, norep=0", 3, 0),
        ("A21-v2 | w=5, norep=0", 5, 0),
        ("A21-v2 | w=3, norep=3", 3, 3),
        ("A21-v2 | w=5, norep=3", 5, 3),
        ("A21-v2 | w=8, norep=3", 8, 3),
    ]
    results = []
    for lbl, bw, nr in a21_specs:
        results.append(
            _run_config(
                a21_model, vocab, a21_cfg, device,
                label=lbl, open_vocab=True, beam_width=bw,
                length_penalty=args.length_penalty, no_repeat=nr, max_len=args.max_len,
            )
        )

    if args.a15_ckpt:
        a15_model, _, a15_cfg, _ = load_checkpoint(Path(args.a15_ckpt), device)
        for lbl, bw, nr in [
            ("A15 Basic | w=1 (Greedy)", 1, 0),
            ("A15 Basic | w=5, norep=3", 5, 3),
        ]:
            results.append(
                _run_config(
                    a15_model, vocab, a15_cfg, device,
                    label=lbl, open_vocab=False, beam_width=bw,
                    length_penalty=args.length_penalty, no_repeat=nr, max_len=args.max_len,
                )
            )

    print("\n| Config | Distinct-1 | Distinct-2 | Repeat-4gram | Sec / Prompt |")
    print("|---|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['label']:<26s} | {r['mean_distinct_1']*100:6.2f}% | "
            f"{r['mean_distinct_2']*100:6.2f}% | {r['mean_repeated_4gram']*100:6.2f}% | {r['sec_per_prompt']:6.3f}s |"
        )

    print("\n--- Sample Continuation Contrast (Prompt 1: Middlemarch Library) ---")
    for r in results:
        if r["label"] in ("A15 Basic | w=1 (Greedy)", "A15 Basic | w=5, norep=3", "A21-v2 | w=1 (Greedy)", "A21-v2 | w=5, norep=0", "A21-v2 | w=5, norep=3", "A21-v2 | w=8, norep=3"):
            print(f"[{r['label']}] -> {r['prompts'][0]['text']}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"device": str(device), "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n[BeamSweep] Saved JSON to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
