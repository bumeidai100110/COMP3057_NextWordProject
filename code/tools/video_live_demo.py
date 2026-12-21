"""5-stage progressive live demonstration script for the presentation video.

Demonstrates step-by-step what the basic system and each custom module add:
1. A15 Basic Tied (256d, closed vocab)
2. A16 + M1 Dual-View Gated Attention (256d)
3. A17 + M2 Pointer-Copy Head (256d, closed vocab)
4. A01 + M1 + M2 Complete Core System (256d, 21b)
5. A21-v2 Full 38-Book 512d + Open-Vocab Copy + Beam Search (w=5, norep=3)

Usage:
  D:/Anything/python/python.exe code/tools/video_live_demo.py
  D:/Anything/python/python.exe code/tools/video_live_demo.py --save-json runs/2026-12-17-live-demo/demo_5stage.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.evaluation import distinct_n, repeated_ngram_ratio  # noqa: E402
from nwlm.generation import generate_text, load_checkpoint, predict_aux  # noqa: E402
from nwlm.utils import get_device  # noqa: E402


STAGES = [
    ("A15_basic", "1. A15 Basic Tied (256d, 21b, closed vocab)", "runs/2026-12-03-corpus-v2/a15-tied256-basic-s42/checkpoints/basic.pt", False),
    ("A16_attn", "2. A16 + M1 Dual-View Attention (256d, 21b)", "runs/2026-12-03-corpus-v2/a16-tied256-attn-s42/checkpoints/attn.pt", False),
    ("A17_copy", "3. A17 + M2 Pointer-Copy Head (256d, 21b)", "runs/2026-12-03-corpus-v2/a17-tied256-copy-s42/checkpoints/copy.pt", False),
    ("A01_both", "4. A01 Complete Core M1+M2 (256d, 21b)", "runs/2026-12-03-corpus-v2/a01-tied256-base-s42/checkpoints/both.pt", False),
    ("A21v2_ov", "5. A21-v2 Full 38b 512d + Open-Vocab Copy", "runs/2026-12-08-phase2-colab/a21-tied512-fullcorpus-openvocab-v2-s42/checkpoints/both.pt", True),
]


def _bar(prob: float, width: int = 20) -> str:
    n = max(1, min(width, int(round(prob * width))))
    return "#" * n + "." * (width - n)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-stage live demo for COMP3057 presentation.")
    parser.add_argument("--save-json", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    device = get_device()
    print(f"======================================================================")
    print(f"  COMP3057 CAPSTONE 5-STAGE LIVE DEMO  |  device = {device}")
    print(f"======================================================================\n")

    loaded: dict[str, tuple[Any, Any, dict[str, Any], int]] = {}
    vocab = None
    for key, _label, rel_ckpt, _ov in STAGES:
        ckpt_path = ROOT / rel_ckpt
        model, v, cfg, _ = load_checkpoint(ckpt_path, device)
        if vocab is None:
            vocab = v
        n_params = sum(p.numel() for p in model.parameters())
        loaded[key] = (model, cfg, n_params)

    assert vocab is not None

    oov_prompt = (
        'a reason for detesting each other . " " not when they are interesting '
        'and agreeable . i hear that mr . lydgate is both . " " oh , mr .'
    )
    print("[PART 1] Held-Out Unseen Novel Probe (George Eliot's Middlemarch, #145)")
    print("True Next Word: 'lydgate'  [STRICT OOV: absent from training vocab V=28,181]")
    print(f'Context (32w):  "{oov_prompt} ___"\n')

    part1_records = []
    for key, label, _rel, ov in STAGES:
        model, cfg, n_params = loaded[key]
        aux = predict_aux(model, vocab, oov_prompt, cfg, device, k=5, open_vocab=ov)
        pgen = aux.get("mean_p_generate")
        diag = aux.get("copy_diagnostic")
        diag_str = ""
        if pgen is not None and diag is not None:
            diag_str = (
                f" | p_gen={pgen:.4f} | attn_peak='{diag['surface_token']}' "
                f"(slot {diag['argmax_position']}, w={diag['weight']:.4f})"
            )
        print(f"  {label} [{n_params/1e6:.2f}M params]{diag_str}")
        for rank, item in enumerate(aux["top5"], start=1):
            is_oov = item["word"] not in vocab.stoi
            tag = "  <-- [OOV COPIED FROM CONTEXT]" if is_oov else ""
            bar = _bar(item["probability"])
            print(f"    #{rank}  {item['word']:<13s} {item['probability']*100:6.2f}%  [{bar}]{tag}")
        print()
        part1_records.append({
            "key": key,
            "label": label,
            "params": n_params,
            "open_vocab": ov,
            "mean_p_generate": pgen,
            "copy_diagnostic": diag,
            "top5": aux["top5"],
        })

    gen_prompt = "dorothea looked earnestly at mr casaubon when she entered the library , for she knew that"
    print("----------------------------------------------------------------------")
    print("[PART 2] Autoregressive Generation (35 tokens): Module & Beam Effect")
    print(f'Prompt: "{gen_prompt}"\n')

    gen_specs = [
        ("A15_greedy", "A15 Basic (Greedy w=1)", "A15_basic", dict(max_len=35, temperature=0.0, open_vocab=False, beam_width=1)),
        ("A15_beam", "A15 Basic (Beam w=5, a=0.7, norep=3)", "A15_basic", dict(max_len=35, open_vocab=False, beam_width=5, length_penalty=0.7, no_repeat_ngram_size=3)),
        ("A01_greedy", "A01 M1+M2 Core (Greedy w=1)", "A01_both", dict(max_len=35, temperature=0.0, open_vocab=False, beam_width=1)),
        ("A01_beam", "A01 M1+M2 Core (Beam w=5, a=0.7, norep=3)", "A01_both", dict(max_len=35, open_vocab=False, beam_width=5, length_penalty=0.7, no_repeat_ngram_size=3)),
        ("A21v2_greedy", "A21-v2 512d+OV (Greedy w=1)", "A21v2_ov", dict(max_len=35, temperature=0.0, open_vocab=True, beam_width=1)),
        ("A21v2_beam", "A21-v2 512d+OV (Beam w=5, a=0.7, norep=3)", "A21v2_ov", dict(max_len=35, open_vocab=True, beam_width=5, length_penalty=0.7, no_repeat_ngram_size=3)),
    ]
    part2_records = []
    for gkey, glabel, mkey, kwargs in gen_specs:
        model, cfg, _ = loaded[mkey]
        out = generate_text(model, vocab, gen_prompt, cfg, device, **kwargs)
        toks = out["continuation"]
        d1 = distinct_n(toks, 1)
        d2 = distinct_n(toks, 2)
        r4 = repeated_ngram_ratio(toks, 4)
        print(f"  {glabel}")
        print(f"    Metrics: distinct-1={d1:.3f} | distinct-2={d2:.3f} | repeated-4gram={r4:.3f}")
        print(f"    Text   : {out['text']}\n")
        part2_records.append({
            "key": gkey,
            "label": glabel,
            "distinct_1": d1,
            "distinct_2": d2,
            "repeated_4gram": r4,
            "text": out["text"],
            "continuation": toks,
        })

    elapsed = time.perf_counter() - t0
    print(f"======================================================================")
    print(f"  Demo complete in {elapsed:.2f}s (all 5 checkpoints verified live)")
    print(f"======================================================================")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "device": str(device),
                    "elapsed_sec": elapsed,
                    "part1_prompt": oov_prompt,
                    "part1_stages": part1_records,
                    "part2_prompt": gen_prompt,
                    "part2_generations": part2_records,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
