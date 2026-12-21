"""Generate verified qualitative OOV-copy and decoding-strategy demos on Test-OOD novels.

Compares A15 (basic), A01 (both 21b), A20 (both 38b), and A21-v2 (512d open-vocab)
on genuine held-out windows from Test-OOD novels (Middlemarch #145 & Jude #153),
and compares Greedy vs Top-k Sampling vs Beam Search decoding on A21-v2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data_v2  # noqa: E402
from nwlm.evaluation import distinct_n, repeated_ngram_ratio  # noqa: E402
from nwlm.generation import encode_prompt, generate_text, load_checkpoint, predict_aux  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import ensure_dir, get_device, save_json  # noqa: E402

CKPTS = {
    "A15_basic": ROOT / "runs/2026-12-03-corpus-v2/a15-tied256-basic-s42/checkpoints/basic.pt",
    "A01_both": ROOT / "runs/2026-12-03-corpus-v2/a01-tied256-base-s42/checkpoints/both.pt",
    "A20_full38": ROOT / "runs/2026-12-08-phase2-colab/a20-tied256-fullcorpus-s42/checkpoints/both.pt",
    "A21v2_openvocab": ROOT / "runs/2026-12-08-phase2-colab/a21-tied512-fullcorpus-openvocab-v2-s42/checkpoints/both.pt",
}


def _find_best_ood_copy_windows(data, a21_model, a21_cfg, device: torch.device, max_scan: int = 4000) -> list[dict]:
    """Scan Test-OOD segments for real 32-token windows whose target is OOV & copyable."""
    hits: list[dict] = []
    vocab = data.vocab
    for seg in data.test_ood_segments:
        raw = seg.raw
        clen = a21_cfg.context_len
        for idx in range(clen, min(len(raw), clen + max_scan * 6)):
            tgt = raw[idx]
            if not tgt.isalpha() or len(tgt) < 5 or tgt in vocab.stoi:
                continue
            ctx = raw[idx - clen : idx]
            if tgt not in ctx:
                continue
            prompt = " ".join(ctx)
            aux = predict_aux(a21_model, vocab, prompt, a21_cfg, device, k=5, open_vocab=True)
            top5_words = [x["word"] for x in aux["top5"]]
            if tgt in top5_words:
                rank = top5_words.index(tgt) + 1
                prob = aux["top5"][rank - 1]["probability"]
                hits.append({
                    "book_id": seg.book_id,
                    "title": seg.title,
                    "target": tgt,
                    "prompt": prompt,
                    "context_tokens": ctx,
                    "a21_rank": rank,
                    "a21_prob": prob,
                })
                if len(hits) >= 24:
                    break
        if len(hits) >= 48:
            break
    # Prefer top-1 hits and distinct words across both OOD books
    hits.sort(key=lambda h: (h["a21_rank"], -h["a21_prob"]))
    picked: list[dict] = []
    seen_targets: set[str] = set()
    for book_id in (145, 153):
        for h in hits:
            if h["book_id"] == book_id and h["target"] not in seen_targets:
                picked.append(h)
                seen_targets.add(h["target"])
                if sum(1 for p in picked if p["book_id"] == book_id) >= 3:
                    break
    return picked


def main() -> int:
    device = get_device()
    print("[Demo] Using device:", device)

    data_cfg = Config(
        corpus_manifest=ROOT / "data/corpus/manifest_v2.json",
        vocab_file=ROOT / "data/corpus/vocab_mf4.json",
        min_freq=4,
    )
    data = prepare_data_v2(data_cfg, verbose=False)
    vocab = data.vocab

    loaded: dict[str, tuple[torch.nn.Module, Config]] = {}
    for name, path in CKPTS.items():
        model, _, cfg, _ = load_checkpoint(path, device)
        model.eval()
        loaded[name] = (model, cfg)

    a21_model, a21_cfg = loaded["A21v2_openvocab"]
    oov_windows = _find_best_ood_copy_windows(data, a21_model, a21_cfg, device, max_scan=12000)
    print(f"[Demo] Found {len(oov_windows)} high-confidence real OOV-copy Test-OOD windows")

    oov_comparisons: list[dict] = []
    for item in oov_windows:
        prompt = item["prompt"]
        target = item["target"]
        assert target not in vocab.stoi, f"{target} unexpectedly in vocab!"
        per_model: dict[str, dict] = {}
        for mname, (m, mcfg) in loaded.items():
            ov = mname == "A21v2_openvocab"
            res = predict_aux(m, vocab, prompt, mcfg, device, k=5, open_vocab=ov)
            # Extract full 32-position copy attention for heatmap when copy_head exists
            attn_weights = None
            if getattr(m, "copy_head", None) is not None:
                _, ids = encode_prompt(prompt, vocab, mcfg.context_len)
                ctx_t = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    _, aux_raw = m.forward_with_aux(ctx_t)
                if aux_raw.get("copy_attention") is not None:
                    attn_weights = [round(float(x), 6) for x in aux_raw["copy_attention"][0].detach().cpu().tolist()]
            per_model[mname] = {
                "open_vocab": ov,
                "top5": res["top5"],
                "mean_p_generate": res["mean_p_generate"],
                "copy_diagnostic": res["copy_diagnostic"],
                "copy_attention": attn_weights,
            }
        # Also include A21-v2 closed-vocab baseline on the same prompt for direct open vs closed contrast
        a21_closed = predict_aux(a21_model, vocab, prompt, a21_cfg, device, k=5, open_vocab=False)
        per_model["A21v2_closedvocab"] = {
            "open_vocab": False,
            "top5": a21_closed["top5"],
            "mean_p_generate": a21_closed["mean_p_generate"],
            "copy_diagnostic": a21_closed["copy_diagnostic"],
            "copy_attention": per_model["A21v2_openvocab"]["copy_attention"],
        }
        oov_comparisons.append({
            "book_id": item["book_id"],
            "title": item["title"],
            "target": target,
            "prompt": prompt,
            "context_tokens": item["context_tokens"],
            "models": per_model,
        })

    # Decoding strategy comparison on 4 literary / Test-OOD prompts
    decoding_prompts = [
        "dorothea looked earnestly at mr casaubon when she entered the library , for she knew that",
        "jude fawley stood beside the dark window looking toward the distant lights of christminster while",
        "elizabeth could not help smiling as mr darcy spoke of his long journey through",
        "it was nearly midnight before the old gentleman opened the door and saw",
    ]
    decoding_comparisons: list[dict] = []
    for prompt in decoding_prompts:
        greedy = generate_text(
            a21_model, vocab, prompt, a21_cfg, device,
            max_len=40, temperature=0.0, open_vocab=True, beam_width=1,
        )
        sampled = generate_text(
            a21_model, vocab, prompt, a21_cfg, device,
            max_len=40, temperature=0.8, top_k=10, seed=42, open_vocab=True, beam_width=1,
        )
        beam = generate_text(
            a21_model, vocab, prompt, a21_cfg, device,
            max_len=40, open_vocab=True, beam_width=5, length_penalty=0.7, no_repeat_ngram_size=3,
        )
        entry = {"prompt": prompt, "strategies": {}}
        for sname, res in [("greedy", greedy), ("topk_sampling", sampled), ("beam_w5_norep3", beam)]:
            toks = res["continuation"]
            entry["strategies"][sname] = {
                "text": res["text"],
                "distinct_1": distinct_n(toks, 1),
                "distinct_2": distinct_n(toks, 2),
                "repeated_4gram": repeated_ngram_ratio(toks, 4),
                "mean_p_generate": res["mean_p_generate"],
                "beam_score": res.get("score"),
            }
        decoding_comparisons.append(entry)

    out_path = ROOT / "runs/2026-12-11-final-demos/demo_results.json"
    ensure_dir(out_path.parent)
    save_json({
        "oov_comparisons": oov_comparisons,
        "decoding_comparisons": decoding_comparisons,
    }, out_path)
    print(f"[Demo] Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
