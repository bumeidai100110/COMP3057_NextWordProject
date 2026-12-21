"""T-0028 prompt comparison driver.

Inference only: no training, no queue start, no GPU frequency lock.
Loads each v2 checkpoint through the existing nwlm Python API and records
greedy top-5 / continuations plus one sampled continuation per arm.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "code"))

from nwlm.generation import load_checkpoint, encode_prompt  # noqa: E402
from nwlm.data import PAD_ID, UNK_ID  # noqa: E402
from nwlm.utils import get_device, set_seed  # noqa: E402

RUNS_V2 = REPO / "runs" / "2026-12-03-corpus-v2"
OUT = HERE

ARMS = [
    "a01-tied256-base-s42",
    "a02-untied256-base-s42",
    "a03-untied128-base-s42",
    "a04-tied256-base-s43",
    "a05-tied256-copyembed-s42",
    "a06-tied256-copyresid-s42",
    "a07-tied256-interlyr-s42",
    "a08-tied256-interlyr-s43",
    "a11-tied256-copyctx-s42",
    "a14-tied256-copyctx-s43",
]

PROMPTS = [
    {"id": 1, "text": "it is a truth universally acknowledged that"},
    {"id": 2, "text": "pip was a young orphan"},
    {"id": 3, "text": "mr. casaubon had never been a man of"},
    {"id": 4, "text": "the word was quite new to her, and she repeated it aloud:"},
]

GREEDY_SETTINGS = {
    "decoding": "greedy",
    "temperature": 0.0,
    "top_k": 0,
    "max_len": 30,
    "note": "temperature <= 0 follows the argmax branch in nwlm.generation.generate_text; top_k is ignored on that branch.",
}

SAMPLED_SETTINGS = {
    "decoding": "sampled",
    "prompt_id": 1,
    "temperature": 0.8,
    "top_k": 10,
    "max_len": 40,
    "seed": 1234,
    "note": "Seed applied via nwlm.utils.set_seed(1234) immediately before the sampled loop; predict.py CLI exposes no --seed flag.",
}


def r4(value: float) -> float:
    return round(float(value), 4)


def top5_and_aux(model, vocab, ids, device, k: int = 5):
    context = torch.tensor([ids], device=device)
    log_probs, aux = model.forward_with_aux(context)
    scores = log_probs.clone()
    scores[:, PAD_ID] = float("-inf")
    scores[:, UNK_ID] = float("-inf")
    values, indices = scores.topk(k, dim=1)
    probs = values.exp().squeeze(0).tolist()
    idx = indices.squeeze(0).tolist()
    items = [
        {"rank": n + 1, "word": vocab.itos[j], "probability": r4(p)}
        for n, (p, j) in enumerate(zip(probs, idx))
    ]
    return items, aux


def copy_diagnostic(aux, prompt_tokens, ids, vocab):
    if "copy_attention" not in aux:
        return {"copy_head_present": False}
    copy_attn = aux["copy_attention"].detach().squeeze(0)
    p_generate = float(aux["p_generate"].detach().squeeze())
    argmax_pos = int(copy_attn.argmax().item())
    casaubon_positions = [n for n, tok in enumerate(prompt_tokens) if tok == "casaubon"]
    decoded = [vocab.itos[tok] for tok in ids]
    oov = [n for n, tok in enumerate(decoded) if tok == "<unk>"]
    return {
        "copy_head_present": True,
        "p_generate_prompt": r4(p_generate),
        "copy_attention_argmax_position": argmax_pos,
        "copy_attention_argmax_token": prompt_tokens[argmax_pos],
        "copy_attention_argmax_decoded": decoded[argmax_pos],
        "copy_attention_argmax_weight": r4(copy_attn[argmax_pos]),
        "context_tokens": prompt_tokens,
        "context_decoded": decoded,
        "oov_positions": oov,
        "casaubon_position": casaubon_positions[0] if casaubon_positions else None,
        "casaubon_mass": r4(float(copy_attn[casaubon_positions[0]])) if casaubon_positions else None,
    }


def generate(model, vocab, prompt, cfg, device, max_len, temperature, top_k, seed=None):
    prompt_tokens, window = encode_prompt(prompt, vocab, cfg.context_len)
    if seed is not None:
        set_seed(seed)
    continuation: list[int] = []
    p_generate_steps: list[float] = []

    for _ in range(max_len):
        context = torch.tensor([window], device=device)
        log_probs, aux = model.forward_with_aux(context)
        scores = log_probs.clone()
        scores[:, PAD_ID] = float("-inf")
        scores[:, UNK_ID] = float("-inf")
        if "p_generate" in aux:
            p_generate_steps.append(float(aux["p_generate"].detach().squeeze()))

        if temperature <= 0:
            next_id = int(scores.argmax(dim=1).item())
        else:
            scores = scores / max(temperature, 1e-6)
            if top_k and top_k > 0:
                values, indices = scores.topk(min(top_k, scores.size(1)), dim=1)
                probabilities = F.softmax(values, dim=1)
                sampled = torch.multinomial(probabilities, num_samples=1)
                next_id = int(indices.gather(1, sampled).item())
            else:
                probabilities = F.softmax(scores, dim=1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())

        continuation.append(next_id)
        window = (window + [next_id])[-cfg.context_len:]

    tokens = [vocab.itos[i] for i in continuation]
    return {
        "continuation_tokens": tokens,
        "text": " ".join(tokens),
        "p_generate_steps": [r4(x) for x in p_generate_steps],
    }


def load_arm_meta(run_dir: Path) -> dict:
    manifest_path = run_dir / "results" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    metrics_path = run_dir / "results" / "both_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    cfg_raw = manifest.get("config", {})
    return {
        "manifest": {
            "variant": manifest.get("variant"),
            "seed": manifest.get("seed"),
            "use_attention": cfg_raw.get("use_attention"),
            "use_copy": cfg_raw.get("use_copy"),
            "copy_embed_score": cfg_raw.get("copy_embed_score"),
            "copy_embed_residual": cfg_raw.get("copy_embed_residual"),
            "copy_ctx_key": cfg_raw.get("copy_ctx_key"),
            "interlayer_attn": cfg_raw.get("interlayer_attn"),
            "tie_weights": cfg_raw.get("tie_weights"),
            "hidden_dim": cfg_raw.get("hidden_dim"),
            "embed_dim": cfg_raw.get("embed_dim"),
        },
        "metrics": {
            "parameters": metrics.get("parameters"),
            "best_val_loss": metrics.get("best_val_loss"),
            "test_id": metrics.get("test_id"),
            "test_ood": metrics.get("test_ood"),
        },
    }


def run_arm(arm: str, device: torch.device) -> dict:
    run_dir = RUNS_V2 / arm
    checkpoint = run_dir / "checkpoints" / "both.pt"
    meta = load_arm_meta(run_dir)
    record = {
        "arm_id": arm,
        "run_dir": str(run_dir.relative_to(REPO)),
        "checkpoint": str(checkpoint.relative_to(REPO)),
        "status": "ok",
        "error": None,
        **meta,
    }

    if not checkpoint.exists():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")

    model, vocab, cfg, _ = load_checkpoint(checkpoint, device)
    model.eval()
    record["config"] = {
        "variant_name": cfg.variant_name,
        "use_attention": cfg.use_attention,
        "use_copy": cfg.use_copy,
        "context_len": cfg.context_len,
    }
    record["copy_head_present"] = model.copy_head is not None

    greedy_prompts = []
    for prompt in PROMPTS:
        prompt_tokens, ids = encode_prompt(prompt["text"], vocab, cfg.context_len)
        top5, aux = top5_and_aux(model, vocab, ids, device)
        diagnostic = copy_diagnostic(aux, prompt_tokens, ids, vocab) if model.copy_head is not None else {"copy_head_present": False}
        greedy = generate(
            model, vocab, prompt["text"], cfg, device,
            GREEDY_SETTINGS["max_len"], GREEDY_SETTINGS["temperature"], GREEDY_SETTINGS["top_k"],
        )
        if diagnostic.get("copy_head_present") and greedy["p_generate_steps"]:
            diagnostic["mean_p_generate"] = r4(
                (diagnostic["p_generate_prompt"] + sum(greedy["p_generate_steps"]))
                / (1 + len(greedy["p_generate_steps"]))
            )
        greedy_prompts.append({
            "prompt_id": prompt["id"],
            "prompt": prompt["text"],
            "top5": top5,
            "greedy_continuation": greedy,
            "copy_diagnostic": diagnostic,
        })

    sampled = generate(
        model, vocab, PROMPTS[0]["text"], cfg, device,
        SAMPLED_SETTINGS["max_len"], SAMPLED_SETTINGS["temperature"],
        SAMPLED_SETTINGS["top_k"], seed=SAMPLED_SETTINGS["seed"],
    )

    record["greedy_settings"] = GREEDY_SETTINGS
    record["sampled_settings"] = SAMPLED_SETTINGS
    record["greedy_prompts"] = greedy_prompts
    record["sampled"] = {"prompt_id": 1, "result": sampled}
    return record


def cli_equivalent(arm: str, checkpoint: Path) -> list[dict]:
    ck_rel = checkpoint.relative_to(REPO)
    commands = []
    for prompt in PROMPTS:
        commands.append({
            "decoding": "greedy",
            "command": (
                f'D:\\Anything\\python\\python.exe code\\predict.py --checkpoint {ck_rel} '
                f'--prompt "{prompt["text"]}" --generate --max-len 30 --temperature 0 --top-k 0'
            ),
            "executed_via": "driver Python API",
        })
    commands.append({
        "decoding": "sampled",
        "command": (
            f'D:\\Anything\\python\\python.exe code\\predict.py --checkpoint {ck_rel} '
            f'--prompt "{PROMPTS[0]["text"]}" --generate --max-len 40 --temperature 0.8 --top-k 10'
        ),
        "executed_via": "driver Python API; seed 1234 applied with set_seed(1234); CLI has no --seed flag",
    })
    return commands


def main() -> int:
    device = get_device()
    timestamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    records: dict[str, dict] = {}
    command_index: dict[str, list[dict]] = {}
    ok = 0
    failed = 0

    for arm in ARMS:
        run_dir = RUNS_V2 / arm
        checkpoint = run_dir / "checkpoints" / "both.pt"
        record: dict
        try:
            record = run_arm(arm, device)
            ok += 1
        except Exception as exc:  # noqa: BLE001 - record failure per arm, never skip silently
            failed += 1
            meta = load_arm_meta(run_dir)
            record = {
                "arm_id": arm,
                "run_dir": str(run_dir.relative_to(REPO)),
                "checkpoint": str(checkpoint.relative_to(REPO)),
                "status": "failed",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(limit=6),
                },
                **meta,
            }
        records[arm] = record
        command_index[arm] = cli_equivalent(arm, checkpoint)
        (OUT / f"{arm}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {
        "task": "T-0028 prompt comparison",
        "created_at": timestamp,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "greedy_settings": GREEDY_SETTINGS,
        "sampled_settings": SAMPLED_SETTINGS,
        "counts": {"total": len(ARMS), "ok": ok, "failed": failed},
        "arms": {},
    }
    for arm, record in records.items():
        entry = {
            "status": record["status"],
            "parameters": record.get("metrics", {}).get("parameters"),
            "variant": record.get("manifest", {}).get("variant"),
            "copy_head_present": record.get("copy_head_present"),
            "test_id": record.get("metrics", {}).get("test_id"),
            "test_ood": record.get("metrics", {}).get("test_ood"),
            "top1_by_prompt": [
                {
                    "prompt_id": p["prompt_id"],
                    "top1_word": p["top5"][0]["word"],
                    "top1_probability": p["top5"][0]["probability"],
                }
                for p in record.get("greedy_prompts", [])
            ],
            "sampled_continuation_len": len(record.get("sampled", {}).get("result", {}).get("continuation_tokens", [])),
        }
        if record["status"] == "failed":
            entry["error"] = record["error"]
        summary["arms"][arm] = entry

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    commands_doc = {
        "task": "T-0028 prompt comparison",
        "actual_command": "D:\\Anything\\python\\python.exe runs\\2026-12-06-prompt-compare\\run_prompt_compare.py",
        "note": "predict.py CLI lacks --seed, mean_p_generate and copy-attention diagnostics; the driver calls the nwlm API directly. Equivalent CLI lines are recorded per arm for traceability.",
        "greedy_settings": GREEDY_SETTINGS,
        "sampled_settings": SAMPLED_SETTINGS,
        "per_arm": command_index,
    }
    (OUT / "commands.json").write_text(
        json.dumps(commands_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for arm in ARMS:
        per_run = {
            "arm_id": arm,
            "checkpoint": str((RUNS_V2 / arm / "checkpoints" / "both.pt").relative_to(REPO)),
            "commands": command_index[arm],
        }
        (RUNS_V2 / arm / "prompt_compare_commands.json").write_text(
            json.dumps(per_run, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"[DONE] ok={ok} failed={failed} device={device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
