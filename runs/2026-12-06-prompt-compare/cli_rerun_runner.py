"""T-0028 round 2: re-run the prompt comparison through code/predict.py CLI.

Each arm runs four greedy prompts plus one sampled prompt 1 invocation.
Per-invocation JSON files are written by predict.py itself; this runner only
bundles them into per-arm records under cli_rerun/. No code/ file is modified.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PY = r"D:\Anything\python\python.exe"
PREDICT = REPO / "code" / "predict.py"
V2 = REPO / "runs" / "2026-12-03-corpus-v2"
OUT = HERE / "cli_rerun"
INV = OUT / "_invocations"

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

GREEDY = {"temperature": 0.0, "top_k": 0, "max_len": 30}
SAMPLED = {"temperature": 0.8, "top_k": 10, "max_len": 40, "seed": 1234}


def run_cli(checkpoint: Path, prompt: str, *, generate: bool, max_len: int,
            temperature: float, top_k: int, seed: int | None, json_path: Path) -> dict:
    argv = [
        PY, str(PREDICT),
        "--checkpoint", str(checkpoint),
        "--prompt", prompt,
        "--device", "cuda",
    ]
    if generate:
        argv += ["--generate", "--max-len", str(max_len),
                 "--temperature", str(temperature), "--top-k", str(top_k)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    argv += ["--json", str(json_path)]
    proc = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    record = {"argv": argv, "returncode": proc.returncode, "stdout": proc.stdout.strip(),
              "stderr": proc.stderr.strip()}
    if proc.returncode != 0 or not json_path.exists():
        record["error"] = f"returncode={proc.returncode}"
        return record
    record["record"] = json.loads(json_path.read_text(encoding="utf-8"))
    return record


def bundle_arm(arm: str, checkpoint: Path, *, label: str, provenance: str | None,
                epoch_checkpoint: Path | None = None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    INV.mkdir(parents=True, exist_ok=True)
    greedy_prompts = []
    commands = []
    status = "ok"
    error = None

    for pid, text in PROMPTS:
        inv_path = INV / f"{label}__p{pid}.json"
        res = run_cli(checkpoint, text, generate=True, max_len=GREEDY["max_len"],
                      temperature=GREEDY["temperature"], top_k=GREEDY["top_k"],
                      seed=None, json_path=inv_path)
        commands.append({"decoding": "greedy", "argv": res["argv"], "returncode": res["returncode"]})
        if "record" not in res:
            status = "failed"
            error = res
            greedy_prompts.append({"prompt_id": pid, "prompt": text, "error": res})
            continue
        rec = res["record"]
        greedy_prompts.append({
            "prompt_id": pid,
            "prompt": text,
            "top5": rec["top5"],
            "mean_p_generate": rec.get("mean_p_generate"),
            "copy_diagnostic": rec.get("copy_diagnostic"),
            "continuation": rec["continuation"],
        })

    sampled_path = INV / f"{label}__sampled.json"
    samp = run_cli(checkpoint, PROMPTS[0][1], generate=True, max_len=SAMPLED["max_len"],
                   temperature=SAMPLED["temperature"], top_k=SAMPLED["top_k"],
                   seed=SAMPLED["seed"], json_path=sampled_path)
    commands.append({"decoding": "sampled", "argv": samp["argv"], "returncode": samp["returncode"]})
    sampled_result = None
    if "record" in samp:
        srec = samp["record"]
        sampled_result = {
            "prompt_id": 1,
            "top5": srec["top5"],
            "mean_p_generate": srec.get("mean_p_generate"),
            "copy_diagnostic": srec.get("copy_diagnostic"),
            "continuation": srec["continuation"],
        }
    else:
        status = "failed"
        error = samp

    bundle = {
        "arm_id": arm,
        "checkpoint": str(checkpoint.relative_to(REPO)),
        "epoch_checkpoint": str(epoch_checkpoint.relative_to(REPO)) if epoch_checkpoint else None,
        "source": "code/predict.py CLI",
        "status": status,
        "error": error,
        "provenance": provenance,
        "greedy_settings": GREEDY,
        "sampled_settings": SAMPLED,
        "greedy_prompts": greedy_prompts,
        "sampled": {"prompt_id": 1, "result": sampled_result},
        "commands": commands,
    }
    (OUT / f"{label}.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle


def main() -> int:
    bundles = {}
    for arm in ARMS:
        ck = V2 / arm / "checkpoints" / "both.pt"
        if arm == "a06-tied256-copyresid-s42":
            continue
        bundles[arm] = bundle_arm(arm, ck, label=arm, provenance=None)
        print(f"[OK] {arm} status={bundles[arm]['status']}")

    a06_epoch = V2 / "a06-tied256-copyresid-s42" / "checkpoints" / "epoch_08.pt"
    a06_bundle = OUT / "_scratch" / "a06_epoch08_bundle.pt"
    a06_label = "a06-tied256-copyresid-s42__epoch08"
    bundles[a06_label] = bundle_arm(
        "a06-tied256-copyresid-s42", a06_bundle, label=a06_label,
        epoch_checkpoint=a06_epoch,
        provenance="best-epoch snapshot (epoch_08.pt), not the final bundle; the arm died during the post-training eval stage, so both.pt was never written. CLI loader needs the vocab bundle fields, so a scratch inference bundle was derived: weights copied verbatim from epoch_08.pt best_state_dict, vocab attached from frozen vocab_mf4.json. Appendix only; not in the main table, not ranked.",
    )
    print(f"[OK] a06 epoch08 status={bundles[a06_label]['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
