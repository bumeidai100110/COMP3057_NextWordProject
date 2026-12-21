"""Weights-only checkpoint archiver for a completed training run.

For each target epoch it writes a slim bundle under ``checkpoints/archived``,
verifies the bundle by reload and exact tensor comparison, records a manifest
entry, and only then removes the original checkpoint. On any verification
failure the archived artifact is deleted, the original is kept, and the script
stops immediately. Training checkpoints outside the target epoch list are never
touched.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

torch.set_num_threads(1)

RETAINED_FIELDS = [
    "schema_version",
    "version",
    "variant",
    "epoch",
    "best_val_loss",
    "rnn_backend",
    "tie_weights",
    "vocab_size",
    "config",
]

ROOT = Path(__file__).resolve().parent.parents[1]
STATE_DIR = ROOT / "state"
SERVE_LOG = STATE_DIR / "serve.log"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _free_gib() -> float:
    return shutil.disk_usage(str(ROOT)).free / (1024**3)


def _serve_log(entry: str, free_gib: float) -> None:
    SERVE_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = " | ".join(
        [
            _now(),
            "A19_untied256_basic_s42",
            "archive",
            "-",
            f"{free_gib:.2f}",
            "-",
            entry,
        ]
    )
    with SERVE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def build_slim(payload: dict) -> dict:
    config = payload.get("config") or {}
    return {
        "schema_version": payload.get("schema_version", payload.get("version", 1)),
        "version": 1,
        "variant": payload.get("variant"),
        "epoch": payload.get("epoch"),
        "best_val_loss": payload.get("best_val_loss"),
        "rnn_backend": payload.get("rnn_backend"),
        "tie_weights": bool(config.get("tie_weights")),
        "vocab_size": config.get("vocab_size"),
        "config": config,
        "model_state_dict": payload["model_state_dict"],
    }


def verify(original_sd: dict, archived_path: Path, epoch: int) -> dict:
    loaded = torch.load(archived_path, map_location="cpu", weights_only=False)
    loads = isinstance(loaded, dict) and "model_state_dict" in loaded
    slim_sd = loaded.get("model_state_dict", {})

    orig_keys = set(original_sd.keys())
    slim_keys = set(slim_sd.keys())
    missing = sorted(orig_keys - slim_keys)
    extra = sorted(slim_keys - orig_keys)
    key_match = not missing and not extra

    rng = random.Random(20261207 + epoch)
    sample_names = rng.sample(sorted(orig_keys), 3)
    samples = []
    equal_count = 0
    for name in sample_names:
        equal = torch.equal(original_sd[name], slim_sd[name])
        equal_count += int(equal)
        tensor = original_sd[name]
        samples.append(
            {
                "key": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "elements": int(tensor.numel()),
                "equal": bool(equal),
            }
        )

    return {
        "loads": bool(loads),
        "key_set_match": bool(key_match),
        "missing_keys": missing,
        "extra_keys": extra,
        "tensor_equal": f"{equal_count}/3",
        "samples": samples,
        "ok": bool(loads and key_match and equal_count == 3),
    }


def load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "method": "weights_only",
        "resumable": False,
        "retained_fields": RETAINED_FIELDS,
        "dropped_keys": [
            "optimizer_state_dict",
            "best_state_dict",
            "patience_counter",
            "history",
            "rng",
            "shuffle_generator",
        ],
        "entries": [],
    }


def archive_one(
    epoch: int,
    checkpoints_dir: Path,
    archived_dir: Path,
    manifest_path: Path,
    manifest: dict,
) -> dict:
    orig_name = f"epoch_{epoch:02d}.pt"
    archived_name = f"epoch_{epoch:02d}.weights.pt"
    orig_path = checkpoints_dir / orig_name
    archived_path = archived_dir / archived_name

    if not orig_path.exists():
        raise FileNotFoundError(f"original checkpoint missing: {orig_path}")

    original_bytes = orig_path.stat().st_size
    payload = torch.load(orig_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"invalid checkpoint schema: {orig_path}")

    slim = build_slim(payload)
    archived_dir.mkdir(parents=True, exist_ok=True)
    torch.save(slim, archived_path)

    try:
        check = verify(payload["model_state_dict"], archived_path, epoch)
    except Exception as exc:  # noqa: BLE001 - any failure must stop and keep original
        archived_path.unlink(missing_ok=True)
        raise RuntimeError(f"verification raised for {orig_name}: {exc}") from exc

    if not check["ok"]:
        archived_path.unlink(missing_ok=True)
        raise RuntimeError(f"verification failed for {orig_name}: {check}")

    archived_bytes = archived_path.stat().st_size
    ratio = round(archived_bytes / original_bytes, 6)

    entry = {
        "original_name": orig_name,
        "original_bytes": original_bytes,
        "archived_name": archived_name,
        "archived_bytes": archived_bytes,
        "ratio": ratio,
        "method": "weights_only",
        "resumable": False,
        "verify": {
            "loads": check["loads"],
            "key_set_match": check["key_set_match"],
            "tensor_equal": check["tensor_equal"],
            "samples": check["samples"],
        },
    }
    manifest["entries"].append(entry)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    orig_path.unlink()
    free_gib = _free_gib()
    _serve_log(
        f"{orig_name} before={original_bytes} after={archived_bytes} ratio={ratio}",
        free_gib,
    )

    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", required=True, help="comma-separated, e.g. 1,2,3")
    parser.add_argument("--checkpoints-subdir", default="checkpoints")
    parser.add_argument("--archived-subdir", default="archived")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    checkpoints_dir = run_dir / args.checkpoints_subdir
    archived_dir = checkpoints_dir / args.archived_subdir
    manifest_path = archived_dir / "archive_manifest.json"

    epochs = [int(x) for x in args.epochs.split(",") if x.strip()]
    manifest = load_manifest(manifest_path)

    done = []
    for epoch in epochs:
        entry = archive_one(
            epoch, checkpoints_dir, archived_dir, manifest_path, manifest
        )
        done.append(entry["original_name"])
        print(json.dumps({"archived": entry["original_name"], "ratio": entry["ratio"]}))

    summary = {
        "archived": done,
        "success": len(done),
        "target": len(epochs),
        "free_gib": round(_free_gib(), 4),
        "manifest": str(manifest_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
