"""Read-only archive probe for one A19 checkpoint.

Operates on a copied checkpoint; the original checkpoint under
checkpoints/ is never opened for write. Produces a slim weights-only
bundle, validates it, lossless-compresses the copy, and writes a JSON
report. No batch archiving, no deletion of training artifacts.
"""
from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
ORIG_COPY = HERE / "epoch_01.orig.pt"
SLIM = HERE / "epoch_01.weights.pt"
ZIP = HERE / "epoch_01.lossless.zip"
REPORT = HERE / "probe_report.json"

STRUCTURE_KEYS = [
    "schema_version",
    "version",
    "variant",
    "epoch",
    "best_val_loss",
    "rnn_backend",
]


def tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _walk_tensors(obj, elements: list[int], bytes_: list[int], leaves: list[int]) -> None:
    if torch.is_tensor(obj):
        elements.append(obj.numel())
        bytes_.append(tensor_bytes(obj))
        leaves.append(1)
    elif isinstance(obj, dict):
        for value in obj.values():
            _walk_tensors(value, elements, bytes_, leaves)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _walk_tensors(value, elements, bytes_, leaves)


def state_tensor_stats(state: dict) -> dict:
    elements: list[int] = []
    bytes_: list[int] = []
    leaves: list[int] = []
    _walk_tensors(state, elements, bytes_, leaves)
    return {
        "tensors": len(leaves),
        "elements": int(sum(elements)),
        "bytes": int(sum(bytes_)),
    }


def main() -> None:
    payload = torch.load(ORIG_COPY, map_location="cpu", weights_only=False)
    assert isinstance(payload, dict), "checkpoint is not a dict"

    top_keys = sorted(payload.keys())
    model_sd = payload["model_state_dict"]
    opt_sd = payload.get("optimizer_state_dict") or {}
    best_sd = payload.get("best_state_dict")

    model_stats = state_tensor_stats(model_sd)
    opt_stats = state_tensor_stats(opt_sd)
    best_stats = state_tensor_stats(best_sd) if isinstance(best_sd, dict) else None

    config = payload.get("config") or {}
    tie_weights = bool(config.get("tie_weights"))
    vocab_size = config.get("vocab_size")

    slim = {
        "schema_version": payload.get("schema_version", payload.get("version", 1)),
        "version": 1,
        "variant": payload.get("variant"),
        "epoch": payload.get("epoch"),
        "best_val_loss": payload.get("best_val_loss"),
        "rnn_backend": payload.get("rnn_backend"),
        "tie_weights": tie_weights,
        "vocab_size": vocab_size,
        "config": config,
        "model_state_dict": model_sd,
    }
    torch.save(slim, SLIM)

    loaded = torch.load(SLIM, map_location="cpu", weights_only=False)
    slim_model = loaded["model_state_dict"]
    orig_keys = set(model_sd.keys())
    slim_keys = set(slim_model.keys())
    missing = sorted(orig_keys - slim_keys)
    extra = sorted(slim_keys - orig_keys)
    key_match = not missing and not extra

    rng = random.Random(20261207)
    sample_names = rng.sample(sorted(orig_keys), 3)
    samples = []
    all_equal = True
    for name in sample_names:
        a = model_sd[name]
        b = slim_model[name]
        equal = torch.equal(a, b)
        all_equal = all_equal and equal
        samples.append(
            {
                "key": name,
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "elements": int(a.numel()),
                "equal": bool(equal),
            }
        )

    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(ORIG_COPY, arcname="epoch_01.pt")

    original_bytes = ORIG_COPY.stat().st_size
    slim_bytes = SLIM.stat().st_size
    zip_bytes = ZIP.stat().st_size

    report = {
        "original_bytes": original_bytes,
        "slim_bytes": slim_bytes,
        "slim_ratio": round(slim_bytes / original_bytes, 6),
        "zip_bytes": zip_bytes,
        "zip_ratio": round(zip_bytes / original_bytes, 6),
        "top_keys": top_keys,
        "model_state_dict": model_stats,
        "optimizer_state_dict": opt_stats,
        "best_state_dict": best_stats,
        "optimizer_byte_share_of_model": round(
            opt_stats["bytes"] / max(model_stats["bytes"], 1), 6
        ),
        "optimizer_byte_share_of_file": round(
            opt_stats["bytes"] / max(original_bytes, 1), 6
        ),
        "validation": {
            "slim_loads": True,
            "key_set_match": key_match,
            "missing_keys": missing,
            "extra_keys": extra,
            "all_three_equal": bool(all_equal),
            "samples": samples,
        },
        "dropped_keys": [
            "optimizer_state_dict",
            "best_state_dict",
            "patience_counter",
            "history",
            "rng",
            "shuffle_generator",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
