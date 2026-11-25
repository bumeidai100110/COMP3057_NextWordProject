"""Stage 3 artifact self-check: schema, provenance, table sha256, checkpoint reload.

Verifies that the M1 / M2 metrics and history JSONs parse, carry the six
provenance keys and the warm-start key groups, that the five morphology-table
sha256 digests in the metrics match the files on disk, and that both checkpoints
reload with an intact state dict and the correct variant tag.

Exit code 0 when every check passes; 1 otherwise. Log lines are also written to
``runs/tests/logs/MODEL-06.txt``.
"""

import hashlib
import json
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
MORPH = REPO / "runs" / "2026-11-26-morph"
LOG = REPO / "runs" / "tests" / "logs" / "MODEL-06.txt"

FILES = [
    "lemma_vocab.json",
    "surface_map.json",
    "form_table.json",
    "morph_stats.json",
    "oov_analysis.json",
]
PROV_KEYS = {
    "git_commit", "git_dirty", "python_version",
    "torch_version", "device", "seed",
}
WS_KEYS = [
    "source", "loaded_keys", "missing_keys",
    "unexpected_keys", "lemma_rows_initialized", "fallback_used",
]


def main() -> int:
    """Run all Stage-3 artifact checks and persist the MODEL-06 log."""
    lines = ["=== Morph artifact schema / sha256 / checkpoint reload ==="]
    ok = True
    sha = {
        f: hashlib.sha256((MORPH / "data" / f).read_bytes()).hexdigest()
        for f in FILES
    }

    for variant in ["m1", "m2"]:
        metrics = json.load(open(
            MORPH / "results" / f"{variant}_metrics.json", encoding="utf-8"))
        history = json.load(open(
            MORPH / "results" / f"{variant}_history.json", encoding="utf-8"))
        prov = metrics["provenance"]
        warm = metrics["warm_start"]

        prov_ok = set(prov) == PROV_KEYS
        ws_ok = all(key in warm for key in WS_KEYS)
        sha_ok = all(metrics["table_sha256"][f] == sha[f] for f in FILES)

        ckpt = torch.load(
            MORPH / "checkpoints" / f"{variant}.pt",
            map_location="cpu", weights_only=False,
        )
        state = ckpt["model_state_dict"]

        lines.append(
            f"{variant}: provenance6={prov_ok} warm_start_keys={ws_ok} "
            f"sha256_match={sha_ok} history_rows={len(history)} "
            f"ckpt_state_keys={len(state)} variant={ckpt['variant']}"
        )
        ok = ok and prov_ok and ws_ok and sha_ok and ckpt["variant"] == variant

    lines.append(f"ALL ARTIFACT CHECKS PASS: {ok}")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
