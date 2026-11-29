"""Diagnostic only: localize the fresh-vs-resumed delta on the CPU backend.

Fresh process F trains two epochs in one pass. Resumed path R trains epoch 1,
dumps the epoch checkpoint the loop writes, then reloads it and trains epoch 2.
On CPU there is no cuDNN RNN dropout descriptor, so any residual delta here
points to a missing persisted RNG; parity here would attribute the GPU delta
to the rebuilt cuDNN RNN module's non-persisted dropout seed.

Run with the project interpreter from the code/ directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data  # noqa: E402
from nwlm import training  # noqa: E402

ACC = Path(__file__).resolve().parent
training.get_device = lambda: torch.device("cpu")


def make_cfg(out: Path, res: Path) -> Config:
    return Config(
        data_dir=ACC / "books8",
        output_dir=out,
        results_dir=res,
        context_len=16,
        embed_dim=64,
        hidden_dim=64,
        num_layers=2,
        dropout=0.3,
        batch_size=32,
        epochs=2,
        seed=42,
        num_workers=0,
        max_train_tokens=20_000,
        max_eval_tokens=5_000,
        smoke_test=False,
    )


def summarize(metrics: dict) -> dict:
    return {
        "best_val_loss": metrics["best_val_loss"],
        "id_ppl": metrics["test_id"]["perplexity"],
        "id_word_ppl": metrics["test_id"]["subsets"]["word_target"]["perplexity"],
        "ood_ppl": metrics["test_ood"]["perplexity"],
        "ood_word_ppl": metrics["test_ood"]["subsets"]["word_target"]["perplexity"],
    }


def main() -> None:
    f_out, f_res = ACC / "diag" / "F" / "ckpt", ACC / "diag" / "F" / "res"
    r1_out, r1_res = ACC / "diag" / "R1" / "ckpt", ACC / "diag" / "R1" / "res"
    r2_out, r2_res = ACC / "diag" / "R2" / "ckpt", ACC / "diag" / "R2" / "res"

    cfg_f = make_cfg(f_out, f_res)
    data = prepare_data(cfg_f, download=False, verbose=False)

    metrics_f = training.train_variant(cfg_f, data, "basic", verbose=False)

    cfg_r1 = make_cfg(r1_out, r1_res)
    cfg_r1 = Config(**{**cfg_r1.__dict__, "epochs": 1})
    training.train_variant(cfg_r1, data, "basic", verbose=False)
    ckpt = r1_out / "epoch_01.pt"
    # The diagnostic's epoch-1 scratch run records epochs=1 in its config; align
    # it to the two-epoch schedule the resumed continuation expects.
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved["config"]["epochs"] = 2
    torch.save(saved, ckpt)

    cfg_r2 = make_cfg(r2_out, r2_res)
    metrics_r = training.train_variant(
        cfg_r2, data, "basic", verbose=False, resume_path=ckpt
    )

    f_row, r_row = summarize(metrics_f), summarize(metrics_r)
    print("F fresh :", {k: round(v, 8) for k, v in f_row.items()})
    print("R resume:", {k: round(v, 8) for k, v in r_row.items()})
    for key in f_row:
        print(f"{key:16s} F-R diff={abs(f_row[key] - r_row[key]):.3e}")


if __name__ == "__main__":
    main()
