"""Native-backend parity check: fresh-fresh determinism and resume equality.

F1 : build once, train epoch 1, keep training epoch 2 in one process.
F2 : second independent fresh build from the same seed state.
R  : rebuild model/optimizer, restore the epoch-1 snapshot, train epoch 2.

Compares epoch-2 losses and final weights under cuDNN and under the native
CUDA RNN backend. Diagnostic only; no real arm, no clock lock.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 32
HID = 32
SEQ = 8
N = 256
BS = 32
LSTM_DROPOUT = 0.3
EXT_DROPOUT = 0.3


class TinyLSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16, padding_idx=0)
        self.lstm = nn.LSTM(
            16, HID, num_layers=2, dropout=LSTM_DROPOUT, batch_first=True
        )
        self.drop = nn.Dropout(EXT_DROPOUT)
        self.out = nn.Linear(HID, VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.emb(x))
        return F.log_softmax(self.out(self.drop(h[:, -1, :])), dim=-1)


def make_data() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(1, VOCAB, (N, SEQ), generator=g)


def snapshot(model, opt, gen) -> dict:
    return {
        "model": copy.deepcopy(model.state_dict()),
        "opt": copy.deepcopy(opt.state_dict()),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
        "gen": gen.get_state(),
    }


def restore(model, opt, snap, gen) -> None:
    model.load_state_dict(snap["model"])
    opt.load_state_dict(snap["opt"])
    torch.set_rng_state(snap["torch"])
    torch.cuda.set_rng_state_all(snap["torch_cuda"])
    np.random.set_state(snap["numpy"])
    random.setstate(snap["random"])
    gen.set_state(snap["gen"])


def fresh_state() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)


def epoch(model, opt, data, gen, targets) -> list[float]:
    model.train()
    order = torch.randperm(len(data), generator=gen)
    losses: list[float] = []
    for i in range(0, len(data), BS):
        idx = order[i : i + BS]
        x = data[idx].cuda()
        y = targets[idx].cuda()
        opt.zero_grad(set_to_none=True)
        loss = F.nll_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def run_one(data: torch.Tensor, targets: torch.Tensor):
    fresh_state()
    gen_f = torch.Generator().manual_seed(42)
    model_f = TinyLSTM().cuda()
    opt_f = torch.optim.AdamW(model_f.parameters(), lr=5e-4)
    epoch(model_f, opt_f, data, gen_f, targets)
    snap = snapshot(model_f, opt_f, gen_f)
    losses_f = epoch(model_f, opt_f, data, gen_f, targets)
    weights_f = copy.deepcopy(model.state_dict()) if False else copy.deepcopy(
        model_f.state_dict()
    )

    fresh_state()
    gen_f2 = torch.Generator().manual_seed(42)
    model_f2 = TinyLSTM().cuda()
    opt_f2 = torch.optim.AdamW(model_f2.parameters(), lr=5e-4)
    epoch(model_f2, opt_f2, data, gen_f2, targets)
    losses_f2 = epoch(model_f2, opt_f2, data, gen_f2, targets)
    weights_f2 = copy.deepcopy(model_f2.state_dict())

    fresh_state()
    gen_r = torch.Generator().manual_seed(42)
    model_r = TinyLSTM().cuda()
    opt_r = torch.optim.AdamW(model_r.parameters(), lr=5e-4)
    restore(model_r, opt_r, snap, gen_r)
    losses_r = epoch(model_r, opt_r, data, gen_r, targets)
    weights_r = copy.deepcopy(model_r.state_dict())

    return losses_f, weights_f, losses_f2, weights_f2, losses_r, weights_r


def max_weight_diff(a: dict, b: dict) -> float:
    worst = 0.0
    for key in a:
        worst = max(worst, float((a[key] - b[key]).abs().max()))
    return worst


def main() -> None:
    data = make_data()
    targets = torch.randint(1, VOCAB, (N,))
    for backend, enabled in [("cudnn", True), ("native", False)]:
        torch.backends.cudnn.enabled = enabled
        lf, wf, lf2, wf2, lr, wr = run_one(data, targets)
        diff_fresh = [abs(a - b) for a, b in zip(lf, lf2)]
        diff_resume = [abs(a - b) for a, b in zip(lf, lr)]
        print(
            f"[{backend}] F1 mean={sum(lf)/len(lf):.6f} F2 mean={sum(lf2)/len(lf2):.6f} "
            f"R mean={sum(lr)/len(lr):.6f}"
        )
        print(
            f"[{backend}] fresh-fresh max loss diff={max(diff_fresh):.3e} "
            f"weight diff={max_weight_diff(wf, wf2):.3e}"
        )
        print(
            f"[{backend}] fresh-resume max loss diff={max(diff_resume):.3e} "
            f"weight diff={max_weight_diff(wf, wr):.3e}"
        )


if __name__ == "__main__":
    main()
