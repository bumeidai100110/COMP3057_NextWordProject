"""Minimal GPU repro: does a resumed second epoch diverge from a fresh one?

Paths:
  F : build once, train epoch 1, keep training epoch 2 in the same process.
  R : rebuild model/optimizer, restore the epoch-1 snapshot, train epoch 2.

For each dropout setting we compare epoch-2 first-batch loss and mean loss.
Diagnostic only; no real arm, no clock lock.
"""

from __future__ import annotations

import copy
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 32
HID = 32
SEQ = 8
N = 256
BS = 32


class TinyLSTM(nn.Module):
    def __init__(self, lstm_dropout: float, ext_dropout: float) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16, padding_idx=0)
        self.lstm = nn.LSTM(
            16, HID, num_layers=2, dropout=lstm_dropout, batch_first=True
        )
        self.drop = nn.Dropout(ext_dropout)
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


def run(lstm_dropout: float, ext_dropout: float, cudnn: bool = True) -> tuple[list[float], list[float]]:
    torch.backends.cudnn.enabled = cudnn
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    data = make_data()
    tg = torch.randint(1, VOCAB, (N,))

    gen_f = torch.Generator().manual_seed(42)
    model_f = TinyLSTM(lstm_dropout, ext_dropout).cuda()
    opt_f = torch.optim.AdamW(model_f.parameters(), lr=5e-4)
    epoch(model_f, opt_f, data, gen_f, tg)
    snap = snapshot(model_f, opt_f, gen_f)
    losses_f = epoch(model_f, opt_f, data, gen_f, tg)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    gen_r = torch.Generator().manual_seed(42)
    model_r = TinyLSTM(lstm_dropout, ext_dropout).cuda()
    opt_r = torch.optim.AdamW(model_r.parameters(), lr=5e-4)
    restore(model_r, opt_r, snap, gen_r)
    losses_r = epoch(model_r, opt_r, data, gen_r, tg)
    return losses_f, losses_r


def main() -> None:
    cases = [
        ("both 0.3 cudnn", 0.3, 0.3, True),
        ("lstm only 0.3 cudnn", 0.3, 0.0, True),
        ("lstm only 0.3 native", 0.3, 0.0, False),
        ("both 0.3 native", 0.3, 0.3, False),
    ]
    for label, lstm_d, ext_d, cudnn in cases:
        f, r = run(lstm_d, ext_d, cudnn)
        diffs = [abs(a - b) for a, b in zip(f, r)]
        print(f"{label:22s} F mean={sum(f)/len(f):.6f} R mean={sum(r)/len(r):.6f} "
              f"max diff={max(diffs):.3e}")


if __name__ == "__main__":
    main()
