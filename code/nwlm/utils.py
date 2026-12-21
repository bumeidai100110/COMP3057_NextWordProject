"""Small shared helpers."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def force_cpu() -> bool:
    """True when the run is pinned to CPU via the ``NWLM_FORCE_CPU`` switch."""
    return os.environ.get("NWLM_FORCE_CPU", "") == "1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if force_cpu():
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def jsonable(value: Any) -> Any:
    """Return a JSON-encodable copy, converting ``Path`` objects to ``str``.

    Recurses through dicts, lists and tuples so a nested ``Path`` that leaked
    into a config snapshot, manifest, metrics payload or stats block cannot
    break ``json.dump``. Values already encodable are returned unchanged.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key) if isinstance(key, Path) else key: jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def save_json(data, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(jsonable(data), f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    return f"{int(minutes)}m {sec:.0f}s"


class Stopwatch:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start


def plot_training_history(history: list[dict], path: str | Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [r["val_ppl"] for r in history])
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("perplexity")
    axes[1].set_title("Validation perplexity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results: dict, path: str | Path, metric: str = "top1") -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    variants = list(results)
    id_values = [results[v].get("test_id", {}).get(metric, 0.0) for v in variants]
    ood_values = [results[v].get("test_ood", {}).get(metric, 0.0) for v in variants]

    x = np.arange(len(variants))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, id_values, width, label="Test-ID")
    ax.bar(x + width / 2, ood_values, width, label="Test-OOD")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel(metric)
    ax.set_title(f"Model comparison: {metric}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
