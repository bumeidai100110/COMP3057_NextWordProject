"""Render the two comparison figures for the 40-book vs 20-book analysis.

Read-only against the repository: history JSONs are loaded from disk; all other
numbers are embedded below with their source JSON key. All figure text is
English to avoid missing CJK glyphs.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO, "report", "figures")

HIST_20 = os.path.join(
    REPO, r"runs\2026-11-28-b3-20books-retry6\results\both_history.json"
)
HIST_40 = os.path.join(
    REPO, r"runs\2026-11-29-b3-40books\results\both_history.json"
)

COLOR_20 = "#2c6fbb"
COLOR_40 = "#d1495b"
COLOR_CAN = "#9aa5b1"


def load_history(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fig1_train_val():
    h20 = load_history(HIST_20)
    h40 = load_history(HIST_40)

    ep20 = [r["epoch"] for r in h20]
    tr20 = [r["train_loss"] for r in h20]
    va20 = [r["val_loss"] for r in h20]
    ep40 = [r["epoch"] for r in h40]
    tr40 = [r["train_loss"] for r in h40]
    va40 = [r["val_loss"] for r in h40]

    best20 = min(h20, key=lambda r: r["val_loss"])
    best40 = min(h40, key=lambda r: r["val_loss"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    ax = axes[0]
    ax.plot(ep20, tr20, color=COLOR_20, marker="o", ms=3.5, lw=1.6,
            label="20-book arm")
    ax.plot(ep40, tr40, color=COLOR_40, marker="s", ms=3.5, lw=1.6,
            label="40-book arm")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title("Training loss by epoch")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(ep20, va20, color=COLOR_20, marker="o", ms=3.5, lw=1.6,
            label="20-book arm")
    ax.plot(ep40, va40, color=COLOR_40, marker="s", ms=3.5, lw=1.6,
            label="40-book arm")
    ax.scatter([best20["epoch"]], [best20["val_loss"]], color=COLOR_20,
               edgecolor="black", zorder=5, s=90, marker="*")
    ax.scatter([best40["epoch"]], [best40["val_loss"]], color=COLOR_40,
               edgecolor="black", zorder=5, s=90, marker="*")
    ax.annotate(
        f"best epoch {best20['epoch']}\nval {best20['val_loss']:.4f}",
        xy=(best20["epoch"], best20["val_loss"]),
        xytext=(best20["epoch"] - 12.5, best20["val_loss"] + 0.018),
        fontsize=8, color=COLOR_20,
        arrowprops=dict(arrowstyle="->", color=COLOR_20, lw=0.8),
    )
    ax.annotate(
        f"best epoch {best40['epoch']}\nval {best40['val_loss']:.4f}",
        xy=(best40["epoch"], best40["val_loss"]),
        xytext=(best40["epoch"] - 13.0, best40["val_loss"] - 0.030),
        fontsize=8, color=COLOR_40,
        arrowprops=dict(arrowstyle="->", color=COLOR_40, lw=0.8),
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("Validation loss by epoch (star = best checkpoint)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig1_train_val_curves.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_test_bars():
    # Word-target perplexity; point estimates and bootstrap intervals.
    # Canonical / 20-book: marginal word-target percentile bootstrap
    # (metrics-suite JSONs). 40-book: paired bootstrap vs 20-book mapped back
    # to the perplexity scale using the 20-book baseline.
    splits = ["Test-ID", "Test-OOD"]
    arms = ["Canonical (seed 42)", "20-book arm", "40-book arm"]
    colors = [COLOR_CAN, COLOR_20, COLOR_40]

    ppl = {
        "Canonical (seed 42)": [122.8137, 132.1327],
        "20-book arm": [100.5940, 84.9374],
        "40-book arm": [100.4825, 79.2477],
    }
    low = {
        "Canonical (seed 42)": [120.4711, 130.6073],
        "20-book arm": [98.6879, 83.9572],
        "40-book arm": [99.9469, 79.0014],
    }
    high = {
        "Canonical (seed 42)": [125.1196, 133.7693],
        "20-book arm": [102.4990, 85.8972],
        "40-book arm": [101.0135, 79.5027],
    }

    x = np.arange(len(splits))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    for i, arm in enumerate(arms):
        offset = (i - 1) * width
        vals = np.array(ppl[arm])
        err_low = vals - np.array(low[arm])
        err_high = np.array(high[arm]) - vals
        bars = ax.bar(x + offset, vals, width, yerr=[err_low, err_high],
                      color=colors[i], capsize=4,
                      error_kw=dict(lw=1.0, ecolor="#333333"), label=arm)
        for j, bar in enumerate(bars):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2.5,
                    f"{vals[j]:.4f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Word-target perplexity (lower is better)")
    ax.set_title("Word-target perplexity: canonical, 20-book and 40-book arms")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, 145)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig2_test_ppl_bars.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    p1 = fig1_train_val()
    p2 = fig2_test_bars()
    print(p1)
    print(p2)
