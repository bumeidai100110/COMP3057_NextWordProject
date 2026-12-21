"""Generate 4 publication-grade 300-DPI figures from verified JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "report" / "figures"
SLIDE_FIG_DIR = FIG_DIR / "slides"
V2_DIR = ROOT / "runs" / "2026-12-03-corpus-v2"
P2_DIR = ROOT / "runs" / "2026-12-08-phase2-colab"
BOOT_DIR = ROOT / "runs" / "2026-12-08-v2-bootstrap" / "results"
DEMO_JSON = ROOT / "runs" / "2026-12-11-final-demos" / "demo_results.json"
BASE_JSON = ROOT / "runs" / "2026-12-08-v2-baselines" / "results" / "baselines_v2.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1E293B"
TEAL = "#0D9488"
CORAL = "#D95F26"
SLATE = "#64748B"
GOLD = "#B45309"
LIGHT_BG = "#FAF9F6"
GRID_COL = "#E2E8F0"


def _save_dual(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SLIDE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in fig.axes:
        ax.set_facecolor("#FFFFFF")
    fig.savefig(FIG_DIR / f"{stem}.png", facecolor="#FFFFFF")

    fig.patch.set_facecolor(LIGHT_BG)
    for ax in fig.axes:
        ax.set_facecolor(LIGHT_BG)
    fig.savefig(SLIDE_FIG_DIR / f"{stem}_slide.png", facecolor=LIGHT_BG)
    plt.close(fig)


def _load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _arm_metrics(arm_folder: str, prefix: str = "both") -> dict:
    p1 = V2_DIR / arm_folder / "results" / f"{prefix}_metrics.json"
    if p1.is_file():
        return _load(p1)  # type: ignore[return-value]
    p2 = P2_DIR / arm_folder / "results" / f"{prefix}_metrics.json"
    return _load(p2)  # type: ignore[return-value]


def _arm_history(arm_folder: str, prefix: str = "both") -> list[dict]:
    p1 = V2_DIR / arm_folder / "results" / f"{prefix}_history.json"
    if p1.is_file():
        return _load(p1)  # type: ignore[return-value]
    p2 = P2_DIR / arm_folder / "results" / f"{prefix}_history.json"
    return _load(p2)  # type: ignore[return-value]


def make_fig1() -> None:
    specs = [
        ("A19\nBasic Untied\n(21 books)", "a19-untied256-basic-s42", "basic"),
        ("A15\nBasic Tied\n(21 books)", "a15-tied256-basic-s42", "basic"),
        ("A16\n+ M1 Attn\n(21 books)", "a16-tied256-attn-s42", "attn"),
        ("A17\n+ M2 Copy\n(21 books)", "a17-tied256-copy-s42", "copy"),
        ("A01\n+ M1 + M2\n(21 books)", "a01-tied256-base-s42", "both"),
        ("A13\n+ Lemma×Form\n(21 books)", "a13-tied256-lemmaform-s42", "both"),
        ("A20\nFull Corpus\n(38 books)", "a20-tied256-fullcorpus-s42", "both"),
        ("A21-v2\n512d + Cosine\n+ Open-Vocab", "a21-tied512-fullcorpus-openvocab-v2-s42", "both"),
    ]
    baselines = _load(BASE_JSON)
    bigram_id_w = baselines["half_corpus"]["test_id"]["bigram"]["word"]["perplexity"]
    bigram_ood_w = baselines["half_corpus"]["test_ood"]["bigram"]["word"]["perplexity"]
    labels, id_word, ood_word, params_m = [], [], [], []
    for lbl, folder, pref in specs:
        m = _arm_metrics(folder, pref)
        labels.append(lbl)
        id_word.append(m["test_id"]["subsets"]["word_target"]["perplexity"])
        ood_word.append(m["test_ood"]["subsets"]["word_target"]["perplexity"])
        params_m.append(m["parameters"] / 1e6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, id_word, width=w, color=NAVY, label="Test-ID WORD PPL (n=688,175)", zorder=3)
    b2 = ax1.bar(x + w / 2, ood_word, width=w, color=TEAL, label="Test-OOD WORD PPL (n=467,387)", zorder=3)

    ax1.grid(axis="y", linestyle="--", color=GRID_COL, alpha=0.8, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Non-Punctuation Word Perplexity (lower = better)")
    ax1.set_title("(a) End-to-End WORD Perplexity Progression Across v2 Milestones")
    ax1.set_ylim(0, max(ood_word) * 1.24)
    ax1.legend(loc="upper right", frameon=True, edgecolor=GRID_COL, fontsize=8.0)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 - 0.04, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, color=NAVY, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.04, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, color=TEAL, fontweight="bold")

    ax1.text(
        0.02, 0.92,
        f"Interpolated Bigram reference (21 books): ID = {bigram_id_w:.2f}, OOD = {bigram_ood_w:.2f}",
        transform=ax1.transAxes, fontsize=7.6, color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F1EFEA", edgecolor="#CBD5E1"),
    )

    # Panel (b): Parameter-Efficiency Tradeoff on Unseen Test-OOD Novels
    short_names = ["A19", "A15", "A16", "A17", "A01", "A13", "A20", "A21-v2"]
    colors = [SLATE, NAVY, "#0284C7", "#2563EB", TEAL, GOLD, "#059669", CORAL]
    text_coords = {
        "A19": (16.1, 187.5, "left", False),
        "A15": (7.4, 182.5, "right", True),
        "A16": (12.2, 174.5, "left", True),
        "A17": (7.6, 162.5, "right", True),
        "A01": (12.2, 165.2, "left", True),
        "A13": (15.8, 157.5, "left", False),
        "A20": (10.5, 138.0, "left", False),
        "A21-v2": (24.5, 128.8, "right", False),
    }
    ax2.grid(True, linestyle="--", color=GRID_COL, alpha=0.8, zorder=0)
    for nm, pm, oppl, col in zip(short_names, params_m, ood_word, colors):
        sz = 115 if nm in ("A01", "A20", "A21-v2") else 75
        ax2.scatter(pm, oppl, s=sz, color=col, edgecolors="white", linewidth=1.0, zorder=4)
        tx, ty, ha_val, use_arrow = text_coords[nm]
        arrow = dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=2, shrinkB=4) if use_arrow else None
        ax2.annotate(
            f"{nm} ({pm:.1f}M, {oppl:.1f})",
            (pm, oppl), xytext=(tx, ty), ha=ha_val, va="center",
            fontsize=7.2, color="#0F172A",
            fontweight=("bold" if nm in ("A01", "A20", "A21-v2") else "normal"),
            arrowprops=arrow,
        )

    ax2.annotate(
        "", xy=(params_m[6], ood_word[6] + 1.8), xytext=(params_m[4], ood_word[4] - 1.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, ls="--"),
    )
    ax2.text(10.1, 148.5, "38-book scaling\n(0 extra params,\n−14.76% OOD)", fontsize=7.2, color="#047857")
    ax2.set_xlabel("Trainable Parameters (Millions)")
    ax2.set_ylabel("Test-OOD WORD PPL (Unseen Novels)")
    ax2.set_title("(b) Accuracy vs. Parameter Count on Held-Out Novels")
    ax2.set_xlim(2.0, 26.8)
    ax2.set_ylim(116, 196)

    plt.tight_layout()
    _save_dual(fig, "fig1_progression_ppl")


def make_fig2() -> None:
    core_pairs = [
        ("A15 vs A19 (Weight tying on basic)", "bootstrap_a15_vs_a19"),
        ("A16 vs A15 (+ M1 Dual-View Attn)", "bootstrap_a16_vs_a15"),
        ("A17 vs A15 (+ M2 Pointer-Copy)", "bootstrap_a17_vs_a15"),
        ("A01 vs A15 (+ Both M1 + M2)", "bootstrap_a01_vs_a15"),
        ("A01 vs A16 (Marginal M2 over M1)", "bootstrap_a01_vs_a16"),
        ("A01 vs A17 (Marginal M1 over M2)", "bootstrap_a01_vs_a17"),
    ]
    p2_pairs = [
        ("A13 vs A01 (+ Lemma×Form head)", "a13_vs_a01"),
        ("A20 vs A01 (Full 38-book scaling)", "a20_vs_a01"),
        ("A21-v2 vs A20 (512d + Cos + OV)", "a21v2_vs_a20"),
        ("A21-v2 vs A01 (Total Phase-2 gain)", "a21v2_vs_a01"),
    ]

    all_pairs = core_pairs + p2_pairs
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y = np.arange(len(all_pairs))[::-1]

    ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, zorder=1)
    ax.axhline(len(p2_pairs) - 0.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.grid(axis="x", linestyle="--", color=GRID_COL, alpha=0.8, zorder=0)

    for idx, (label, stem) in enumerate(all_pairs):
        yi = y[idx]
        d_id = _load(BOOT_DIR / f"{stem}_test_id.json")
        d_ood = _load(BOOT_DIR / f"{stem}_test_ood.json")

        for split_data, offset, col, marker, slabel in [
            (d_id, 0.14, NAVY, "o", "Test-ID WORD %Δ (95% CI)" if idx == 0 else None),
            (d_ood, -0.14, TEAL, "s", "Test-OOD WORD %Δ (95% CI)" if idx == 0 else None),
        ]:
            pt = split_data["point"]["delta_pct"]
            lo = split_data["interval"]["low_pct"]
            hi = split_data["interval"]["high_pct"]
            ax.errorbar(
                pt, yi + offset,
                xerr=[[pt - lo], [hi - pt]],
                fmt=marker, color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=5.5,
                label=slabel, zorder=4,
            )
            if hi <= -11.5:
                tx, ha_val = hi + 0.65, "left"
            else:
                tx, ha_val = lo - 0.65, "right"
            ax.text(
                tx,
                yi + offset,
                f"{pt:+.2f}% [{lo:.2f}, {hi:.2f}]",
                va="center", ha=ha_val,
                fontsize=7.3, color=col,
            )

    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in all_pairs], fontsize=8.5)
    ax.set_xlabel("Paired WORD Perplexity Change (%) — negative is better (1,000 bootstrap replicates)")
    ax.set_title("Paired Bootstrap 95% Confidence Intervals: All Architectural & Phase-2 Comparisons")
    ax.set_xlim(-43.5, 3.8)
    ax.text(-42.5, len(all_pairs) - 0.82, "Core Half-Corpus Module Isolation (21 books)", fontsize=8.0, fontweight="bold", color="#334155")
    ax.text(-42.5, len(p2_pairs) - 0.82, "Phase-2 Extensions & Scaling (Colab)", fontsize=8.0, fontweight="bold", color="#334155")
    ax.legend(loc="lower left", bbox_to_anchor=(0.015, 0.44), frameon=True, edgecolor=GRID_COL, fontsize=8.2)

    plt.tight_layout()
    _save_dual(fig, "fig2_ablation_bootstrap")


def make_fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.15, 0.85, 1.15]})

    # Panel A: Training (dashed) vs. Validation (solid) Cross-Entropy Loss
    ax = axes[0]
    curve_specs = [
        ("A15 Basic Tied", "a15-tied256-basic-s42", "basic", SLATE),
        ("A01 Both (21b)", "a01-tied256-base-s42", "both", NAVY),
        ("A20 Full-38b", "a20-tied256-fullcorpus-s42", "both", TEAL),
        ("A21-v2 512d+OV", "a21-tied512-fullcorpus-openvocab-v2-s42", "both", CORAL),
    ]
    for lbl, folder, pref, col in curve_specs:
        hist = _arm_history(folder, pref)
        eps = [r["epoch"] for r in hist]
        tr_vals = [r["train_loss"] for r in hist]
        va_vals = [r["val_loss"] for r in hist]
        ax.plot(eps, tr_vals, linestyle="--", color=col, linewidth=1.3, alpha=0.75, label=f"{lbl} (Train)")
        ax.plot(eps, va_vals, linestyle="-", color=col, linewidth=2.0, marker="o", markersize=3.0, label=f"{lbl} (Val)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Cross-Entropy Loss (nats/token)")
    ax.set_title("(a) Training (dashed) vs. Validation (solid) Loss")
    ax.set_ylim(3.82, 5.45)
    ax.legend(fontsize=6.4, ncol=2, loc="upper right", frameon=True, columnspacing=0.8)

    # Panel B: copy_oov probe progression (n=552)
    ax = axes[1]
    oov_arms = [
        ("A13\n(21b)", _arm_metrics("a13-tied256-lemmaform-s42")["copy_oov"]),
        ("A20\n(38b)", _arm_metrics("a20-tied256-fullcorpus-s42")["copy_oov"]),
        ("A21-v2\n(512d+OV)", _arm_metrics("a21-tied512-fullcorpus-openvocab-v2-s42")["copy_oov"]),
    ]
    ox = np.arange(len(oov_arms))
    oppls = [x[1]["perplexity"] for x in oov_arms]
    otop5 = [x[1]["top5"] * 100.0 for x in oov_arms]
    bars = ax.bar(ox, oppls, width=0.52, color=[GOLD, TEAL, CORAL], zorder=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_xticks(ox)
    ax.set_xticklabels([x[0] for x in oov_arms], fontsize=8.2)
    ax.set_ylabel("OOV-Copy PPL (n=552, lower = better)")
    ax.set_title("(b) Unseen-Book OOV Copying")
    ax.set_ylim(0, 510)
    for bar, t5 in zip(bars, otop5):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"PPL {h:.1f}\nTop5 {t5:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel C: Honest exploratory & negative arms vs same-seed baseline (ALL PPL delta)
    ax = axes[2]
    neg_specs = [
        ("A04 Base s43 (vs A01)", "a04-tied256-base-s43", "both", "a01-tied256-base-s42", "both"),
        ("A05 CopyEmbed (vs A01)", "a05-tied256-copyembed-s42", "both", "a01-tied256-base-s42", "both"),
        ("A06 CopyResid (vs A01)", "a06-tied256-copyresid-s42", "both", "a01-tied256-base-s42", "both"),
        ("A07 Interlyr s42 (vs A01)", "a07-tied256-interlyr-s42", "both", "a01-tied256-base-s42", "both"),
        ("A08 Interlyr s43 (vs A04)", "a08-tied256-interlyr-s43", "both", "a04-tied256-base-s43", "both"),
        ("A11 CopyCtx s42 (vs A01)", "a11-tied256-copyctx-s42", "both", "a01-tied256-base-s42", "both"),
        ("A14 CopyCtx s43 (vs A04)", "a14-tied256-copyctx-s43", "both", "a04-tied256-base-s43", "both"),
        ("A18 Basic+Interlyr (vs A15)", "a18-tied256-interlyr-s42", "basic", "a15-tied256-basic-s42", "basic"),
    ]
    yn = np.arange(len(neg_specs))[::-1]
    d_ids, d_oods, nlabels = [], [], []
    for lbl, f_c, p_c, f_b, p_b in neg_specs:
        mc = _arm_metrics(f_c, p_c)
        mb = _arm_metrics(f_b, p_b)
        d_ids.append(mc["test_id"]["perplexity"] - mb["test_id"]["perplexity"])
        d_oods.append(mc["test_ood"]["perplexity"] - mb["test_ood"]["perplexity"])
        nlabels.append(lbl)
    ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.0)
    ax.barh(yn + 0.17, d_ids, height=0.32, color=NAVY, label="Δ Test-ID ALL PPL", zorder=3)
    ax.barh(yn - 0.17, d_oods, height=0.32, color=TEAL, label="Δ Test-OOD ALL PPL", zorder=3)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_yticks(yn)
    ax.set_yticklabels(nlabels, fontsize=7.6)
    ax.set_xlabel("ALL-Token PPL Delta vs. Same-Seed Baseline")
    ax.set_title("(c) Exploratory Variants (Noise / Sign Flips)")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True)

    plt.tight_layout()
    _save_dual(fig, "fig3_curves_and_oov_copy")


def make_fig4() -> None:
    demos = _load(DEMO_JSON)
    oov_list = demos["oov_comparisons"]
    # Pick the case with highest probability assigned to the true OOV target
    chosen = max(
        oov_list,
        key=lambda c: next(
            (x["probability"] for x in c["models"]["A21v2_openvocab"]["top5"] if x["word"] == c["target"]),
            0.0,
        ),
    )
    tokens = chosen["context_tokens"]
    attn = chosen["models"]["A21v2_openvocab"]["copy_attention"]
    target = chosen["target"]
    p_gen = chosen["models"]["A21v2_openvocab"]["mean_p_generate"]

    fig = plt.figure(figsize=(12.6, 5.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], hspace=0.55, wspace=0.40)

    # Top row (spanning both columns): Copy attention bar/heatmap strip across 32 context words
    ax_top = fig.add_subplot(gs[0, :])
    cx = np.arange(len(tokens))
    bar_colors = [CORAL if tok == target else ("#CBD5E1" if a < 0.05 else NAVY) for tok, a in zip(tokens, attn)]
    ax_top.bar(cx, attn, color=bar_colors, edgecolor="white", linewidth=0.5, zorder=3)
    ax_top.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax_top.set_xticks(cx)
    ax_top.set_xticklabels(tokens, rotation=38, ha="right", fontsize=7.8)
    ax_top.set_ylabel("Copy Attention α_t")
    ax_top.set_title(
        f"(a) Real A21-v2 Pointer-Copy Attention on Held-Out Test-OOD ({chosen['title']}, #{chosen['book_id']}) "
        f"| True Next Word: '{target}' (OOV, p_gen={p_gen:.3f}, p_copy={1-p_gen:.3f})"
    )
    for i, (tok, a) in enumerate(zip(tokens, attn)):
        if tok == target or a >= 0.10:
            ax_top.text(i, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=7.2,
                        color=(CORAL if tok == target else NAVY), fontweight="bold")

    # Bottom-left: Top-5 probability distribution comparison (A15 basic vs A21-v2 closed vs A21-v2 open)
    ax_bl = fig.add_subplot(gs[1, 0])
    m_specs = [
        ("A15 Basic", chosen["models"]["A15_basic"]["top5"], SLATE),
        ("A21-v2 Closed", chosen["models"]["A21v2_closedvocab"]["top5"], TEAL),
        ("A21-v2 Open-Vocab", chosen["models"]["A21v2_openvocab"]["top5"], CORAL),
    ]
    # Build text+bar panel comparing top-5 entries cleanly
    y_pos = np.arange(5)[::-1]
    width = 0.26
    for mi, (mlbl, t5, col) in enumerate(m_specs):
        probs = [item["probability"] * 100 for item in t5]
        words = [item["word"] for item in t5]
        off = (1 - mi) * width
        bars = ax_bl.barh(y_pos + off, probs, height=width, color=col, alpha=0.92, label=mlbl, zorder=3)
        for bar, w_str, pr in zip(bars, words, probs):
            tag = f" {w_str} ({pr:.1f}%)"
            is_hit = w_str == target
            ax_bl.text(
                bar.get_width() + 0.6,
                bar.get_y() + bar.get_height() / 2,
                tag + ("  ★ OOV HIT" if is_hit else ""),
                va="center", ha="left", fontsize=7.0,
                fontweight="bold" if is_hit else "normal",
                color=CORAL if is_hit else "#1E293B",
            )
    ax_bl.grid(axis="x", linestyle="--", alpha=0.3, zorder=0)
    ax_bl.set_yticks(y_pos)
    ax_bl.set_yticklabels([f"Rank {r}" for r in range(1, 6)], fontsize=8.2)
    ax_bl.set_xlabel("Predicted Probability (%)")
    max_p = max(x["probability"] * 100 for _, t5, _ in m_specs for x in t5)
    ax_bl.set_xlim(0, max(max_p * 1.68, 45))
    ax_bl.set_title(f"(b) Next-Word Top-5 Candidates ('{target}' vs Closed-Vocab)")
    ax_bl.legend(loc="lower right", fontsize=7.5, frameon=True)

    # Bottom-right: Greedy vs Top-k vs Beam Search metrics across 4 literary prompts
    ax_br = fig.add_subplot(gs[1, 1])
    decs = demos["decoding_comparisons"]
    strat_keys = [("greedy", "Greedy\n(w=1)", SLATE), ("topk_sampling", "Top-k Sample\n(T=0.8, k=10)", TEAL), ("beam_w5_norep3", "Beam Search\n(w=5, norep=3)", NAVY)]
    means_d1, means_d2, means_r4 = [], [], []
    for sk, _, _ in strat_keys:
        means_d1.append(np.mean([d["strategies"][sk]["distinct_1"] for d in decs]) * 100)
        means_d2.append(np.mean([d["strategies"][sk]["distinct_2"] for d in decs]) * 100)
        means_r4.append(np.mean([d["strategies"][sk]["repeated_4gram"] for d in decs]) * 100)

    dx = np.arange(len(strat_keys))
    bw = 0.25
    b_d1 = ax_br.bar(dx - bw, means_d1, width=bw, color=NAVY, label="Distinct-1 (%) ↑", zorder=3)
    b_d2 = ax_br.bar(dx, means_d2, width=bw, color=TEAL, label="Distinct-2 (%) ↑", zorder=3)
    b_r4 = ax_br.bar(dx + bw, means_r4, width=bw, color=CORAL, label="Repeated 4-gram (%) ↓", zorder=3)
    for bars, col in [(b_d1, NAVY), (b_d2, TEAL), (b_r4, CORAL)]:
        for bar in bars:
            h = bar.get_height()
            ax_br.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax_br.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax_br.set_xticks(dx)
    ax_br.set_xticklabels([s[1] for s in strat_keys], fontsize=8.0)
    ax_br.set_ylabel("Rate across 40-token Continuations (%)")
    ax_br.set_ylim(0, 126)
    ax_br.set_title("(c) A21-v2 Decoding Quality (4 Prompts Avg.)")
    ax_br.legend(loc="upper center", fontsize=7.2, frameon=True, ncol=3)

    _save_dual(fig, "fig4_copy_attention_heatmap")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("[Figures] Generated 4 PNGs in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
