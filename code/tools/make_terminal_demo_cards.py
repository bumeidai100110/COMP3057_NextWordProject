"""Render 2 ultra-crisp 300-DPI dark-mode terminal visuals directly from demo_5stage.json."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
DEMO_JSON = ROOT / "runs" / "2026-12-17-live-demo" / "demo_5stage.json"
FAIR_BEAM_JSON = ROOT / "runs" / "2026-12-18-beam-sweep" / "fair_beam_3models.json"
FIG_DIR = ROOT / "report" / "figures"

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

MONO = "DejaVu Sans Mono"
SANS = "DejaVu Sans"


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.14, zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))


def _window_chrome(ax, w, h, title: str):
    # Outer dark slate terminal window
    _rbox(ax, 0.0, 0.0, w, h, fc="#0B1120", ec="#334155", lw=1.6, r=0.18, zorder=1)
    # Top titlebar
    _rbox(ax, 0.0, h - 0.56, w, 0.56, fc="#1E293B", ec="#334155", lw=1.2, r=0.14, zorder=2)
    ax.add_patch(Rectangle((0.0, h - 0.56), w, 0.18, facecolor="#1E293B", edgecolor="none", zorder=2))
    # Traffic-light dots
    for dx, col in [(0.30, "#EF4444"), (0.54, "#F59E0B"), (0.78, "#10B981")]:
        ax.add_patch(Circle((dx, h - 0.28), 0.085, facecolor=col, edgecolor="none", zorder=3))
    ax.text(1.06, h - 0.29, title, fontfamily=SANS, fontsize=8.3, fontweight="bold", color="#CBD5E1", va="center", zorder=3)


def make_part1_card(data: dict) -> None:
    """9.6 x 6.0 in (aspect ~1.60:1) dark terminal showcase of the 5 progressive stages."""
    W, H = 14.0, 8.6
    fig, ax = plt.subplots(figsize=(9.6, 6.0), facecolor="#F8FAFC")
    ax.set_xlim(-0.08, W + 0.08)
    ax.set_ylim(-0.08, H + 0.08)
    ax.axis("off")

    _window_chrome(ax, W, H, f"PowerShell (CUDA)  ·  python code/tools/video_live_demo.py  ·  5 checkpoints ({data['elapsed_sec']:.2f}s)")

    # Prompt context block (fits comfortably inside W=14.0)
    _rbox(ax, 0.28, 6.96, W - 0.56, 0.90, fc="#111827", ec="#334155", lw=1.0, r=0.10, zorder=2)
    ax.text(0.46, 7.60, "$ python code/tools/video_live_demo.py   [Part 1: Held-Out Middlemarch #145 · Target: 'lydgate' (OOV)]",
            fontfamily=MONO, fontsize=8.0, fontweight="bold", color="#2DD4BF", va="center", zorder=3)
    ax.text(0.46, 7.22, 'Context (32w): "...interesting and agreeable . i hear that mr . [lydgate] is both . " " oh , mr . ___"',
            fontfamily=MONO, fontsize=7.6, color="#E2E8F0", va="center", zorder=3)

    stage_styles = {
        "A15_basic": ("1. A15 Basic Tied", "#64748B", "#162033", "#94A3B8", "Closed-vocab baseline guesses unrelated training names"),
        "A16_attn":  ("2. A16 + M1 Dual-View Attn", "#38BDF8", "#162033", "#7DD3FC", "Sharper contextual focus (~3x top-1 boost, still closed)"),
        "A17_copy":  ("3. A17 + M2 Pointer-Copy", "#F59E0B", "#1A2232", "#FCD34D", "Copy head locks onto 'lydgate', blocked by closed vocab"),
        "A01_both":  ("4. A01 Complete Core (M1+M2)", "#22D3EE", "#162033", "#67E8F9", "Best 21-book core model (ID 151.74 / OOD 163.28 WORD)"),
        "A21v2_ov":  ("5. A21-v2 38b 512d + Open-Vocab", "#10B981", "#0D2B26", "#34D399", "OPEN-VOCAB COPY ACTIVE -> OOV 'lydgate' hits Rank #1!"),
    }

    y_top = 6.80
    row_h = 1.14
    gap = 0.16
    for i, st in enumerate(data["part1_stages"]):
        y0 = y_top - (i + 1) * row_h - i * gap
        short_lbl, accent, fill, tag_col, note = stage_styles[st["key"]]
        is_final = st["key"] == "A21v2_ov"
        _rbox(ax, 0.28, y0, W - 0.56, row_h, fc=fill, ec=accent, lw=1.9 if is_final else 1.1, r=0.10, zorder=2)
        ax.add_patch(Rectangle((0.28, y0), 0.12, row_h, facecolor=accent, edgecolor="none", zorder=3))

        # Left column (x = 0.54 .. 7.10)
        params_m = st["params"] / 1e6
        ax.text(0.54, y0 + 0.85, f"{short_lbl}   [{params_m:.2f}M]",
                fontfamily=SANS, fontsize=9.0, fontweight="bold", color="#FFFFFF", va="center", zorder=3)

        if st["mean_p_generate"] is not None and st["copy_diagnostic"] is not None:
            cd = st["copy_diagnostic"]
            tele = f"p_gen={st['mean_p_generate']:.4f}  |  peak: '{cd['surface_token']}' (slot {cd['argmax_position']}, w={cd['weight']:.4f})"
        else:
            tele = note
        ax.text(0.54, y0 + 0.50, tele, fontfamily=MONO, fontsize=7.6, color=tag_col, va="center", zorder=3)
        if st["mean_p_generate"] is not None:
            ax.text(0.54, y0 + 0.20, note, fontfamily=SANS, fontsize=7.5, color="#94A3B8", va="center", zorder=3)

        # Subtle vertical separator between left info and right Top-3 bars
        ax.plot([7.28, 7.28], [y0 + 0.14, y0 + row_h - 0.14], color="#334155", linewidth=0.9, zorder=3)

        # Right column Top-3 horizontal bars (x = 7.48 .. 13.55)
        lbl_x = 7.48
        bar_x = 9.28
        bar_max_w = 2.75
        for rank, item in enumerate(st["top5"][:3]):
            ry = y0 + 0.84 - rank * 0.31
            word = item["word"]
            prob = item["probability"]
            is_oov_hit = is_final and rank == 0
            wcol = "#34D399" if is_oov_hit else "#E2E8F0"
            bcol = "#10B981" if is_oov_hit else accent
            ax.text(lbl_x, ry, f"#{rank+1} {word:<10s}", fontfamily=MONO, fontsize=7.8,
                    fontweight="bold" if is_oov_hit else "normal", color=wcol, ha="left", va="center", zorder=3)
            ax.add_patch(Rectangle((bar_x, ry - 0.085), bar_max_w, 0.17, facecolor="#0F172A", edgecolor="#334155", lw=0.7, zorder=2))
            fw = max(0.08, min(bar_max_w, bar_max_w * (prob / 0.50)))
            ax.add_patch(Rectangle((bar_x, ry - 0.085), fw, 0.17, facecolor=bcol, edgecolor="none", zorder=3))
            suffix = " [OOV]" if is_oov_hit else ""
            ax.text(bar_x + bar_max_w + 0.14, ry, f"{prob*100:5.2f}%{suffix}", fontfamily=MONO, fontsize=7.8,
                    fontweight="bold" if is_oov_hit else "normal", color=wcol, va="center", zorder=3)

    fig.savefig(FIG_DIR / "slide_demo_part1_oov.png")
    plt.close(fig)


def make_part2_card(data: dict, fair_data: dict) -> None:
    """13.2 x 4.8 in panoramic dark terminal showcase of fair 3-model Beam Search comparison."""
    W, H = 15.4, 5.6
    fig, ax = plt.subplots(figsize=(13.2, 4.8), facecolor="#F8FAFC")
    ax.set_xlim(-0.08, W + 0.08)
    ax.set_ylim(-0.08, H + 0.08)
    ax.axis("off")

    _window_chrome(ax, W, H, "Colab (CUDA)  ·  Fair 3-Model Comparison under Identical Beam Search (w=5, a=0.7, norep=3)")

    # Prompt banner
    _rbox(ax, 0.28, 4.44, W - 0.56, 0.44, fc="#111827", ec="#334155", lw=1.0, r=0.10, zorder=2)
    ax.text(0.44, 4.66, f'Prompt: "{data["part2_prompt"]} ..."', fontfamily=MONO, fontsize=7.8, fontweight="bold", color="#2DD4BF", va="center", zorder=3)

    by_key_35 = {r["key"]: r for r in fair_data["part2_35tok"]}
    by_key_40 = {r["key"]: r for r in fair_data["benchmark_4prompts_40tok"]}

    rows_spec = [
        ("A15", "1. A15 Basic Tied (256d, 21b)  |  Beam (w=5)", "#F59E0B", "#162033", "#FCD34D", ""),
        ("A01", "2. A01 Core M1+M2 (256d, 21b) |  Beam (w=5)", "#38BDF8", "#162033", "#7DD3FC", ""),
        ("A21v2", "3. A21-v2 512d+OV (38b)       |  Beam (w=5)", "#10B981", "#0D2B26", "#34D399", " [BEST]"),
    ]

    y_top = 4.30
    row_h = 1.06
    gap = 0.13
    for i, (mkey, title_lbl, accent, fill, pill_col, tag) in enumerate(rows_spec):
        g = by_key_35[f"{mkey}_greedy"]
        b = by_key_35[f"{mkey}_beam"]
        y0 = y_top - (i + 1) * row_h - i * gap
        is_best = mkey == "A21v2"
        _rbox(ax, 0.28, y0, W - 0.56, row_h, fc=fill, ec=accent, lw=1.9 if is_best else 1.1, r=0.10, zorder=2)
        ax.add_patch(Rectangle((0.28, y0), 0.12, row_h, facecolor=accent, edgecolor="none", zorder=3))

        ax.text(0.54, y0 + 0.80, title_lbl, fontfamily=SANS, fontsize=8.8, fontweight="bold", color="#FFFFFF", va="center", zorder=3)
        d2_str = f"D1: {b['distinct_1']:.3f}  |  D2: {g['distinct_2']:.3f} -> {b['distinct_2']:.3f}"
        ax.text(6.15, y0 + 0.80, d2_str, fontfamily=MONO, fontsize=7.6, color="#CBD5E1", va="center", zorder=3)

        badge = f"R4: {g['repeated_4gram']:.3f} -> {b['repeated_4gram']:.3f}{tag}"
        _rbox(ax, 10.65, y0 + 0.63, 4.25, 0.32, fc="#0F172A", ec=accent, lw=1.0, r=0.08, zorder=3)
        ax.text(12.77, y0 + 0.79, badge, fontfamily=MONO, fontsize=7.5, fontweight="bold", color=pill_col, ha="center", va="center", zorder=4)

        wrapped = textwrap.shorten(b["text"], width=165, placeholder=" ...")
        lines = textwrap.wrap(f"-> {wrapped}", width=104)
        txt_block = "\n".join(lines[:2])
        ax.text(0.54, y0 + 0.33, txt_block, fontfamily=MONO, fontsize=7.6,
                color="#ECFDF5" if is_best else "#E2E8F0", va="center", zorder=3, linespacing=1.30)

    # Bottom 4-prompt summary ribbon
    a15g, a15b = by_key_40["A15_greedy"]["mean_distinct_2"] * 100, by_key_40["A15_beam"]["mean_distinct_2"] * 100
    a01g, a01b = by_key_40["A01_greedy"]["mean_distinct_2"] * 100, by_key_40["A01_beam"]["mean_distinct_2"] * 100
    a21g, a21b = by_key_40["A21v2_greedy"]["mean_distinct_2"] * 100, by_key_40["A21v2_beam"]["mean_distinct_2"] * 100
    _rbox(ax, 0.28, 0.24, W - 0.56, 0.44, fc="#0F172A", ec="#0F766E", lw=1.2, r=0.10, zorder=2)
    summary_txt = (
        f"4-Prompt Avg (40 tok, Beam R4=0.00% all):   "
        f"A15 D2 {a15g:.2f}%->{a15b:.2f}%   |   "
        f"A01 D2 {a01g:.2f}%->{a01b:.2f}%   |   "
        f"A21-v2 D2 {a21g:.2f}%->{a21b:.2f}%"
    )
    ax.text(W / 2, 0.46, summary_txt, fontfamily=MONO, fontsize=7.5, fontweight="bold", color="#2DD4BF", ha="center", va="center", zorder=3)

    fig.savefig(FIG_DIR / "slide_demo_part2_beam.png")
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(DEMO_JSON.read_text(encoding="utf-8"))
    fair_data = json.loads(FAIR_BEAM_JSON.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_part1_card(data)
    make_part2_card(data, fair_data)
    print("[TerminalCards] Generated slide_demo_part1_oov.png and slide_demo_part2_beam.png")
