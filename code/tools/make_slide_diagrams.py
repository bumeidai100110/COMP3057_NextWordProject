"""Generate 2 bespoke 300-DPI vector-style diagrams for the 10-slide presentation."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "report" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _box(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.4, r=0.18, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x1, y1, x2, y2, color="#1E3A5F", lw=1.8, rad=0.0, ls="-", zorder=4):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.32",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=zorder,
    )


def make_corpus_diagram() -> None:
    """7.8 x 5.5 in diagram (aspect ~1.42) of the 40-Novel Zero-Leakage Contract."""
    fig, ax = plt.subplots(figsize=(7.8, 5.5), facecolor="#F8FAFC")
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 7.3)
    ax.axis("off")

    # Top Pool Box: 38 Training Books
    _box(ax, 0.25, 4.18, 9.9, 2.85, fc="#FFFFFF", ec="#1E3A5F", lw=1.8, r=0.20)
    ax.text(0.55, 6.66, "38 TRAINING POOL NOVELS  (8,261,242 tokens)", fontsize=10.2, fontweight="bold", color="#1E3A5F")
    ax.text(0.55, 6.32, "Austen · Bronte · Eliot · Hardy · Dickens · Collins · Gaskell · Trollope", fontsize=8.0, color="#475569")

    # Contiguous 80/10/10 split bars
    _box(ax, 0.55, 5.26, 6.10, 0.78, fc="#1E3A5F", ec="#1E3A5F", r=0.12)
    ax.text(3.60, 5.65, "TRAIN  80%\n21b: 3.40M tok  |  38b: 6.61M tok", fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 6.80, 5.26, 1.50, 0.78, fc="#0284C7", ec="#0284C7", r=0.12)
    ax.text(7.55, 5.65, "VAL\n10%", fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 8.45, 5.26, 1.40, 0.78, fc="#0F766E", ec="#0F766E", r=0.12)
    ax.text(9.15, 5.65, "Test-ID\n10%", fontsize=8.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    # Frozen Vocab & Subsets strip
    _box(ax, 0.55, 4.38, 4.55, 0.68, fc="#EFF6FF", ec="#93C5FD", lw=1.2, r=0.12)
    ax.text(2.82, 4.72, "Frozen Vocab: vocab_mf4.json\nV = 28,181 (min_freq = 4, <unk>)", fontsize=7.6, color="#1E3A5F", ha="center", va="center", fontweight="bold")

    _box(ax, 5.30, 4.38, 4.55, 0.68, fc="#ECFEFF", ec="#5EEAD4", lw=1.2, r=0.12)
    ax.text(7.57, 4.72, "Test-ID Windows: n = 824,923\n(688,175 non-punct WORD targets)", fontsize=7.6, color="#0F766E", ha="center", va="center", fontweight="bold")

    # Red Firewall Line & Wide Badge (line sits strictly behind badge z=1 vs badge z=5)
    ax.plot([0.25, 1.65], [3.65, 3.65], color="#DC2626", linestyle="--", linewidth=2.0, zorder=2)
    ax.plot([8.75, 10.15], [3.65, 3.65], color="#DC2626", linestyle="--", linewidth=2.0, zorder=2)
    _box(ax, 1.75, 3.38, 6.90, 0.54, fc="#FEF2F2", ec="#DC2626", lw=1.5, r=0.15, zorder=5)
    ax.text(5.20, 3.65, "ZERO-LEAKAGE FIREWALL (Never in Vocab, Train, or Tuning)", fontsize=8.0, fontweight="bold", color="#DC2626", ha="center", va="center", zorder=6)

    # Bottom Held-Out Box: 2 OOD Books
    _box(ax, 0.25, 1.32, 9.9, 1.84, fc="#FFFFFF", ec="#D97706", lw=1.8, r=0.20)
    ax.text(0.55, 2.82, "2 COMPLETELY HELD-OUT TEST-OOD NOVELS  (554,267 tokens)", fontsize=10.0, fontweight="bold", color="#B45309")

    _box(ax, 0.55, 1.54, 4.55, 1.04, fc="#FFFBEB", ec="#F59E0B", lw=1.2, r=0.14)
    ax.text(2.82, 2.06, "Middlemarch (#145, George Eliot)\nUnseen OOV: lydgate, bulstrode", fontsize=7.7, color="#78350F", ha="center", va="center", fontweight="bold")

    _box(ax, 5.30, 1.54, 4.55, 1.04, fc="#FFFBEB", ec="#F59E0B", lw=1.2, r=0.14)
    ax.text(7.57, 2.06, "Jude the Obscure (#153, T. Hardy)\nTest-OOD: 554,203 (467,387 WORD)", fontsize=7.7, color="#78350F", ha="center", va="center", fontweight="bold")

    # Bottom Metric & Bootstrap Bar
    _arrow(ax, 5.20, 1.32, 5.20, 0.90, color="#0F766E", lw=2.0)
    _box(ax, 0.25, 0.10, 9.9, 0.78, fc="#0F172A", ec="#0F766E", lw=1.5, r=0.16)
    ax.text(5.20, 0.49, "Evaluation: Non-Punct WORD PPL  +  copy_oov (n = 552)  +  1,000x Bootstrap CIs", fontsize=7.8, fontweight="bold", color="#2DD4BF", ha="center", va="center")

    fig.savefig(FIG_DIR / "slide_diag_corpus.png")
    plt.close(fig)


def make_arch_diagram() -> None:
    """13.2 x 4.8 in panoramic diagram (aspect ~2.75) with zero text/arrow collision."""
    fig, ax = plt.subplots(figsize=(13.2, 4.8), facecolor="#F8FAFC")
    ax.set_xlim(0, 17.6)
    ax.set_ylim(-0.35, 6.05)
    ax.axis("off")

    # Stage 1: Context + Weight-Tied Backbone
    _box(ax, 0.25, 0.55, 3.55, 4.95, fc="#FFFFFF", ec="#1E3A5F", lw=1.6, r=0.20)
    _box(ax, 0.25, 4.92, 3.55, 0.58, fc="#1E3A5F", ec="#1E3A5F", r=0.16)
    ax.text(2.025, 5.21, "BACKBONE: TIED LSTM", fontsize=8.8, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 0.45, 3.85, 3.15, 0.78, fc="#EFF6FF", ec="#93C5FD", lw=1.1, r=0.12)
    ax.text(2.025, 4.24, "32-Token Context Window\nx_{t-31} ... x_t   (V = 28,181)", fontsize=7.4, color="#1E3A5F", ha="center", va="center", fontweight="bold")

    _arrow(ax, 2.025, 3.85, 2.025, 3.40, color="#1E3A5F")
    _box(ax, 0.45, 2.40, 3.15, 0.96, fc="#F8FAFC", ec="#1E3A5F", lw=1.1, r=0.12)
    ax.text(2.025, 2.88, "Embedding Matrix  E\n256d / 512d  ·  U(-0.1, 0.1)\nTied to Vocab Output W!", fontsize=7.3, color="#0F172A", ha="center", va="center", fontweight="bold")

    _arrow(ax, 2.025, 2.40, 2.025, 1.94, color="#1E3A5F")
    _box(ax, 0.45, 0.76, 3.15, 1.14, fc="#F1F5F9", ec="#475569", lw=1.1, r=0.12)
    ax.text(2.025, 1.33, "2-Layer LSTM Encoder\nStates H, Final Query h_T\nWeight Tying: -46.52% params", fontsize=7.2, color="#1E3A5F", ha="center", va="center", fontweight="bold")

    # Arrows out of Backbone to M1
    _arrow(ax, 3.60, 2.95, 4.45, 4.05, color="#0F766E", lw=1.8, rad=-0.10)
    _arrow(ax, 3.60, 1.50, 4.45, 2.90, color="#0F766E", lw=1.8, rad=0.06)

    # Clean bottom bypass bus from Backbone h_T/H directly into M2 (zero overlap!)
    ax.plot([2.025, 2.025, 10.95, 10.95], [0.55, 0.08, 0.08, 0.65], color="#0284C7", linestyle="--", linewidth=1.7, zorder=3)
    _arrow(ax, 10.95, 0.35, 10.95, 0.75, color="#0284C7", lw=1.7)
    ax.text(6.50, 0.20, "Skip Connection: Upper LSTM States H & Query h_T feed Pointer-Copy directly", fontsize=7.0, color="#0284C7", fontweight="bold", ha="center")

    # Stage 2: M1 Dual-View Gated Attention
    _box(ax, 4.45, 0.55, 3.85, 4.95, fc="#FFFFFF", ec="#0F766E", lw=1.7, r=0.20)
    _box(ax, 4.45, 4.92, 3.85, 0.58, fc="#0F766E", ec="#0F766E", r=0.16)
    ax.text(6.375, 5.21, "MODULE 1: DUAL-VIEW ATTN", fontsize=8.8, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 4.68, 3.62, 3.39, 0.98, fc="#ECFEFF", ec="#0F766E", lw=1.1, r=0.12)
    ax.text(6.375, 4.11, "Lexical Branch (4-Head)\nQuery = h_T  over Keys E\n-> c_lex (token identity)", fontsize=7.3, color="#0F766E", ha="center", va="center", fontweight="bold")

    _box(ax, 4.68, 2.42, 3.39, 0.98, fc="#ECFEFF", ec="#0F766E", lw=1.1, r=0.12)
    ax.text(6.375, 2.91, "Contextual Branch (4-Head)\nQuery = h_T  over Keys H\n-> c_ctx (clause role)", fontsize=7.3, color="#0F766E", ha="center", va="center", fontweight="bold")

    _arrow(ax, 6.375, 2.42, 6.375, 2.02, color="#0F766E")
    _box(ax, 4.68, 0.76, 3.39, 1.22, fc="#0F172A", ec="#0F766E", lw=1.2, r=0.12)
    ax.text(6.375, 1.37, "Gate g = sig(W[c_lex; c_ctx])\nc = g * c_lex + (1-g) * c_ctx\nr = LN(h_T + Dropout(c))\n-5.42% OOD WORD PPL", fontsize=7.1, color="#2DD4BF", ha="center", va="center", fontweight="bold")

    # Arrow M1 -> M2
    _arrow(ax, 8.07, 1.37, 8.92, 1.37, color="#1E3A5F", lw=2.0)

    # Stage 3: M2 Open-Vocab Pointer-Copy
    _box(ax, 8.95, 0.55, 4.45, 4.95, fc="#FFFFFF", ec="#0284C7", lw=1.7, r=0.20)
    _box(ax, 8.95, 4.92, 4.45, 0.58, fc="#0284C7", ec="#0284C7", r=0.16)
    ax.text(11.175, 5.21, "MODULE 2: OPEN-VOCAB COPY", fontsize=8.8, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 9.18, 3.55, 3.99, 1.08, fc="#EFF6FF", ec="#0284C7", lw=1.1, r=0.12)
    ax.text(11.175, 4.09, "Additive Copy Attention alpha_t\nc_copy = sum_t alpha_t h_t\np_gen = sig(w_p^T [h_T; c_copy] + b)", fontsize=7.2, color="#0369A1", ha="center", va="center", fontweight="bold")

    _box(ax, 9.18, 2.15, 3.99, 1.12, fc="#F0FDF4", ec="#16A34A", lw=1.1, r=0.12)
    ax.text(11.175, 2.71, "Hybrid Open-Vocab Distribution\nP = p_gen * P_vocab(r)\n  + (1 - p_gen) * sum_{t: x_t=w} alpha_t", fontsize=7.2, color="#14532D", ha="center", va="center", fontweight="bold")

    _box(ax, 9.18, 0.76, 3.99, 1.12, fc="#FFFBEB", ec="#D97706", lw=1.1, r=0.12)
    ax.text(11.175, 1.32, "Phase-2 Open-Vocab Copy Loss\nIn-context <unk> target ->\nL = -log((1-p_gen) * sum alpha_match)\n-41.07% OOV-Copy PPL", fontsize=7.1, color="#78350F", ha="center", va="center", fontweight="bold")

    # Arrow M2 -> Beam Search
    _arrow(ax, 13.40, 2.71, 13.98, 2.71, color="#D97706", lw=2.2)

    # Stage 4: Beam Search Decoding
    _box(ax, 14.00, 0.55, 3.35, 4.95, fc="#0F172A", ec="#D97706", lw=1.7, r=0.20)
    _box(ax, 14.00, 4.92, 3.35, 0.58, fc="#D97706", ec="#D97706", r=0.16)
    ax.text(15.675, 5.21, "INFERENCE: BEAM SEARCH", fontsize=8.6, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    _box(ax, 14.22, 3.55, 2.91, 1.08, fc="#1E293B", ec="#475569", lw=1.1, r=0.12)
    ax.text(15.675, 4.09, "Beam Width w = 5\nLength Norm: score / L^0.7\nEscapes myopic w1 vs w2+w3", fontsize=7.2, color="#F8FAFC", ha="center", va="center", fontweight="bold")

    _box(ax, 14.22, 2.15, 2.91, 1.12, fc="#1E293B", ec="#F59E0B", lw=1.1, r=0.12)
    ax.text(15.675, 2.71, "No-Repeat 3-Gram Block\nFull Open-Vocab Compatible\nRepeated-4gram: 30.4% -> 0%", fontsize=7.1, color="#FCD34D", ha="center", va="center", fontweight="bold")

    _box(ax, 14.22, 0.76, 2.91, 1.12, fc="#134E4A", ec="#2DD4BF", lw=1.2, r=0.12)
    ax.text(15.675, 1.32, "Final A21-v2 Result\nTest-ID WORD: 99.2023\nTest-OOD WORD: 124.0513\nlydgate Rank 1 (43.62%)", fontsize=7.2, color="#5EEAD4", ha="center", va="center", fontweight="bold")

    fig.savefig(FIG_DIR / "slide_diag_arch.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_corpus_diagram()
    make_arch_diagram()
    print("[Diagrams] Generated slide_diag_corpus.png and slide_diag_arch.png")
