"""Build the 6-page COMP3057 Final Project Report PDF from verified JSON metrics.

Structured to narrate the complete iterative research journey (v0 pilot -> v2 contract
-> isolation gap repair -> negative controls & copy diagnosis -> Colab scaling & LR rescue
-> Beam Search loop audit & fair 3-model evaluation), staying strictly within the 3-6 page rubric.
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "runs" / "2026-12-03-corpus-v2"
P2_DIR = ROOT / "runs" / "2026-12-08-phase2-colab"
BOOT_DIR = ROOT / "runs" / "2026-12-08-v2-bootstrap" / "results"
BASE_JSON = ROOT / "runs" / "2026-12-08-v2-baselines" / "results" / "baselines_v2.json"
DEMO_JSON = ROOT / "runs" / "2026-12-11-final-demos" / "demo_results.json"
BEAM_SWEEP_JSON = ROOT / "runs" / "2026-12-18-beam-sweep" / "beam_sweep_results.json"
FAIR_BEAM_JSON = ROOT / "runs" / "2026-12-18-beam-sweep" / "fair_beam_3models.json"
FIG_DIR = ROOT / "report" / "figures"
HTML_OUT = ROOT / "report" / "COMP3057_Final_Report_WangFeiran_24262366.html"
PDF_OUT = ROOT / "report" / "COMP3057_Final_Report_WangFeiran_24262366.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _arm(folder: str, prefix: str = "both") -> dict:
    p1 = V2_DIR / folder / "results" / f"{prefix}_metrics.json"
    if p1.is_file():
        return _load(p1)  # type: ignore[return-value]
    return _load(P2_DIR / folder / "results" / f"{prefix}_metrics.json")  # type: ignore[return-value]


def _boot(stem: str) -> tuple[dict, dict]:
    return _load(BOOT_DIR / f"{stem}_test_id.json"), _load(BOOT_DIR / f"{stem}_test_ood.json")  # type: ignore[return-value]


def _fmt_row(name: str, corpus: str, m: dict, is_best: bool = False) -> str:
    params = f"{m['parameters']:,}"
    tid = m["test_id"]
    tood = m["test_ood"]
    tid_w = tid["subsets"]["word_target"]
    tood_w = tood["subsets"]["word_target"]
    cls = ' class="highlight"' if is_best else ""
    return (
        f"<tr{cls}><td>{name}</td><td>{corpus}</td><td class='num'>{params}</td>"
        f"<td class='num'>{tid['perplexity']:.4f}</td><td class='num'>{tid_w['perplexity']:.4f}</td>"
        f"<td class='num'>{tid['top1']*100:.2f}% / {tid['top5']*100:.2f}%</td>"
        f"<td class='num'>{tood['perplexity']:.4f}</td><td class='num'>{tood_w['perplexity']:.4f}</td>"
        f"<td class='num'>{tood['top1']*100:.2f}% / {tood['top5']*100:.2f}%</td></tr>"
    )


def _fmt_base_row(name: str, corpus: str, tid: dict, tood: dict) -> str:
    return (
        f"<tr><td>{name}</td><td>{corpus}</td><td class='num'>—</td>"
        f"<td class='num'>{tid['perplexity']:.4f}</td><td class='num'>{tid['word']['perplexity']:.4f}</td>"
        f"<td class='num'>{tid['top1']*100:.2f}% / {tid['top5']*100:.2f}%</td>"
        f"<td class='num'>{tood['perplexity']:.4f}</td><td class='num'>{tood['word']['perplexity']:.4f}</td>"
        f"<td class='num'>{tood['top1']*100:.2f}% / {tood['top5']*100:.2f}%</td></tr>"
    )


def main() -> int:
    base = _load(BASE_JSON)
    demos = _load(DEMO_JSON)
    beam_sweep = _load(BEAM_SWEEP_JSON)
    fair_beam = _load(FAIR_BEAM_JSON)

    a19 = _arm("a19-untied256-basic-s42", "basic")
    a15 = _arm("a15-tied256-basic-s42", "basic")
    a16 = _arm("a16-tied256-attn-s42", "attn")
    a17 = _arm("a17-tied256-copy-s42", "copy")
    a01 = _arm("a01-tied256-base-s42", "both")
    a04 = _arm("a04-tied256-base-s43", "both")
    a05 = _arm("a05-tied256-copyembed-s42", "both")
    a06 = _arm("a06-tied256-copyresid-s42", "both")
    a07 = _arm("a07-tied256-interlyr-s42", "both")
    a08 = _arm("a08-tied256-interlyr-s43", "both")
    a11 = _arm("a11-tied256-copyctx-s42", "both")
    a14 = _arm("a14-tied256-copyctx-s43", "both")
    a18 = _arm("a18-tied256-interlyr-s42", "basic")
    a13 = _arm("a13-tied256-lemmaform-s42", "both")
    a20 = _arm("a20-tied256-fullcorpus-s42", "both")
    a21 = _arm("a21-tied512-fullcorpus-openvocab-v2-s42", "both")

    main_rows = "\n".join([
        _fmt_base_row("Smoothed Unigram", "21b", base["half_corpus"]["test_id"]["unigram"], base["half_corpus"]["test_ood"]["unigram"]),
        _fmt_base_row("Interpolated Bigram", "21b", base["half_corpus"]["test_id"]["bigram"], base["half_corpus"]["test_ood"]["bigram"]),
        _fmt_row("A19 Basic Untied (s42)", "21b", a19),
        _fmt_row("A15 Basic Tied (s42)", "21b", a15),
        _fmt_row("A16 + M1 Attention (s42)", "21b", a16),
        _fmt_row("A17 + M2 Pointer-Copy (s42)", "21b", a17),
        _fmt_row("A01 + M1 + M2 Both (s42)", "21b", a01),
        _fmt_row("A04 + M1 + M2 Both (s43, replicate)", "21b", a04),
        _fmt_row("A13 Both + Lemma×Form (s42)", "21b", a13),
        _fmt_row("A20 Full Corpus Both (s42)", "38b", a20),
        _fmt_row("A21-v2 512d + Open-Vocab (s42)", "38b", a21, is_best=True),
    ])

    boot_specs = [
        ("A15 vs A19", "Weight tying on basic (-46.52% params)", "bootstrap_a15_vs_a19"),
        ("A16 vs A15", "+ Module 1 (Dual-View Attention)", "bootstrap_a16_vs_a15"),
        ("A17 vs A15", "+ Module 2 (Pointer-Copy Head)", "bootstrap_a17_vs_a15"),
        ("A01 vs A15", "+ Both Modules (M1 + M2)", "bootstrap_a01_vs_a15"),
        ("A01 vs A16", "Marginal contribution of M2 over M1", "bootstrap_a01_vs_a16"),
        ("A01 vs A17", "Marginal contribution of M1 over M2", "bootstrap_a01_vs_a17"),
        ("A13 vs A01", "+ Lemma×Form auxiliary conditioning", "a13_vs_a01"),
        ("A20 vs A01", "Full 38-book scaling (0 extra params)", "a20_vs_a01"),
        ("A21-v2 vs A20", "512-dim + cosine LR + open-vocab copy", "a21v2_vs_a20"),
        ("A21-v2 vs A01", "Total Phase-2 cumulative gain", "a21v2_vs_a01"),
    ]
    boot_rows = []
    for pair_name, eff, stem in boot_specs:
        bi, bo = _boot(stem)
        boot_rows.append(
            f"<tr><td><code>{pair_name}</code></td><td>{eff}</td>"
            f"<td class='num'><b>{bi['point']['delta_pct']:+.4f}%</b> [{bi['interval']['low_pct']:.4f}, {bi['interval']['high_pct']:.4f}]</td>"
            f"<td class='num'><b>{bo['point']['delta_pct']:+.4f}%</b> [{bo['interval']['low_pct']:.4f}, {bo['interval']['high_pct']:.4f}]</td></tr>"
        )
    boot_html = "\n".join(boot_rows)

    # Beam sweep table (exact JSON numbers)
    sweep_rows = []
    for r in beam_sweep["results"]:  # type: ignore[index]
        is_best = r["label"] == "A21-v2 | w=5, norep=3"
        cls = ' class="highlight"' if is_best else ""
        sweep_rows.append(
            f"<tr{cls}><td>{html.escape(r['label'])}</td>"
            f"<td class='num'>{r['mean_distinct_1']*100:.2f}%</td>"
            f"<td class='num'>{r['mean_distinct_2']*100:.2f}%</td>"
            f"<td class='num'>{r['mean_repeated_4gram']*100:.2f}%</td>"
            f"<td class='num'>{r['sec_per_prompt']:.3f}s</td></tr>"
        )
    sweep_html = "\n".join(sweep_rows)

    # Fair 3-model Beam comparison (4 prompts avg + Middlemarch quote)
    fb_bench = {r["key"]: r for r in fair_beam["benchmark_4prompts_40tok"]}  # type: ignore[index]
    fb_35 = {r["key"]: r for r in fair_beam["part2_35tok"]}  # type: ignore[index]
    fair_rows = []
    for key, label in [
        ("A15", "A15 Basic Tied (256d, 21b)"),
        ("A01", "A01 Core M1+M2 (256d, 21b)"),
        ("A21v2", "A21-v2 512d+OV (38b)"),
    ]:
        gr = fb_bench[f"{key}_greedy"]
        bm = fb_bench[f"{key}_beam"]
        cls = ' class="highlight"' if key == "A21v2" else ""
        fair_rows.append(
            f"<tr{cls}><td>{label}</td>"
            f"<td class='num'>{gr['mean_distinct_2']*100:.2f}% / {gr['mean_repeated_4gram']*100:.2f}%</td>"
            f"<td class='num'>{bm['mean_distinct_2']*100:.2f}% / {bm['mean_repeated_4gram']*100:.2f}%</td>"
            f"<td class='num'>{fb_35[f'{key}_beam']['distinct_2']:.3f} / {fb_35[f'{key}_beam']['repeated_4gram']:.3f}</td></tr>"
        )
    fair_html = "\n".join(fair_rows)

    # Exact quote from A01 greedy loop on Middlemarch prompt
    a01_loop_quote = html.escape(fb_35["A01_greedy"]["text"])
    a21_beam_quote = html.escape(fb_35["A21v2_beam"]["text"])

    # Negative-control table deltas directly from JSON
    neg_rows = []
    for label, arm_m, base_m, verdict in [
        ("A05 CopyEmbed (s42 vs A01)", a05, a01, "Rejected: worse on both ID & OOD"),
        ("A06 CopyResid (s42 vs A01)", a06, a01, "Rejected: inside seed noise"),
        ("A07 Interlyr Attn (s42 vs A01)", a07, a01, "Seed 42 only — flipped at s43"),
        ("A08 Interlyr Attn (s43 vs A04)", a08, a04, "Rejected: val better, test worse"),
        ("A11 CopyCtx Keys (s42 vs A01)", a11, a01, "OOD drop only — flipped at s43"),
        ("A14 CopyCtx Keys (s43 vs A04)", a14, a04, "Rejected: worse on both ID & OOD"),
        ("A18 Basic+Interlyr (s42 vs A15)", a18, a15, "Rejected: mixed ID/OOD direction"),
    ]:
        did = arm_m["test_id"]["perplexity"] - base_m["test_id"]["perplexity"]
        dood = arm_m["test_ood"]["perplexity"] - base_m["test_ood"]["perplexity"]
        neg_rows.append(
            f"<tr><td>{label}</td><td class='num'>{did:+.4f}</td><td class='num'>{dood:+.4f}</td><td>{verdict}</td></tr>"
        )
    neg_html = "\n".join(neg_rows)

    # OOV lydgate numbers
    lyd = next(c for c in demos["oov_comparisons"] if c["target"] == "lydgate")
    lyd_a15 = ", ".join(f"{x['word']} ({x['probability']*100:.1f}%)" for x in lyd["models"]["A15_basic"]["top5"][:3])
    lyd_a21c = ", ".join(f"{x['word']} ({x['probability']*100:.1f}%)" for x in lyd["models"]["A21v2_closedvocab"]["top5"][:3])
    lyd_attn = lyd["models"]["A21v2_openvocab"]["copy_diagnostic"]["weight"]
    lyd_pgen = lyd["models"]["A21v2_openvocab"]["mean_p_generate"]

    arch_uri = (FIG_DIR / "slides" / "slide_diag_arch_v2.png").as_uri()
    fig1_uri = (FIG_DIR / "fig1_progression_ppl.png").as_uri()
    fig2_uri = (FIG_DIR / "fig2_ablation_bootstrap.png").as_uri()
    fig3_uri = (FIG_DIR / "fig3_curves_and_oov_copy.png").as_uri()
    fig4_uri = (FIG_DIR / "fig4_copy_attention_heatmap.png").as_uri()

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>COMP3057 Final Project Report — Wang Feiran (24262366)</title>
<style>
  @page {{
    size: A4;
    margin: 9.5mm 11.5mm 10.5mm 11.5mm;
    @bottom-center {{
      content: "COMP3057 Individual Capstone Project · Wang Feiran (24262366) · Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.4pt;
      color: #64748B;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 8.3pt;
    line-height: 1.29;
    color: #0F172A;
    margin: 0;
  }}
  .page-break {{ page-break-before: always; }}
  .header-banner {{
    border-top: 3px solid #0D9488;
    border-bottom: 1.5px solid #CBD5E1;
    padding: 5px 0 6px 0;
    margin-bottom: 7px;
  }}
  .course-tag {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.4pt;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: #0D9488;
  }}
  h1 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 14.5pt;
    line-height: 1.18;
    color: #0F172A;
    margin: 2px 0 3px 0;
  }}
  .meta {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.0pt;
    color: #475569;
  }}
  h2 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.3pt;
    color: #0F172A;
    border-bottom: 1.5px solid #0D9488;
    padding-bottom: 2px;
    margin: 6px 0 3.5px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.0pt;
    color: #0D9488;
    margin: 6px 0 2.5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.5px 0; text-align: justify; }}
  ul {{ margin: 1.5px 0 5px 15px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  code {{
    font-family: Consolas, monospace;
    font-size: 7.5pt;
    background: #F1F5F9;
    padding: 0.5px 2.5px;
    border-radius: 2px;
  }}
  .abstract {{
    background: #FAF9F6;
    border-left: 3px solid #0D9488;
    padding: 6px 9px;
    margin-bottom: 7px;
    font-size: 8.1pt;
    line-height: 1.29;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 6px 0 8px 0;
  }}
  .kpi {{
    background: #0F172A;
    color: #F8FAFC;
    border-top: 2.5px solid #0D9488;
    border-radius: 3px;
    padding: 5px 7px;
    text-align: center;
    font-family: "Segoe UI", Arial, sans-serif;
  }}
  .kpi .v {{ font-size: 12pt; font-weight: 800; color: #2DD4BF; }}
  .kpi .l {{ font-size: 7.1pt; font-weight: 700; color: #F8FAFC; margin-top: 0.5px; }}
  .kpi .s {{ font-size: 6.5pt; color: #94A3B8; }}
  .timeline {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.3pt;
    margin: 4px 0 6px 0;
  }}
  .timeline th {{
    background: #0F172A;
    color: #FFFFFF;
    padding: 3.2px 5px;
    text-align: left;
    font-weight: 600;
  }}
  .timeline td {{
    border-bottom: 1px solid #E2E8F0;
    padding: 3.0px 5px;
    vertical-align: top;
    line-height: 1.25;
  }}
  .timeline tr:nth-child(even) {{ background: #F8FAFC; }}
  .badge {{
    display: inline-block;
    background: #ECF6F4;
    color: #0D9488;
    font-weight: 700;
    font-size: 6.8pt;
    padding: 0.5px 4px;
    border-radius: 2px;
    white-space: nowrap;
  }}
  table.data {{
    width: 100%;
    border-collapse: collapse;
    margin: 3.5px 0 5px 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.1pt;
    page-break-inside: avoid;
  }}
  table.data th, table.data td {{
    border-bottom: 1px solid #E2E8F0;
    padding: 2.4px 3.8px;
    text-align: left;
  }}
  table.data th {{
    background: #0F172A;
    color: #FFFFFF;
    font-weight: 600;
  }}
  table.data td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  table.data tr.highlight {{ background: #ECF6F4; font-weight: 700; }}
  .fig {{
    margin: 4.5px 0 5.5px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-height: 62mm;
    width: auto;
    max-width: 100%;
    border: 1px solid #E2E8F0;
    border-radius: 3px;
  }}
  .fig-arch img {{
    max-height: 56mm;
    background: #FAF9F6;
    padding: 2px;
  }}
  .caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.3pt;
    color: #475569;
    margin-top: 2px;
    text-align: left;
    line-height: 1.24;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 4px 0 6px 0;
  }}
  .box {{
    background: #FAF9F6;
    border: 1px solid #E2E8F0;
    border-top: 2.5px solid #0D9488;
    border-radius: 3px;
    padding: 5.5px 7.5px;
    font-size: 8.0pt;
    line-height: 1.28;
    page-break-inside: avoid;
  }}
  .box strong.title {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #0F172A;
    display: block;
    margin-bottom: 2px;
    font-size: 8.3pt;
  }}
  .callout-loop {{
    background: #FEF2F2;
    border-left: 3px solid #DC2626;
    padding: 4.5px 8px;
    margin: 4px 0 5px 0;
    font-size: 7.7pt;
    line-height: 1.28;
  }}
  .callout-insight {{
    background: #ECF6F4;
    border-left: 3px solid #0D9488;
    padding: 5px 8px;
    margin: 4.5px 0 5.5px 0;
    font-size: 7.9pt;
    line-height: 1.28;
  }}
  .refs {{
    font-size: 6.95pt;
    color: #334155;
    line-height: 1.19;
  }}
  .small-grid {{
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 8px;
    margin: 3px 0 5px 0;
  }}
</style>
</head>
<body>

<!-- ============================ PAGE 1 ============================ -->
<div class="header-banner">
  <div class="course-tag">HKBU COMP3057 Introduction to AI and Machine Learning · Individual Capstone Project (Topic 6)</div>
  <h1>Next-Word Language Modeling with Dual-View Gated Attention and Open-Vocabulary Pointer-Copy</h1>
  <div class="meta"><strong>Wang Feiran</strong> (Student ID: 24262366) &nbsp;|&nbsp; Topic: <em>"What is the next word in this book?"</em> &nbsp;|&nbsp; Code: <a href="https://github.com/bumeidai100110/COMP3057_NextWordProject" style="color:#0D9488;text-decoration:none;font-weight:600;">github.com/bumeidai100110/COMP3057_NextWordProject</a></div>
</div>

<div class="abstract">
  <strong>Abstract:</strong> Word-level literary language modeling exposes three concrete failure modes in standard recurrent networks: (1) a fixed-size LSTM hidden state blurs long-range lexical and syntactic cues across a clause; (2) a closed training vocabulary replaces unseen out-of-vocabulary (OOV) character names with <code>&lt;unk&gt;</code>; and (3) greedy decoding traps generation in repetitive local phrases. Rather than presenting a single final model, this report documents our complete iterative research journey—from an initial 8-book pilot and a strict 40-novel leakage-free evaluation contract, through discovering and repairing an ablation-isolation gap, diagnosing why closed-vocabulary pointer copying failed to emit OOV names, pruning seven unstable hypotheses via multi-seed controls, stabilizing 512-dim cloud training after an Epoch-2 divergence, and auditing Beam Search against real greedy-loop failures. Our final open-vocabulary system (<code>A21-v2</code>) reaches <strong>99.2023 Test-ID</strong> and <strong>124.0513 Test-OOD word perplexity</strong>, cuts OOV-copy PPL by <strong>-41.07%</strong> (328.6315 &rarr; 193.6789), retrieves unseen <em>Middlemarch</em> names like <em>lydgate</em> at Rank 1 (<strong>43.62%</strong>), and slashes average 4-gram repetition from <strong>30.41% &rarr; 0.00%</strong>.
</div>

<div class="kpi-strip">
  <div class="kpi"><div class="v">99.2023</div><div class="l">Test-ID WORD PPL</div><div class="s">-34.62% vs 21-book core</div></div>
  <div class="kpi"><div class="v">124.0513</div><div class="l">Test-OOD WORD PPL</div><div class="s">2 completely unseen novels</div></div>
  <div class="kpi"><div class="v">43.62%</div><div class="l">Rank-1 OOV Copy</div><div class="s">lydgate (attn = 0.9992)</div></div>
  <div class="kpi"><div class="v">0.00%</div><div class="l">Beam Repeat-4gram</div><div class="s">Distinct-2: 58.33% &rarr; 90.38%</div></div>
</div>

<h2>1. Problem Motivation, Leakage-Free Contract, and Research Journey</h2>
<p><strong>Problem Motivation.</strong> Predicting the next word in nineteenth-century English novels is harder than generic sentence completion because literary prose weaves local grammar together with long-distance discourse references. A character name or place introduced twenty words earlier often governs the next clause. Vanilla two-layer LSTMs compress the entire 32-token context into one final hidden vector <i>h<sub>T</sub></i>, blurring earlier cues; worse, whenever a held-out novel introduces a name unseen during training (such as <em>lydgate</em> or <em>bulstrode</em> in George Eliot's <em>Middlemarch</em>), a closed vocabulary collapses it to <code>&lt;unk&gt;</code>, forcing the model to guess generic Austen or Gaskell names instead.</p>

<p><strong>Evolution of the Leakage-Free Dataset Contract (v0 &rarr; v2).</strong> Our exploration began with an 8-book pilot (<code>v0</code>, <code>V=10,624</code>, retired to <code>archive/</code>) to verify the pipeline quickly. While informative, the pilot showed that punctuation dominates raw token perplexity and that small corpora exaggerate variance across architectures. On 3 Dec 2026 we locked a rigorous 40-novel Project Gutenberg contract (<strong>v2</strong>, <code>https://www.gutenberg.org/cache/epub/&lt;id&gt;/pg&lt;id&gt;.txt</code>, headers/licences stripped):</p>
<ul>
  <li><strong>Strict Zero-Leakage Firewall:</strong> 38 training-pool novels (Austen, Brontë, Eliot, Hardy, Dickens, Collins, Gaskell, Trollope; 8,261,242 tokens) are split contiguously 80%/10%/10% per book into Train, Validation, and Test-ID. Two novels—<em>Middlemarch</em> (<code>#145</code>) and <em>Jude the Obscure</em> (<code>#153</code>, 554,267 tokens)—form <strong>Test-OOD</strong> and never enter vocabulary construction, training, or hyper-parameter selection.</li>
  <li><strong>Two-Pool Experimental Discipline &amp; WORD PPL:</strong> A frozen training-only vocabulary (<code>vocab_mf4.json</code>, <code>min_freq=4</code>) fixes <i>V</i>=28,181. Controlled module ablations run on a deterministic 21-book subset (3,396,125 train tokens), while scaling runs train on all 38 books (6,608,982 train tokens). Headline metrics follow Family A evaluation windows: Test-ID <i>n</i>=824,923 (<strong>688,175</strong> non-punctuation <code>word_target</code>) and Test-OOD <i>n</i>=554,203 (<strong>467,387</strong> <code>word_target</code>), preventing easy commas and periods from masking true lexical quality.</li>
</ul>

<h3>End-to-End Research Exploration Timeline</h3>
<table class="timeline">
  <thead>
    <tr><th style="width:15%;">Phase</th><th style="width:27%;">Key Question / Hypothesis</th><th style="width:33%;">Experiment &amp; Discovery</th><th style="width:25%;">Outcome / Action</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><span class="badge">Phase 0 · Pilot</span><br>Oct–Nov 2026</td>
      <td>Do basic M1/M2 ideas work end-to-end on literary text?</td>
      <td>Built 8-book <code>v0</code> pipeline (<code>V=10,624</code>); saw punctuation distort PPL and single seeds wobble.</td>
      <td>Locked strict 40-novel <code>v2</code> contract + Family A WORD PPL + bootstrap suite.</td>
    </tr>
    <tr>
      <td><span class="badge">Phase 1 · v2 Core</span><br>3–7 Dec 2026</td>
      <td>Do micro-tweaks to copy keys or interlayer attention beat <code>A01</code>?</td>
      <td>Ran <code>A01–A14</code>; discovered two flaws: (a) <strong>all used <code>--variant both</code></strong> (zero isolated arms!), and (b) <code>A07/A08</code>, <code>A11/A14</code> flipped signs across seeds.</td>
      <td>Rejected unstable tweaks; added <code>A19/A15/A16/A17</code> to isolate weight tying, M1, and M2 cleanly.</td>
    </tr>
    <tr>
      <td><span class="badge">Phase 2 · Diagnosis</span><br>5–8 Dec 2026</td>
      <td>Why didn't closed-vocab copy emit unseen names like <em>casaubon</em>?</td>
      <td>Probed attention weights: <code>A04</code> placed <strong>0.8976</strong> mass on <code>casaubon</code>, yet <code>scatter_add_</code> mapped it onto <code>&lt;unk&gt;</code>; aux loss excluded <code>UNK_ID</code>.</td>
      <td>Designed Phase-2 <strong>Open-Vocab Pointer Loss</strong> supervising copyable OOV targets directly.</td>
    </tr>
    <tr>
      <td><span class="badge">Phase 3 · Scaling</span><br>8–11 Dec 2026</td>
      <td>Which wins more: linguistic stems (<code>A13</code>), data (<code>A20</code>), or width+OV (<code>A21</code>)?</td>
      <td>Migrated to Colab GPUs; fixed an 8-tuple unpacking bug in <code>evaluate_copy_oov</code>; rescued <code>A21</code> Epoch-2 divergence (<code>lr=1e-3 &rarr; cosine 4e-4</code>).</td>
      <td><code>A20</code> cut OOD -14.76% at 0 extra params; <code>A21-v2</code> broke <strong>99.2023 ID / 124.0513 OOD</strong>.</td>
    </tr>
    <tr>
      <td><span class="badge">Phase 4 · Decoding</span><br>11–21 Dec 2026</td>
      <td>Why do greedy continuations loop, and is <code>A21-v2</code> better under fair decoding?</td>
      <td>Beam sweep revealed pure <code>w=3/5, norep=0</code> <em>worsened</em> repetition (30.41% &rarr; 40.54%); ran fair 3-model Beam audit (<code>A15/A01/A21-v2</code>).</td>
      <td>Adopted <code>w=5, &alpha;=0.7, norep=3</code>; all 3 hit 0.00% loops with D2 climbing 87.18% &rarr; 90.38%.</td>
    </tr>
  </tbody>
</table>

<p><strong>Design Ethos.</strong> Throughout all five phases we enforced three safeguards: (i) <em>same-denominator paired bootstrap testing</em> (1,000 replicates) before accepting any gain; (ii) <em>same-seed negative controls</em> so lucky single-seed runs cannot masquerade as breakthroughs; and (iii) <em>append-only experiment logs</em> ensuring every failed run, bug fix, and unstable hyper-parameter curve remains auditable in the repository.</p>

<!-- ============================ PAGE 2 ============================ -->
<div class="page-break"></div>
<h2>2. System Architecture and Custom Innovation Modules</h2>
<p>Rather than swapping in a pretrained black-box model, we engineered a modular PyTorch 2.x architecture where every innovation sits behind an independent CLI switch (<code>--variant basic|attn|copy|both</code>, <code>--open-vocab</code>, <code>--beam-width</code>). This modularity lets us isolate each hypothesis cleanly on the exact same dataset, vocabulary, and random seed.</p>

<div class="fig fig-arch">
  <img src="{arch_uri}" alt="System Architecture Diagram">
  <div class="caption"><strong>Figure 0 (Architecture Overview).</strong> End-to-end 4-stage pipeline: (1) 2-layer weight-tied LSTM backbone over 32-token contexts, (2) <strong>Module 1</strong> Dual-View Gated Attention fusing lexical (<i>E</i>) and contextual (<i>H</i>) heads, (3) <strong>Module 2</strong> Open-Vocabulary Pointer-Copy head with direct copyable-OOV supervision fed via a skip connection from <i>H, h<sub>T</sub></i>, and (4) length-normalized Beam Search with 3-gram blocking at inference.</div>
</div>

<p><strong>Baseline System &amp; Weight-Tied Backbone.</strong> Our baseline implements deterministic text cleaning, contiguous splitting, explicit <code>&lt;unk&gt;</code> mapping, 32-word sliding windows, top-5 candidate ranking, &ge;30-token autoregressive generation, smoothed Unigram and interpolated Bigram statistical baselines, and a 2-layer LSTM (<code>hidden_dim=256</code>, AdamW <code>lr=5e-4</code>, gradient clipping 5.0, early stopping patience 4). Adopting AWD-LSTM weight tying (Press &amp; Wolf, 2017) with uniform U(&minus;0.1, 0.1) initialization aligns <code>embed_dim = hidden_dim</code> and shares the input embedding matrix with the output projection—slashing basic model parameters by <strong>46.52%</strong> (15.51M &rarr; 8.30M) while simultaneously improving generalization.</p>

<div class="two-col">
  <div class="box">
    <strong class="title">Module 1: Dual-View Gated Attention Readout (<code>attn</code>)</strong>
    <em>Hypothesis:</em> A single final hidden state <i>h<sub>T</sub></i> forgets exact earlier lexical identities (e.g., proper nouns and clause heads) once buried beneath intervening dialogue.<br>
    <em>Design:</em> Two parallel 4-head attention branches (Vaswani et al., 2017) share query <i>h<sub>T</sub></i>: a <strong>lexical branch</strong> attending over raw input embeddings <i>E</i> &isin; &Ropf;<sup><i>T&times;d</i></sup> (producing <i>c</i><sub>lex</sub>) and a <strong>contextual branch</strong> attending over upper-layer LSTM states <i>H</i> &isin; &Ropf;<sup><i>T&times;d</i></sup> (producing <i>c</i><sub>ctx</sub>). A learned vector gate <i>g</i> = &sigma;(<i>W<sub>g</sub></i>[<i>c</i><sub>lex</sub>; <i>c</i><sub>ctx</sub>]) balances lexical lookup against syntactic context dynamically: <i>c</i> = <i>g</i> &#x2299; <i>c</i><sub>lex</sub> + (1&minus;<i>g</i>) &#x2299; <i>c</i><sub>ctx</sub>. Residual fusion with dropout and LayerNorm yields <i>r</i> = LN(<i>h<sub>T</sub></i> + Dropout(<i>c</i>)).
  </div>
  <div class="box">
    <strong class="title">Module 2: Open-Vocabulary Pointer-Copy Head (<code>copy</code>)</strong>
    <em>Hypothesis:</em> Even perfect attention cannot emit a character name absent from the training vocabulary unless the model can route probability directly to context surface tokens (See et al., 2017).<br>
    <em>Design:</em> Additive attention computes context weights &alpha;<sub><i>t</i></sub>, context summary <i>c</i><sub>copy</sub> = &Sigma;<sub><i>t</i></sub> &alpha;<sub><i>t</i></sub><i>h<sub>t</sub></i>, and generation gate <i>p</i><sub>gen</sub> = &sigma;(<i>w<sub>p</sub></i><sup>&top;</sup>[<i>h<sub>T</sub></i>; <i>c</i><sub>copy</sub>] + <i>b</i>). Next-token probability blends generation and copying: <i>P</i>(<i>w</i>) = <i>p</i><sub>gen</sub><i>P</i><sub>vocab</sub>(<i>w</i>) + (1&minus;<i>p</i><sub>gen</sub>)&Sigma;<sub><i>t</i>:<i>x<sub>t</sub>=w</i></sub> &alpha;<sub><i>t</i></sub>. Crucially, Phase 2 (<code>A21-v2</code>) upgrades training loss: whenever <code>target=&lt;unk&gt;</code> already appears in the 32-word context, closed-vocab <code>&lt;unk&gt;</code> NLL is replaced with direct pointer supervision &minus;log((1&minus;<i>p</i><sub>gen</sub>)&Sigma;<sub>match</sub> &alpha;<sub><i>t</i></sub>), and inference extends candidates over raw context surface tokens.
  </div>
</div>

<h3>Phase-2 Explorations &amp; Decoding Architecture</h3>
<ul>
  <li><strong>Morphological Stem Conditioning (<code>A13</code>, Lemma&times;Form):</strong> To test whether linguistic priors improve content-word prediction beyond pure statistical co-occurrence, we built an auxiliary 17,174-class lemma prediction head (loss weight 0.5) whose soft probability-weighted lemma embedding conditions the tied surface readout.</li>
  <li><strong>Full-Corpus Data Scaling (<code>A20</code>):</strong> Holding the exact 9,479,190-parameter <code>A01</code> architecture constant while expanding training from the 21-book subset (3.40M tokens) to all 38 training-pool novels (6.61M tokens) cleanly isolates the pure effect of literary data volume—zero architectural confounders.</li>
  <li><strong>512-Dim Capacity + Cosine Schedule + Open-Vocab Loss (<code>A21-v2</code>):</strong> Widening both embedding and LSTM hidden dimensions to 512 (23,386,646 params) required recalibrating optimization (see Section 4): warmup + cosine LR decay (<code>4e-4 &rarr; 2e-5</code>), dropout <code>0.35</code>, weight decay decoupled to <code>0.0</code> on biases and LayerNorm weights, and direct open-vocab copy supervision.</li>
  <li><strong>Length-Normalized Beam Search with N-Gram Blocking:</strong> Autoregressive greedy decoding suffers from short-sightedness—choosing a locally frequent <i>w</i><sub>1</sub> over a globally stronger multi-word phrase <i>w</i><sub>2</sub>+<i>w</i><sub>3</sub>. We implemented open-vocab-compatible Beam Search (<code>width=5</code>, length penalty <i>L</i><sup>0.7</sup>, <code>no_repeat_ngram_size=3</code>) in <code>nwlm/generation.py</code> and verified it with automated unit tests.</li>
</ul>

<!-- ============================ PAGE 3 ============================ -->
<div class="page-break"></div>
<h2>3. Controlled Ablations, Scaling, and Statistical Rigor</h2>
<p><strong>Repairing the Module-Isolation Gap.</strong> When auditing our initial Phase-1 v2 sweep (<code>A01–A14</code>), we caught a crucial methodological flaw: every single arm had been launched with <code>--variant both</code>, turning on M1 and M2 simultaneously. Treating those deltas as module ablations would have been scientifically wrong. We immediately paused further tweaking and ran a clean four-way isolation ladder on the exact same 21-book pool (seed 42): <code>A19</code> (untied basic), <code>A15</code> (tied basic), <code>A16</code> (tied + M1 only), <code>A17</code> (tied + M2 only), plus <code>A04</code> (seed 43 replicate of <code>A01</code>). Table 1 aggregates the full progression alongside both statistical baselines and Phase-2 Colab scaling arms.</p>

<table class="data">
  <thead>
    <tr><th>Model / Arm</th><th>Pool</th><th>Params</th><th>ID ALL PPL</th><th>ID WORD PPL</th><th>ID Top-1 / Top-5</th><th>OOD ALL PPL</th><th>OOD WORD PPL</th><th>OOD Top-1 / Top-5</th></tr>
  </thead>
  <tbody>
    {main_rows}
  </tbody>
</table>
<div class="caption"><strong>Table 1.</strong> Complete v2 benchmark across statistical baselines, controlled 21-book module isolations, independent seed-43 replicate (<code>A04</code>), and Phase-2 Colab extensions (<code>A13/A20/A21-v2</code>). All headline evaluations use identical Family A windows (Test-ID <i>n</i>=824,923 / 688,175 WORD; Test-OOD <i>n</i>=554,203 / 467,387 WORD).</div>

<div class="fig">
  <img src="{fig1_uri}" alt="Figure 1: WORD Perplexity Progression and Efficiency">
  <div class="caption"><strong>Figure 1.</strong> (a) Non-punctuation WORD perplexity from untied basic (<code>A19</code>) through isolated modules (<code>A15/A16/A17/A01</code>) and Phase-2 scaling (<code>A13/A20/A21-v2</code>). (b) Parameter efficiency on unseen Test-OOD novels: weight tying halves parameters while improving PPL, 38-book scaling drops OOD WORD PPL by -14.76% with zero extra parameters, and <code>A21-v2</code> achieves 124.0513.</div>
</div>

<div class="callout-insight">
  <strong>Core Empirical Takeaway — Architectural Synergy vs. Scaling Efficiency:</strong> Every custom module contributes independently on unseen novels: weight tying cuts 46.52% of parameters while dropping OOD WORD PPL from 184.5138 &rarr; 175.4674; M1 alone reaches 165.9639; M2 alone reaches 169.7585; and combining both (<code>A01</code>) reaches 163.2843. Yet the single highest-leverage efficiency jump came from <strong>data scaling</strong>: keeping the exact 9.48M-parameter <code>A01</code> network and training on all 38 books (<code>A20</code>) lowered OOD WORD PPL by <strong>-24.1039 points (-14.76%)</strong> with <em>zero</em> added parameters—more than twice the combined module gain!
</div>

<p><strong>Seed Variance Floor (A01 vs. A04).</strong> Repeating the exact 21-book <code>both</code> configuration at seed 43 (<code>A04</code>: 152.0686 ID / 162.3310 OOD WORD PPL vs. <code>A01</code>: 151.7408 / 163.2843) establishes an empirical seed half-spread of just <strong>&plusmn;0.11% ID / &plusmn;0.29% OOD</strong>. Every headline architectural gain and Phase-2 scaling leap exceeds this seed-noise band by <strong>11&times; to 50&times;</strong>, giving us confidence that our reported hierarchy reflects genuine generalization rather than initialization luck.</p>

<!-- ============================ PAGE 4 ============================ -->
<div class="page-break"></div>
<h2>3.2 Paired Bootstrap Confidence Intervals (1,000 Replicates)</h2>
<p>To test whether observed perplexity drops are statistically distinguishable from sampling noise over the test books, we dumped per-target token losses for every checkpoint and ran <strong>1,000-replicate paired percentile bootstrap tests</strong> over identical <code>word_target</code> windows (<code>runs/2026-12-08-v2-bootstrap/</code>). Figure 2 and Table 2 report the exact 95% confidence intervals for every core architectural contrast and Phase-2 scaling jump.</p>

<div class="fig">
  <img src="{fig2_uri}" alt="Figure 2: Paired Bootstrap Confidence Intervals">
  <div class="caption"><strong>Figure 2.</strong> Paired 1,000-replicate bootstrap 95% CIs on Test-ID (<i>n</i>=688,175) and Test-OOD (<i>n</i>=467,387) WORD PPL deltas. Negative values indicate lower (better) perplexity; all 10 contrasts lie strictly left of zero with tight, non-overlapping uncertainty bands.</div>
</div>

<table class="data">
  <thead>
    <tr><th>Paired Comparison</th><th>Effect Isolated</th><th>Test-ID WORD &Delta; (95% CI)</th><th>Test-OOD WORD &Delta; (95% CI)</th></tr>
  </thead>
  <tbody>
    {boot_html}
  </tbody>
</table>
<div class="caption"><strong>Table 2.</strong> Exact paired bootstrap deltas and 95% confidence intervals (all computed via identical window IDs; 0% falls outside every single interval).</div>

<h3>How to Read the Marginal Contrasts</h3>
<ul>
  <li><strong>Clean Additivity Between M1 and M2:</strong> Adding M2 on top of an already strong M1 readout (<code>A01 vs A16</code>) still delivers <strong>-3.4206% ID / -1.6146% OOD</strong>, while adding M1 on top of M2 (<code>A01 vs A17</code>) delivers <strong>-4.9229% ID / -3.8137% OOD</strong>. Neither module subsumes the other: Dual-View Attention strengthens general lexical/syntactic context representations, whereas Pointer-Copy specializes in copying recurring local tokens.</li>
  <li><strong>Cumulative Gains vs. Untied Baseline:</strong> From our starting untied LSTM baseline (<code>A19</code>: 175.7732 ID / 184.5138 OOD WORD PPL) to our final open-vocabulary model (<code>A21-v2</code>: 99.2023 / 124.0513), cumulative perplexity drops by <strong>-43.56% ID</strong> and <strong>-32.77% OOD</strong> while improving Top-5 next-word recall from 47.14% &rarr; <strong>51.32%</strong> (ID) and 45.99% &rarr; <strong>49.23%</strong> (OOD).</li>
  <li><strong>Linguistic Stems (<code>A13</code>) Pass WORD Bootstrap, Yet Trail Data Scaling:</strong> The auxiliary lemma head yields a statistically significant content-word improvement (<strong>-2.3540% ID / -2.0745% OOD</strong> WORD PPL vs <code>A01</code>). However, because it adds 5.53M parameters (+58.3%, from 9.48M &rarr; 15.01M) and shifts ALL-token OOD PPL by only -0.3844 (close to seed noise), we concluded that investing compute into broader training prose (<code>A20</code>) is dramatically more parameter-efficient.</li>
</ul>

<!-- ============================ PAGE 5 ============================ -->
<div class="page-break"></div>
<h2>4. Turning Dead Ends into Insight: Failures, Debugging, and Controls</h2>
<p>Real empirical research rarely proceeds in a straight line. Documenting what <em>failed</em>—and why—drove every major engineering breakthrough in Phase 2. Below we summarize four turning points archived candidly in <code>report/FAILURE_ANALYSIS.md</code> and <code>report/ARM_SUMMARY.md</code>.</p>

<p><strong>1. Diagnosing the "In-Vocabulary Redistribution" Trap.</strong> Early in v2, our copy head appeared oddly muted on unseen novels. Inspecting the source code and probing a real <em>Middlemarch</em> prompt (<code>"mr. casaubon had never been a man of"</code>) exposed the root cause: in the closed-vocab implementation, <code>p_copy.scatter_add_(1, context_ids, copy_attention)</code> scattered pointer weight strictly onto existing vocabulary IDs, and the auxiliary copy loss skipped any target equal to <code>UNK_ID</code>. Even when <code>A04</code> locked <strong>0.8976</strong> attention mass directly onto the slot containing <em>casaubon</em>, that slot decoded to <code>&lt;unk&gt;</code>, making it structurally impossible to emit the string <em>casaubon</em>. This diagnosis directly motivated the Phase-2 Open-Vocabulary Pointer Loss (Section 2), which cut unseen <code>copy_oov</code> (<i>n</i>=552) perplexity from <strong>328.6315 &rarr; 193.6789 (-41.07%)</strong> and lifted Top-5 OOV recall from 21.38% &rarr; <strong>26.09%</strong> (Figure 3b).</p>

<p><strong>2. Pruning Unstable Micro-Tweaks via Same-Seed Controls.</strong> Before scaling, we tested four plausible architectural refinements on the 21-book pool (<code>A05–A18</code>). Table 3 records their exact ALL-token PPL deltas relative to same-seed baselines (<code>A01</code> for s42, <code>A04</code> for s43, <code>A15</code> for <code>A18</code>). Crucially, had we trusted single-seed results on seed 42, we would have falsely celebrated both inter-layer attention (<code>A07</code>: -0.8132 OOD) and contextual copy keys (<code>A11</code>: -1.2438 OOD). Replicating both at seed 43 immediately reversed their signs (+1.9710 and +1.0937 OOD). Even more revealingly, <code>A08</code> achieved the second-lowest validation loss among tied arms (4.2563 vs <code>A04</code>'s 4.2619) yet degraded Test-ID PPL by +0.7669—proving validation loss alone cannot reliably rank tiny mechanism tweaks.</p>

<table class="data">
  <thead>
    <tr><th>Exploratory Arm (Same-Seed Contrast)</th><th class="num">&Delta; Test-ID ALL PPL</th><th class="num">&Delta; Test-OOD ALL PPL</th><th>Honest Verdict</th></tr>
  </thead>
  <tbody>
    {neg_html}
  </tbody>
</table>
<div class="caption"><strong>Table 3.</strong> All seven pruned exploratory branches from <code>runs/2026-12-03-corpus-v2/</code> (positive = worse). Both <code>A07/A08</code> and <code>A11/A14</code> flipped signs across seeds 42 vs. 43 and were honestly rejected rather than cherry-picked.</div>

<p><strong>3. Stabilizing 512-Dim Cloud Training &amp; Catching a Data-Loader Bug.</strong> Moving Phase-2 runs to Google Colab GPUs exposed two real engineering hurdles. First, evaluating <code>A13</code> crashed inside <code>evaluate_copy_oov()</code> with <code>ValueError: too many values to unpack (expected 5)</code> because the lemma-augmented loader yielded 8-tuples while the evaluation helper expected 5-tuples; fixing tuple unpacking cleanly unblocked <code>A13</code>, <code>A20</code>, and <code>A21-v2</code>. Second, our first 512-dim open-vocabulary run (<code>A21</code> attempt-01, constant <code>lr=1e-3</code>) spiked catastrophically in Epoch 2 (validation PPL jumped <strong>94.4781 &rarr; 124.5698</strong>). Lowering the peak LR to <code>4e-4</code> with warmup + cosine decay to <code>2e-5</code>, raising dropout from <code>0.25 &rarr; 0.35</code>, and decoupling weight decay (<code>0.0</code> on LayerNorm/biases) produced smooth convergence to <strong>59.7949</strong> validation PPL at Epoch 9 (<code>A21-v2</code>, Figure 3a).</p>

<div class="fig">
  <img src="{fig3_uri}" alt="Figure 3: Curves, OOV Copy, and Negative Branches">
  <div class="caption"><strong>Figure 3.</strong> (a) Training (dashed) vs. validation (solid) cross-entropy loss across epochs showing smooth convergence without severe overfitting up to best epoch 9 (<code>A21-v2</code>). (b) Unseen-book <code>copy_oov</code> probe (<i>n</i>=552). (c) Summary of exploratory variants failing cross-seed reproducibility.</div>
</div>

<!-- ============================ PAGE 6 ============================ -->
<div class="page-break"></div>
<h2>5. Qualitative Evidence: OOV Copying and Beam Search Loop Audit</h2>
<p><strong>Unseen Character Name Recovery (<em>Middlemarch</em>, #145).</strong> Figure 4a–b inspects a strictly unseen passage ending <em>"...i hear that mr . <u>lydgate</u> is both . &quot; &quot; oh , mr ."</em> where <em>lydgate</em> never occurs in the frozen vocabulary. <code>A15 Basic</code> guesses {lyd_a15}. Even the strong 512-dim <code>A21-v2</code> model with <code>--open-vocab</code> disabled guesses {lyd_a21c}. Toggling <code>--open-vocab</code> on—using the <em>exact same trained weights</em>—focuses copy attention on slot 22 with weight <strong>{lyd_attn:.4f}</strong> (gate <i>p</i><sub>gen</sub>={lyd_pgen:.3f}) and promotes <strong><em>lydgate</em> straight to Rank 1 (43.62%)</strong>.</p>

<div class="fig">
  <img src="{fig4_uri}" alt="Figure 4: Copy Attention Heatmap and Decoding Quality">
  <div class="caption"><strong>Figure 4.</strong> (a) Real <code>A21-v2</code> copy attention &alpha;<sub><i>t</i></sub> peaking at 1.00 on slot 22 (<em>lydgate</em>). (b) Top-5 candidate probabilities contrasting closed-vocab substitution against open-vocab copying. (c) Average 40-token continuation diversity and repetition across Greedy, Top-<i>k</i> sampling, and Beam Search.</div>
</div>

<div class="callout-loop">
  <strong>Real Greedy-Loop Failure vs. Beam Search (Same <em>Middlemarch</em> Prompt, Colab CUDA):</strong><br>
  &bull; <strong><code>A01</code> Greedy (<code>w=1</code>, R4=0.219):</strong> <em>"{a01_loop_quote}"</em> — trapped repeating the exact phrase three times consecutively.<br>
  &bull; <strong><code>A21-v2</code> Beam (<code>w=5, norep=3</code>, R4=0.000):</strong> <em>"{a21_beam_quote}"</em> — fluent dialogue, zero loops, clean pronoun control.
</div>

<p><strong>Controlled Beam Sweep &amp; Fair 3-Model Comparison.</strong> Initially we wondered whether strong Beam Search alone drove <code>A21-v2</code>'s generation advantage—and whether wider beams always help. Running a controlled sweep on Colab CUDA (Table 4a) uncovered a striking surprise: <strong>pure Beam Search without n-gram blocking (<code>norep=0</code>) actually <em>worsens</em> neural repetition</strong>, raising 4-gram loops from 30.41% (greedy) to 40.54% (<code>w=3</code>) and 37.16% (<code>w=5</code>) because global sequence probability rewards safe repeating phrases. Adding <code>no_repeat_ngram=3</code> immediately drives loops to 0.00%, with <code>w=5</code> hitting the optimal Distinct-1/Distinct-2/latency sweet spot (1.058s vs 2.299s for <code>w=8</code>). Putting all three models under the <em>exact same</em> Beam Search (Table 4b) rescues every checkpoint from loops—while base model quality still ranks monotonically (<strong>A15 87.18% &rarr; A01 89.74% &rarr; A21-v2 90.38%</strong>).</p>

<div class="small-grid">
  <div>
    <table class="data">
      <thead><tr><th>(a) Beam Sweep Config (4 Prompts, 40 tok)</th><th class="num">D1</th><th class="num">D2</th><th class="num">R4</th><th class="num">Time</th></tr></thead>
      <tbody>{sweep_html}</tbody>
    </table>
  </div>
  <div>
    <table class="data">
      <thead><tr><th>(b) Fair 3-Model Beam</th><th class="num">Greedy D2/R4</th><th class="num">Beam D2/R4</th><th class="num">35w Beam</th></tr></thead>
      <tbody>{fair_html}</tbody>
    </table>
  </div>
</div>

<h2>6. Conclusion, Limitations, and Future Work</h2>
<p><strong>Conclusion.</strong> Systematic, hypothesis-driven experiments over 40 Gutenberg novels yield three durable lessons: (1) weight tying (-46.52% params, -4.90% OOD), Dual-View Gated Attention (-5.42%), and Open-Vocab Pointer-Copy (-3.25%, -6.94% joint) are independently verified, complementary modules passing 1,000-replicate paired bootstrap tests; (2) data scaling on the exact 9.48M architecture (<code>A20</code>: -14.76% OOD) delivers larger parameter-efficiency gains than local architectural micro-tweaks or auxiliary lemma heads; and (3) combining 512-dim cosine training with direct open-vocab copy supervision and 3-gram-blocked Beam Search achieves <strong>99.2023 ID / 124.0513 OOD WORD PPL</strong>, copies unseen names at Rank 1, and eliminates greedy loops completely.</p>
<p><strong>Limitations &amp; Roadmap.</strong> First, a sequential 2-layer LSTM limits coreference strictly to 32 tokens and takes ~60 min/epoch at 512 dims on T4 GPUs. Second, Phase-2 scaling arms (<code>A13/A20/A21-v2</code>) used a single seed (42), and while <code>copy_oov</code> PPL fell -41.07%, Top-1 OOV accuracy (13.04%) leaves headroom for stricter copy-gate supervision. Third, next-word cross-entropy still rewards local bigram certainty over long-horizon phrasing; extending our vertical lexical priors with horizontal <strong>Multi-Token Prediction (MTP)</strong> (Gloeckle et al., 2024)—predicting <i>t+1&hellip;t+k</i> via causal heads sharing the tied vocabulary matrix—alongside book-length <strong>Transformer self-attention</strong> is our natural next step.</p>

<h2>References &amp; AI Assistance Disclosure</h2>
<p class="refs">
[1] Merity, S., Keskar, N. S., &amp; Socher, R. (2018). Regularizing and Optimizing LSTM Language Models. <em>ICLR</em>. &nbsp;
[2] Press, O., &amp; Wolf, L. (2017). Using the Output Embedding to Improve Language Models. <em>EACL</em>. &nbsp;
[3] See, A., Liu, P. J., &amp; Manning, C. D. (2017). Get To The Point: Summarization with Pointer-Generator Networks. <em>ACL</em>. &nbsp;
[4] Vaswani, A., et al. (2017). Attention Is All You Need. <em>NeurIPS</em>. &nbsp;
[5] Gloeckle, F., et al. (2024). Better &amp; Faster Large Language Models via Multi-Token Prediction. <em>ICML</em>.<br>
<strong>Code &amp; AI Assistance:</strong> <a href="https://github.com/bumeidai100110/COMP3057_NextWordProject" style="color:#0D9488;text-decoration:none;">github.com/bumeidai100110/COMP3057_NextWordProject</a>. AI tools assisted with code scaffolding, debugging, plotting, and draft phrasing; the author designed the experiments, approved runs, verified outputs and tests (46 CPU tests), and takes full responsibility.
</p>

</body>
</html>
"""
    HTML_OUT.write_text(html_doc, encoding="utf-8")
    print("[Report] Wrote HTML:", HTML_OUT)

    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.as_uri(),
    ]
    subprocess.check_call(cmd)
    print("[Report] Rendered PDF:", PDF_OUT, f"({PDF_OUT.stat().st_size/1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
