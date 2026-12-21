"""Render 4 retina (3x DPI) HTML+CSS+SVG visuals for the redesigned 12-slide deck via Chrome Headless."""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO_JSON = ROOT / "runs" / "2026-12-17-live-demo" / "demo_5stage.json"
FAIR_BEAM_JSON = ROOT / "runs" / "2026-12-18-beam-sweep" / "fair_beam_3models.json"
SLIDE_FIG_DIR = ROOT / "report" / "figures" / "slides"
HTML_SCRATCH_DIR = Path(
    r"C:\Users\ROG\.gemini\antigravity\brain\3e76a8ae-8c3e-40e3-be34-18a5f28112bf\scratch\visuals"
)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

BASE_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif'
MONO_FONT = '"Cascadia Mono", "Consolas", "Courier New", monospace'


def _render_html(html_str: str, name: str, width: int, height: int) -> Path:
    HTML_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    SLIDE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    html_path = HTML_SCRATCH_DIR / f"{name}.html"
    out_png = SLIDE_FIG_DIR / f"{name}.png"
    html_path.write_text(html_str, encoding="utf-8")
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--force-device-scale-factor=3",
        f"--window-size={width},{height}",
        f"--screenshot={out_png}",
        html_path.as_uri(),
    ]
    subprocess.check_call(cmd)
    print(f"[Visual] Rendered {out_png.name} ({width}x{height} @3x)")
    return out_png


def build_corpus_diagram() -> None:
    w, h = 680, 460
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #FAF9F6; }}
  body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #FAF9F6;
    font-family: {BASE_FONT};
    color: #0F172A;
    padding: 10px 14px;
  }}
  .wrap {{
    display: flex; flex-direction: column; height: 100%; justify-content: space-between; gap: 10px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 13px 16px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
  }}
  .card-warm {{
    background: #FFFDF7;
    border: 1px solid #FDE68A;
    border-radius: 12px;
    padding: 12px 16px;
    box-shadow: 0 6px 18px rgba(180, 83, 9, 0.06);
  }}
  .hdr-row {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }}
  .title-navy {{ font-size: 13.5px; font-weight: 800; letter-spacing: 0.3px; color: #1E293B; }}
  .title-amber {{ font-size: 13px; font-weight: 800; letter-spacing: 0.3px; color: #B45309; }}
  .badge-mono {{
    font-family: {MONO_FONT}; font-size: 11px; font-weight: 700;
    color: #0D9488; background: #ECF6F4; padding: 2px 8px; border-radius: 99px;
  }}
  .badge-amber {{
    font-family: {MONO_FONT}; font-size: 11px; font-weight: 700;
    color: #B45309; background: #FEF3C7; padding: 2px 8px; border-radius: 99px;
  }}
  .authors {{ font-size: 11px; color: #64748B; margin-bottom: 10px; }}
  .split-bar {{
    display: flex; gap: 5px; height: 42px; margin-bottom: 10px;
  }}
  .seg {{
    border-radius: 8px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; color: #FFFFFF; line-height: 1.25;
  }}
  .seg-train {{ flex: 80; background: linear-gradient(135deg, #1E293B 0%, #334155 100%); }}
  .seg-val {{ flex: 10; background: #0284C7; }}
  .seg-tid {{ flex: 10; background: #0D9488; }}
  .seg-main {{ font-size: 11.5px; font-weight: 800; }}
  .seg-sub {{ font-family: {MONO_FONT}; font-size: 9.8px; opacity: 0.92; }}
  .sub-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .pill {{
    border-radius: 8px; padding: 7px 10px; text-align: center; font-size: 10.6px; line-height: 1.38;
  }}
  .pill-blue {{ background: #F1F5F9; border: 1px solid #E2E8F0; color: #1E293B; }}
  .pill-teal {{ background: #ECF6F4; border: 1px solid #99F6E4; color: #0F766E; }}
  .pill strong {{ font-weight: 700; }}
  .mono {{ font-family: {MONO_FONT}; }}

  .firewall {{
    display: flex; align-items: center; gap: 10px; margin: 1px 0;
  }}
  .fw-line {{ flex: 1; border-top: 2px dashed #DC2626; opacity: 0.75; }}
  .fw-pill {{
    background: #FDF2F2; border: 1.5px solid #DC2626; color: #B91C1C;
    border-radius: 99px; padding: 4px 14px;
    font-size: 10.2px; font-weight: 800; letter-spacing: 0.45px; white-space: nowrap;
  }}

  .ood-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 7px; }}
  .ood-box {{
    background: #FEF9E7; border: 1px solid #FCD34D; border-radius: 8px;
    padding: 8px 10px; text-align: center; font-size: 10.6px; line-height: 1.4; color: #78350F;
  }}
  .ood-box strong {{ display: block; font-size: 11.2px; color: #92400E; margin-bottom: 2px; }}

  .eval-bar {{
    background: #0B0F19; border: 1px solid #1F2937; border-radius: 10px;
    padding: 9px 14px; text-align: center;
    font-family: {MONO_FONT}; font-size: 11px; font-weight: 700; color: #2DD4BF;
    box-shadow: 0 4px 14px rgba(11, 15, 25, 0.14);
  }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="hdr-row">
        <div class="title-navy">38 TRAINING POOL NOVELS</div>
        <div class="badge-mono">8,261,242 tokens</div>
      </div>
      <div class="authors">Austen · Brontë · Eliot · Hardy · Dickens · Collins · Gaskell · Trollope</div>
      <div class="split-bar">
        <div class="seg seg-train">
          <div class="seg-main">TRAIN 80%</div>
          <div class="seg-sub">21b: 3.40M tok | 38b: 6.61M tok</div>
        </div>
        <div class="seg seg-val">
          <div class="seg-main">VAL</div>
          <div class="seg-sub">10%</div>
        </div>
        <div class="seg seg-tid">
          <div class="seg-main">Test-ID</div>
          <div class="seg-sub">10%</div>
        </div>
      </div>
      <div class="sub-grid">
        <div class="pill pill-blue">
          <strong>Frozen Vocab: <span class="mono">vocab_mf4.json</span></strong><br>
          <span class="mono">V = 28,181 (min_freq = 4, &lt;unk&gt;)</span>
        </div>
        <div class="pill pill-teal">
          <strong>Test-ID Windows: <span class="mono">n = 824,923</span></strong><br>
          <span class="mono">688,175 non-punct WORD targets</span>
        </div>
      </div>
    </div>

    <div class="firewall">
      <div class="fw-line"></div>
      <div class="fw-pill">ZERO-LEAKAGE FIREWALL · NEVER IN VOCAB, TRAIN, OR TUNING</div>
      <div class="fw-line"></div>
    </div>

    <div class="card-warm">
      <div class="hdr-row">
        <div class="title-amber">2 COMPLETELY HELD-OUT TEST-OOD NOVELS</div>
        <div class="badge-amber">554,267 tokens</div>
      </div>
      <div class="ood-grid">
        <div class="ood-box">
          <strong>Middlemarch (#145, George Eliot)</strong>
          Unseen OOV: <span class="mono">lydgate, bulstrode</span>
        </div>
        <div class="ood-box">
          <strong>Jude the Obscure (#153, T. Hardy)</strong>
          <span class="mono">554,203 win · 467,387 WORD</span>
        </div>
      </div>
    </div>

    <div class="eval-bar">
      Evaluation: Non-Punct WORD PPL &nbsp;·&nbsp; copy_oov (n = 552) &nbsp;·&nbsp; 1,000× Paired Bootstrap CIs
    </div>
  </div>
</body>
</html>"""
    _render_html(doc, "slide_diag_corpus_v2", w, h)


def build_arch_diagram() -> None:
    w, h = 1200, 425
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #FAF9F6; }}
  body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #FAF9F6;
    font-family: {BASE_FONT};
    color: #0F172A;
    padding: 10px 14px 8px 14px;
  }}
  .canvas {{
    position: relative;
    width: 100%; height: 100%;
    display: flex; flex-direction: column;
  }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 24px 1fr 24px 1fr 24px 1fr;
    align-items: stretch;
    height: 350px;
  }}
  .stage {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 12px 13px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .stage-dark {{
    background: #0F172A;
    border: 1px solid #1E293B;
    color: #F8FAFC;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.16);
  }}
  .pill-hdr {{
    border-radius: 8px; padding: 7px 10px;
    font-size: 11.2px; font-weight: 800; letter-spacing: 0.45px;
    color: #FFFFFF; text-align: center;
  }}
  .bg-navy {{ background: #1E293B; }}
  .bg-teal {{ background: #0D9488; }}
  .bg-blue {{ background: #0284C7; }}
  .bg-coral {{ background: #D95F26; }}

  .node {{
    border-radius: 9px; padding: 9px 10px; text-align: center;
    font-size: 11.2px; line-height: 1.38;
  }}
  .node-slate {{ background: #F8FAFC; border: 1px solid #CBD5E1; color: #0F172A; }}
  .node-blue {{ background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A; }}
  .node-teal {{ background: #ECF6F4; border: 1px solid #99F6E4; color: #0F766E; }}
  .node-amber {{ background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; }}
  .node-dark-teal {{ background: #0D2B26; border: 1px solid #10B981; color: #A7F3D0; }}
  .node-dark-slate {{ background: #1E293B; border: 1px solid #334155; color: #E2E8F0; }}
  .node-dark-amber {{ background: #1F1B12; border: 1px solid #F59E0B; color: #FDE68A; }}

  .node strong {{ display: block; font-size: 11.6px; margin-bottom: 2px; }}
  .math {{ font-family: {MONO_FONT}; font-size: 10.6px; }}
  .down-arr {{ text-align: center; line-height: 1; height: 14px; display: flex; justify-content: center; align-items: center; }}
  .conn {{ display: flex; align-items: center; justify-content: center; }}
  .skip-bar {{
    height: 46px; width: 100%; position: relative;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="cols">
      <!-- STAGE 1 -->
      <div class="stage">
        <div class="pill-hdr bg-navy">1 · TIED LSTM BACKBONE</div>
        <div class="node node-blue">
          <strong>32-Token Context Window</strong>
          <span class="math">xₜ₋₃₁ … xₜ &nbsp;(V = 28,181)</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#1E293B" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-slate">
          <strong>Weight-Tied Embedding E</strong>
          256d / 512d · <span class="math">E ≡ W_outᵀ</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#1E293B" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-slate">
          <strong>2-Layer LSTM Encoder</strong>
          States <span class="math">H</span>, Query <span class="math">hₜ</span><br>
          <span style="font-weight:800;">−46.52% fewer params</span>
        </div>
      </div>

      <div class="conn">
        <svg width="24" height="120" viewBox="0 0 24 120">
          <path d="M2 35 L18 35" stroke="#0D9488" stroke-width="2" fill="none"/>
          <path d="M13 30 L19 35 L13 40" stroke="#0D9488" stroke-width="2" fill="none" stroke-linecap="round"/>
          <path d="M2 86 L18 86" stroke="#0D9488" stroke-width="2" fill="none"/>
          <path d="M13 81 L19 86 L13 91" stroke="#0D9488" stroke-width="2" fill="none" stroke-linecap="round"/>
        </svg>
      </div>

      <!-- STAGE 2 -->
      <div class="stage">
        <div class="pill-hdr bg-teal">2 · M1: DUAL-VIEW ATTN</div>
        <div class="node node-teal">
          <strong>Lexical Branch (4-Head)</strong>
          Query <span class="math">hₜ</span> over Keys <span class="math">E → c_lex</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#0D9488" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-teal">
          <strong>Contextual Branch (4-Head)</strong>
          Query <span class="math">hₜ</span> over Keys <span class="math">H → c_ctx</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#0D9488" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-dark-teal">
          <strong>Gated Readout Fusion</strong>
          <span class="math">g = σ(W[c_lex; c_ctx])</span><br>
          <span class="math">r = LN(hₜ + Drop(c))</span><br>
          <span style="font-weight:800;">−5.42% OOD WORD</span>
        </div>
      </div>

      <div class="conn">
        <svg width="24" height="40" viewBox="0 0 24 40">
          <path d="M2 20 L18 20" stroke="#0284C7" stroke-width="2" fill="none"/>
          <path d="M13 15 L19 20 L13 25" stroke="#0284C7" stroke-width="2" fill="none" stroke-linecap="round"/>
        </svg>
      </div>

      <!-- STAGE 3 -->
      <div class="stage">
        <div class="pill-hdr bg-blue">3 · M2: OPEN-VOCAB COPY</div>
        <div class="node node-blue">
          <strong>Additive Pointer Attention αₜ</strong>
          <span class="math">p_gen = σ(wₚᵀ[hₜ; c_copy] + b)</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#0284C7" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-teal">
          <strong>Hybrid Open-Vocab Dist.</strong>
          <span class="math">P = p_gen·P_vocab(r) + (1−p_gen)·Σαₜ</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#D95F26" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-amber">
          <strong>Direct Open-Vocab Copy Loss</strong>
          <span class="math">L = −log((1−p_gen)·Σα_match)</span><br>
          <span style="font-weight:800;">−41.07% copy_oov PPL</span>
        </div>
      </div>

      <div class="conn">
        <svg width="24" height="40" viewBox="0 0 24 40">
          <path d="M2 20 L18 20" stroke="#D95F26" stroke-width="2" fill="none"/>
          <path d="M13 15 L19 20 L13 25" stroke="#D95F26" stroke-width="2" fill="none" stroke-linecap="round"/>
        </svg>
      </div>

      <!-- STAGE 4 -->
      <div class="stage stage-dark">
        <div class="pill-hdr bg-coral">4 · LENGTH-NORM BEAM</div>
        <div class="node node-dark-slate">
          <strong>Beam Width w = 5</strong>
          Score = <span class="math">log P / L⁰·⁷</span><br>
          Escapes myopic <span class="math">w₁</span> vs <span class="math">w₂+w₃</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#F59E0B" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-dark-amber">
          <strong>No-Repeat 3-Gram Block</strong>
          Open-vocab compatible<br>
          <span style="font-weight:800;">Repeated-4gram: 30.4% → 0.0%</span>
        </div>
        <div class="down-arr">
          <svg width="16" height="14" viewBox="0 0 16 14"><path d="M8 1v9M4 7l4 5 4-5" stroke="#2DD4BF" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="node node-dark-teal">
          <strong>Final A21-v2 Output</strong>
          ID <span class="math">99.2023</span> · OOD <span class="math">124.0513</span><br>
          <span style="white-space:nowrap;"><span class="math">lydgate</span> Rank #1 (<span style="font-weight:800;">43.62%</span>)</span>
        </div>
      </div>
    </div>

    <div class="skip-bar">
      <svg width="100%" height="46" viewBox="0 0 1168 46" preserveAspectRatio="none">
        <path d="M 135 2 L 135 26 Q 135 34 145 34 L 716 34 Q 726 34 726 26 L 726 6"
              fill="none" stroke="#0284C7" stroke-width="2" stroke-dasharray="6 4"/>
        <path d="M 721 12 L 726 4 L 731 12" fill="none" stroke="#0284C7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="230" y="19" width="404" height="24" rx="12" fill="#FAF9F6" stroke="#BAE6FD" stroke-width="1.2"/>
        <text x="432" y="35" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11.2" font-weight="700" fill="#0369A1">
          Skip Connection: Upper LSTM States H &amp; hₜ feed Pointer-Copy directly
        </text>
      </svg>
    </div>
  </div>
</body>
</html>"""
    _render_html(doc, "slide_diag_arch_v2", w, h)


def build_demo_part1() -> None:
    data = json.loads(DEMO_JSON.read_text(encoding="utf-8"))
    w, h = 840, 545

    styles_map = {
        "A15_basic": ("1. A15 Basic Tied", "#64748B", "#131A2B", "#94A3B8", "Closed-vocab baseline guesses unrelated training names"),
        "A16_attn": ("2. A16 + M1 Dual-View Attn", "#38BDF8", "#131A2B", "#7DD3FC", "Sharper contextual focus (~3× Top-1 boost, still closed)"),
        "A17_copy": ("3. A17 + M2 Pointer-Copy", "#F59E0B", "#171D2B", "#FCD34D", "Copy head locks onto 'lydgate', blocked by closed vocab"),
        "A01_both": ("4. A01 Complete Core (M1+M2)", "#22D3EE", "#131A2B", "#67E8F9", "Best 21-book core model (ID 151.74 / OOD 163.28 WORD)"),
        "A21v2_ov": ("5. A21-v2 38b 512d + Open-Vocab", "#10B981", "#0C2420", "#34D399", "OPEN-VOCAB COPY ACTIVE → OOV 'lydgate' hits Rank #1!"),
    }

    rows_html = []
    for st in data["part1_stages"]:
        lbl, ac, fill, tag_col, note = styles_map[st["key"]]
        is_final = st["key"] == "A21v2_ov"
        params_m = st["params"] / 1e6
        if st["mean_p_generate"] is not None and st["copy_diagnostic"] is not None:
            cd = st["copy_diagnostic"]
            tele = (
                f"p_gen={st['mean_p_generate']:.4f} &nbsp;|&nbsp; "
                f"peak: '{html.escape(cd['surface_token'])}' (slot {cd['argmax_position']}, w={cd['weight']:.4f})"
            )
            sub_html = f'<div class="tele" style="color:{tag_col};">{tele}</div><div class="note">{html.escape(note)}</div>'
        else:
            sub_html = f'<div class="tele" style="color:{tag_col};">{html.escape(note)}</div>'

        bars_html = []
        for r_idx, item in enumerate(st["top5"][:3]):
            word = html.escape(item["word"])
            prob = item["probability"]
            pct = prob * 100.0
            bw = max(4.0, min(100.0, (prob / 0.48) * 100.0))
            oov_hit = is_final and r_idx == 0
            bar_col = "#10B981" if oov_hit else ac
            txt_col = "#34D399" if oov_hit else "#E2E8F0"
            badge = ' <span class="oov-pill">OOV</span>' if oov_hit else ""
            bars_html.append(f"""
            <div class="cand-row">
              <div class="cand-word" style="color:{txt_col}; font-weight:{'700' if oov_hit else '500'};">#{r_idx+1} {word}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{bw:.1f}%; background:{bar_col};"></div></div>
              <div class="cand-pct" style="color:{txt_col}; font-weight:{'700' if oov_hit else '500'};">{pct:5.2f}%{badge}</div>
            </div>""")

        border_rule = f"border: 1.5px solid {ac}; box-shadow: 0 0 18px rgba(16,185,129,0.16);" if is_final else "border: 1px solid #1F2937;"
        rows_html.append(f"""
        <div class="stage-row" style="background:{fill}; {border_rule} border-left: 4px solid {ac};">
          <div class="col-left">
            <div class="st-title">{html.escape(lbl)} <span class="pm">[{params_m:.2f}M]</span></div>
            {sub_html}
          </div>
          <div class="col-sep"></div>
          <div class="col-right">
            {''.join(bars_html)}
          </div>
        </div>""")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #0B0F19; }}
  body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #0B0F19;
    font-family: {BASE_FONT};
    color: #F8FAFC;
    padding: 8px 10px;
  }}
  .win {{
    width: 100%; height: 100%;
    background: #0F172A;
    border: 1px solid #1F2937;
    border-radius: 14px;
    overflow: hidden;
    display: flex; flex-direction: column;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }}
  .titlebar {{
    height: 36px; background: #182235; border-bottom: 1px solid #1F2937;
    display: flex; align-items: center; padding: 0 14px; gap: 10px; flex-shrink: 0;
  }}
  .dots {{ display: flex; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; }}
  .tb-text {{ font-size: 11.5px; font-weight: 700; color: #CBD5E1; letter-spacing: 0.2px; }}
  .body {{
    padding: 10px 14px; display: flex; flex-direction: column; gap: 8px; flex: 1;
  }}
  .prompt-box {{
    background: #0B1120; border: 1px solid #1F2937; border-radius: 9px;
    padding: 8px 12px; font-family: {MONO_FONT}; line-height: 1.45;
  }}
  .cmd {{ font-size: 10.6px; font-weight: 700; color: #2DD4BF; margin-bottom: 2px; }}
  .ctx {{ font-size: 10.4px; color: #CBD5E1; }}
  .hl-oov {{ background: #0D3B32; color: #34D399; padding: 1px 5px; border-radius: 4px; font-weight: 700; border: 1px solid #10B981; }}
  .hl-blank {{ color: #F59E0B; font-weight: 700; }}

  .stage-row {{
    border-radius: 9px; padding: 8px 12px;
    display: flex; align-items: center; gap: 12px; flex: 1;
  }}
  .col-left {{ flex: 1.05; min-width: 0; }}
  .st-title {{ font-size: 12px; font-weight: 800; color: #FFFFFF; margin-bottom: 3px; }}
  .pm {{ font-family: {MONO_FONT}; font-size: 10.5px; color: #94A3B8; font-weight: 600; }}
  .tele {{ font-family: {MONO_FONT}; font-size: 10px; margin-bottom: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .note {{ font-size: 10px; color: #94A3B8; }}
  .col-sep {{ width: 1px; align-self: stretch; background: #1F2937; }}
  .col-right {{ flex: 0.95; display: flex; flex-direction: column; gap: 4px; }}
  .cand-row {{ display: flex; align-items: center; gap: 8px; font-family: {MONO_FONT}; font-size: 10.4px; }}
  .cand-word {{ width: 92px; white-space: nowrap; overflow: hidden; }}
  .bar-track {{ flex: 1; height: 9px; background: #0B0F19; border: 1px solid #1F2937; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .cand-pct {{ width: 84px; text-align: right; white-space: nowrap; }}
  .oov-pill {{
    background: #064E3B; color: #34D399; border: 1px solid #10B981;
    border-radius: 4px; font-size: 8.5px; padding: 0 3px; margin-left: 2px;
  }}
</style>
</head>
<body>
  <div class="win">
    <div class="titlebar">
      <div class="dots">
        <div class="dot" style="background:#EF4444;"></div>
        <div class="dot" style="background:#F59E0B;"></div>
        <div class="dot" style="background:#10B981;"></div>
      </div>
      <div class="tb-text">CUDA Inference &nbsp;·&nbsp; python code/tools/video_live_demo.py &nbsp;·&nbsp; 5 checkpoints ({data['elapsed_sec']:.2f}s)</div>
    </div>
    <div class="body">
      <div class="prompt-box">
        <div class="cmd">$ python code/tools/video_live_demo.py &nbsp;[Part 1: Held-Out Middlemarch #145 · Target: 'lydgate' (OOV)]</div>
        <div class="ctx">Context (32w): "...interesting and agreeable . i hear that mr . <span class="hl-oov">lydgate</span> is both . " " oh , mr . <span class="hl-blank">___</span>"</div>
      </div>
      {''.join(rows_html)}
    </div>
  </div>
</body>
</html>"""
    _render_html(doc, "slide_demo_part1_v2", w, h)


def build_demo_part2() -> None:
    data = json.loads(FAIR_BEAM_JSON.read_text(encoding="utf-8"))
    by_key = {item["key"]: item for item in data["part2_35tok"]}
    bench = {item["key"]: item for item in data["benchmark_4prompts_40tok"]}

    rows = [
        ("1. A15 Basic Tied (256d, 21b) · Beam (w=5)", by_key["A15_greedy"], by_key["A15_beam"], "#F59E0B", "#131A2B", False),
        ("2. A01 Core M1+M2 (256d, 21b) · Beam (w=5)", by_key["A01_greedy"], by_key["A01_beam"], "#38BDF8", "#131A2B", False),
        ("3. A21-v2 512d+OV (38b) · Beam (w=5)", by_key["A21v2_greedy"], by_key["A21v2_beam"], "#10B981", "#0C2420", True),
    ]

    cards_html = []
    for title, g, b, ac, fill, is_best in rows:
        badge_txt = f"R4: {g['repeated_4gram']:.3f} → {b['repeated_4gram']:.3f}" + (" [BEST]" if is_best else "")
        border_rule = f"border: 1.5px solid {ac}; box-shadow: 0 0 18px rgba(16,185,129,0.16);" if is_best else "border: 1px solid #1F2937;"
        cards_html.append(f"""
        <div class="gen-card" style="background:{fill}; {border_rule} border-left: 4px solid {ac};">
          <div class="gen-top">
            <div class="gen-title">{html.escape(title)}</div>
            <div class="gen-metrics">
              <span>D1: <strong>{b['distinct_1']:.3f}</strong></span>
              <span class="sep">|</span>
              <span>D2: <span class="muted">{g['distinct_2']:.3f} →</span> <strong style="color:#34D399;">{b['distinct_2']:.3f}</strong></span>
            </div>
            <div class="r4-badge" style="border-color:{ac}; color:{'#34D399' if is_best else '#E2E8F0'};">{badge_txt}</div>
          </div>
          <div class="gen-text">→ {html.escape(b['text'])}</div>
        </div>""")

    loop_g = by_key["A01_greedy"]
    phrase = "she was not a little surprised"
    raw_loop = loop_g["text"]
    tail_idx = raw_loop.find(phrase)
    loop_snippet = html.escape(raw_loop[tail_idx:]) if tail_idx != -1 else html.escape(raw_loop)
    loop_snippet = loop_snippet.replace(
        html.escape(phrase),
        f'<span class="loop-hl">{html.escape(phrase)}</span>',
    )

    a15_g, a15_b = bench["A15_greedy"]["mean_distinct_2"] * 100, bench["A15_beam"]["mean_distinct_2"] * 100
    a01_g, a01_b = bench["A01_greedy"]["mean_distinct_2"] * 100, bench["A01_beam"]["mean_distinct_2"] * 100
    a21_g, a21_b = bench["A21v2_greedy"]["mean_distinct_2"] * 100, bench["A21v2_beam"]["mean_distinct_2"] * 100

    w, h = 1180, 400
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #0B0F19; }}
  body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #0B0F19;
    font-family: {BASE_FONT};
    color: #F8FAFC;
    padding: 8px 10px;
  }}
  .win {{
    width: 100%; height: 100%;
    background: #0F172A;
    border: 1px solid #1F2937;
    border-radius: 14px;
    overflow: hidden;
    display: flex; flex-direction: column;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }}
  .titlebar {{
    height: 32px; background: #182235; border-bottom: 1px solid #1F2937;
    display: flex; align-items: center; padding: 0 16px; gap: 10px; flex-shrink: 0;
  }}
  .dots {{ display: flex; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; }}
  .tb-text {{ font-size: 11.8px; font-weight: 700; color: #CBD5E1; }}
  .body {{
    padding: 8px 16px; display: flex; flex-direction: column; gap: 6px; flex: 1;
  }}
  .prompt-bar {{
    background: #0B1120; border: 1px solid #1F2937; border-radius: 8px;
    padding: 5px 14px; font-family: {MONO_FONT}; font-size: 11.0px; color: #2DD4BF;
  }}
  .loop-bar {{
    background: #221015; border: 1.2px solid #EF4444; border-left: 4px solid #EF4444;
    border-radius: 8px; padding: 6px 12px;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .loop-pill {{
    background: #450A0A; color: #FCA5A5; border: 1px solid #DC2626;
    border-radius: 5px; padding: 2px 8px; white-space: nowrap; flex-shrink: 0;
    font-family: {MONO_FONT}; font-size: 9.8px; font-weight: 700; letter-spacing: 0.2px;
  }}
  .loop-text {{
    font-family: {MONO_FONT}; font-size: 10.1px; color: #FEE2E2;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1;
  }}
  .loop-hl {{
    background: #450A0A; color: #FCA5A5; padding: 1px 4px; border-radius: 3px; font-weight: 700;
  }}
  .loop-r4 {{
    font-family: {MONO_FONT}; font-size: 10.2px; font-weight: 700; color: #FCA5A5;
    background: #450A0A; border: 1px solid #EF4444; border-radius: 5px;
    padding: 2px 9px; white-space: nowrap; flex-shrink: 0;
  }}
  .gen-card {{
    border-radius: 9px; padding: 6px 14px;
    display: flex; flex-direction: column; justify-content: center; gap: 4px; flex: 1;
  }}
  .gen-top {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
  .gen-title {{ font-size: 12.2px; font-weight: 800; color: #FFFFFF; }}
  .gen-metrics {{ font-family: {MONO_FONT}; font-size: 11.0px; color: #CBD5E1; }}
  .muted {{ color: #94A3B8; }}
  .sep {{ margin: 0 8px; color: #475569; }}
  .r4-badge {{
    font-family: {MONO_FONT}; font-size: 10.6px; font-weight: 700;
    background: #0B0F19; border: 1.2px solid; border-radius: 6px; padding: 2px 11px;
  }}
  .gen-text {{
    font-family: {MONO_FONT}; font-size: 10.8px; color: #E2E8F0; line-height: 1.35;
  }}
  .sum-bar {{
    background: #0B2027; border: 1px solid #0D9488; border-radius: 8px;
    padding: 6px 14px; text-align: center;
    font-family: {MONO_FONT}; font-size: 11.0px; font-weight: 700; color: #5EEAD4;
  }}
</style>
</head>
<body>
  <div class="win">
    <div class="titlebar">
      <div class="dots">
        <div class="dot" style="background:#EF4444;"></div>
        <div class="dot" style="background:#F59E0B;"></div>
        <div class="dot" style="background:#10B981;"></div>
      </div>
      <div class="tb-text">Colab CUDA &nbsp;·&nbsp; Fair 3-Model Comparison under Identical Beam Search (w=5, α=0.7, norep=3)</div>
    </div>
    <div class="body">
      <div class="prompt-bar">
        Prompt: "dorothea looked earnestly at mr casaubon when she entered the library , for she knew that ..."
      </div>
      <div class="loop-bar">
        <div class="loop-pill">GREEDY LOOP (A01, w=1)</div>
        <div class="loop-text">"... {loop_snippet}"</div>
        <div class="loop-r4">R4: {loop_g['repeated_4gram']:.3f} [3× LOOP]</div>
      </div>
      {''.join(cards_html)}
      <div class="sum-bar">
        4-Prompt Fair Avg (40 tok, Beam R4 = 0.00% all): &nbsp;
        A15 D2 {a15_g:.2f}% → {a15_b:.2f}% &nbsp;|&nbsp;
        A01 D2 {a01_g:.2f}% → {a01_b:.2f}% &nbsp;|&nbsp;
        A21-v2 D2 {a21_g:.2f}% → {a21_b:.2f}%
      </div>
    </div>
  </div>
</body>
</html>"""
    _render_html(doc, "slide_demo_part2_v2", w, h)


def main() -> int:
    build_corpus_diagram()
    build_arch_diagram()
    build_demo_part1()
    build_demo_part2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
