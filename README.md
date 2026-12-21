# COMP3057 Next-Word Language Model

Word-level next-word language model for HKBU COMP3057 Topic 6 (*"What is the next word in this book?"*), Student: Wang Feiran (24262366).

The system implements a 2-layer LSTM baseline (`basic`) with two custom innovation modules:
- **Module 1 (`attn`)**: Dual-view gated attention readout over both lexical embeddings and contextual LSTM hidden states.
- **Module 2 (`copy`)**: Pointer-copy output head that blends vocabulary probabilities with context-window copying via a learned generation gate `p_gen`.
- **Complete System (`both`)**: Weight-tied 256-dim LSTM + Module 1 + Module 2 (and scaled `A21-v2` 512-dim open-vocab + cosine LR).
- **Inference (`predict.py` / `nwlm/generation.py`)**: Top-5 next-word probabilities (`--open-vocab`) and length-normalized Beam Search (`--beam-width`, `--length-penalty`, `--no-repeat-ngram`).

---

## Verified Results (v2 Corpus Contract, Seed 42)

- **Corpus**: 40 Project Gutenberg novels = **38 training books** (8,261,242 tokens) + **2 held-out Test-OOD books** (`145` *Middlemarch* and `153` *Jude the Obscure*, 554,267 tokens). Test-OOD books never enter training, vocabulary construction, or hyper-parameter selection.
- **Vocabulary**: Frozen surface-form vocabulary built from the 38 training books (`data/corpus/vocab_mf4.json`, `min_freq=4`, **V = 28,181**).
- **Training Subset**: Half-library budget (`data/corpus/subsets/half_4245162_seed42.json`, 21 books, 3,396,125 training tokens).
- **Evaluation Denominators**: Family A — Test-ID (`n = 824,923` total / `688,175` non-punctuation `word_target`) and Test-OOD (`n = 554,203` total / `467,387` non-punctuation `word_target`). **WORD PPL** (excluding punctuation) is the headline metric.

| Model / Arm | Params | Test-ID ALL ppl | Test-ID WORD ppl | Test-ID Top-1 / Top-5 | Test-OOD ALL ppl | Test-OOD WORD ppl | Test-OOD Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smoothed Unigram | — | 587.6156 | 1031.3973 | 6.21% / 19.48% | 567.0629 | 960.1775 | 5.51% / 18.33% |
| Interpolated Bigram | — | 227.8282 | 382.6852 | 16.07% / 34.30% | 230.1490 | 376.0714 | 15.86% / 33.82% |
| `A19` Basic untied | 15,509,525 | 101.7670 | 175.7732 | 23.96% / 47.14% | 109.2185 | 184.5138 | 23.27% / 45.99% |
| `A15` Basic tied | 8,295,189 | 98.0867 | 168.6823 | 23.51% / 46.52% | 104.7935 | 175.4674 | 22.82% / 45.49% |
| `A16` + M1 Attention (`attn`) | 9,150,741 | 93.7410 | 157.1150 | 23.80% / 47.03% | 101.4383 | 165.9639 | 23.07% / 45.81% |
| `A17` + M2 Pointer-Copy (`copy`) | 8,623,638 | 93.5821 | 159.5976 | 24.01% / 47.26% | 101.9954 | 169.7585 | 23.27% / 46.02% |
| **`A01` + M1 + M2 (`both`, seed 42)** | 9,479,190 | **89.7428** | **151.7408** | **24.26% / 47.67%** | **98.6212** | **163.2843** | **23.45% / 46.31%** |
| `A04` + M1 + M2 (`both`, seed 43) | 9,479,190 | 89.9983 | 152.0686 | — | 98.2480 | 162.3310 | — |
| `A13` `both` + Lemma×Form (Colab/Drive) | 15,008,684 | 89.1939 | 148.1686 | 24.26% / 47.79% | 98.2368 | 159.8970 | 23.34% / 46.37% |
| **`A20` Full 38-Book `both` (Colab/Drive)** | **9,479,190** | **71.0576** | **116.5182** | **25.27% / 49.07%** | **85.1520** | **139.1804** | **24.27% / 47.46%** |
| **`A21-v2` Full 38-Book 512d Open-Vocab (Colab/Drive)** | **23,386,646** | **61.3958** | **99.2023** | **26.70% / 51.32%** | **76.6930** | **124.0513** | **25.41% / 49.23%** |

*Sources*: `runs/2026-12-08-v2-baselines/results/baselines_v2.json` (`half_corpus`); `runs/2026-12-03-corpus-v2/<arm>/results/*_metrics.json`; `A13`, `A20`, and `A21-v2` verified on Google Drive (`state/colab_status.json`).

### Paired Bootstrap Significance (1,000 Replicates, WORD PPL)

All pairwise module-isolation comparisons resolve cleanly with 95% confidence intervals excluding zero (`runs/2026-12-08-v2-bootstrap/results/`):

| Comparison | Effect Measured | Test-ID WORD Δ (95% CI) | Test-OOD WORD Δ (95% CI) |
|---|---|---:|---:|
| `A15` vs `A19` | Weight tying on `basic` (-46.52% params) | **-4.0341%** `[-4.2714, -3.7863]` | **-4.9029%** `[-5.2086, -4.6197]` |
| `A16` vs `A15` | + Module 1 (Dual-View Attention) | **-6.8575%** `[-7.0679, -6.6473]` | **-5.4161%** `[-5.6787, -5.1563]` |
| `A17` vs `A15` | + Module 2 (Pointer-Copy Head) | **-5.3857%** `[-5.6571, -5.1419]` | **-3.2535%** `[-3.5600, -2.9535]` |
| `A01` vs `A15` | + Both Modules (`both`) | **-10.0435%** `[-10.3002, -9.7854]` | **-6.9432%** `[-7.2287, -6.6536]` |
| `A01` vs `A16` | Marginal gain of M2 over M1 | **-3.4206%** `[-3.6783, -3.1500]` | **-1.6146%** `[-1.8981, -1.3099]` |
| `A01` vs `A17` | Marginal gain of M1 over M2 | **-4.9229%** `[-5.1391, -4.6990]` | **-3.8137%** `[-4.0773, -3.5505]` |
| `A13` vs `A01` | + Lemma×Form auxiliary head (Colab) | **-2.3540%** `[-2.5622, -2.1340]` | **-2.0745%** `[-2.3411, -1.7754]` |
| `A20` vs `A01` | Full 38-book scaling (0 extra params) | **-23.2121%** `[-23.5346, -22.8831]` | **-14.7617%** `[-15.0393, -14.4582]` |
| `A21-v2` vs `A20` | 512d + cosine LR + open-vocab copy | **-14.8611%** `[-15.0565, -14.6607]` | **-10.8702%** `[-11.1066, -10.6269]` |
| `A21-v2` vs `A01` | Total Phase-2 cumulative gain | **-34.6236%** `[-34.9010, -34.3278]` | **-24.0273%** `[-24.2919, -23.7477]` |

### Honest Summary of Exploratory / Negative Branches

- **Reproduced baseline stability**: `A04` (seed 43 of `both` tied256) reproduces `A01` closely (`152.0686` ID / `162.3310` OOD WORD ppl; `±0.11%` ID / `±0.29%` OOD half-spread), confirming core & Phase-2 gains exceed seed variance by `11×–50×`.
- **Non-reproduced / negative mechanism tweaks**: Inter-layer residual attention (`A07`/`A08`/`A18`), embedding dot-product copy (`A05`), residual copy (`A06`), and low-rank contextual copy keys (`A11`/`A14`) either fell inside seed noise or flipped sign across seeds (`report/FAILURE_ANALYSIS.md`, `report/ARM_SUMMARY.md`).
- **Lemma × Form dual-head (`A13`)**: Completed on Google Colab (11 epochs, best epoch 7, synced to Drive) after fixing an 8-tuple batch unpacking bug in `evaluate_copy_oov`; reduces Test-ID WORD ppl by `-3.5722` (`148.1686`) and Test-OOD WORD ppl by `-3.3873` (`159.8970`) vs `A01`, though ALL-token OOD gain (`-0.3844`) sits near seed noise and adds +58% parameters.
- **Full 38-book scaling (`A20`)**: Completed on Google Colab (12 epochs, best epoch 8, synced to Drive); keeping the exact 9.48M-param `both` architecture while doubling training data cuts Test-ID WORD ppl by **-23.21%** (`116.5182`) and unseen-book Test-OOD WORD ppl by **-14.76%** (`139.1804`), with `copy_oov` Top-1 jumping to `13.59%`.
- **512-dim + Cosine LR + Open-Vocab Pointer-Copy (`A21-v2`)**: Completed on Google Colab (12 epochs, best epoch 9, synced to Drive, `23.39M` params; `lr=4e-4` cosine + dropout `0.35`, superseding an initial `lr=1e-3` attempt that diverged at epoch 2). Breaks Test-ID WORD ppl below 100 (**`99.2023`**, `-34.62%` vs `A01`), reduces Test-OOD WORD ppl to **`124.0513`** (`-10.87%` vs `A20`, `-24.03%` vs `A01`), and slashes `copy_oov` PPL by **-41.07%** vs `A20` (`328.6315 → 193.6789`, Top-5 `21.38% → 26.09%`).

---

## Quick Reproduction

### Option A: Google Colab (Recommended for Training & Interactive Demo)

1. Package the frozen v2 corpus locally (45 files, ~15.86 MiB):
   ```powershell
   & "D:\Anything\python\python.exe" code\tools\pack_colab_data.py
   ```
2. Upload `dist/comp3057_v2_data.zip` to Google Drive at `MyDrive/COMP3057_NextWordProject/comp3057_v2_data.zip`.
3. Open [notebooks/COMP3057_Colab_Runner.ipynb](notebooks/COMP3057_Colab_Runner.ipynb) in Colab, mount Drive, and run cells 1–4 for training, auto-syncing checkpoints, and interactive top-5 / generation demos.

### Option B: Local Windows CLI

Use the project Python interpreter (`D:\Anything\python\python.exe`; bare `python` lacks PyTorch):

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"

# 1. Evaluate v2 Unigram & Bigram baselines (CPU, ~25s)
& $py code\tools\eval_v2_baselines.py

# 2. Interactive top-5 prediction & Beam Search generation (with --open-vocab copy)
& $py code\predict.py --checkpoint runs\2026-12-08-phase2-colab\a21-tied512-fullcorpus-openvocab-v2-s42\checkpoints\both.pt --open-vocab --beam-width 5 --length-penalty 0.7 --no-repeat-ngram 3 --prompt "elizabeth looked at mr darcy and"

# 3. 1-click 5-stage capstone live demo (A15 -> A16 +M1 -> A17 +M2 -> A01 -> A21-v2 OV + Beam)
& $py code\tools\video_live_demo.py

# 4. Refresh summary tables and live status dashboard
& $py code\tools\arm_summary.py
& $py code\tools\status_snapshot.py --once

# 5. Run unit tests (no GPU training started)
& $py -m pytest code\tests\test_phase2_upgrades.py code\tests\test_predict_cli.py code\tests\test_arm_summary.py code\tests\test_status_snapshot.py code\tests\test_manifest_jsonable.py code\tests\test_lemma_form_head.py code\tests\test_gpu_thermal_log.py
```

---

## Repository Layout

| Folder | Contents |
|---|---|
| `code/` | `nwlm/` package (`models.py`, `data.py`, `training.py`, `evaluation.py`, `generation.py`, `baselines.py`), CLIs (`train.py`, `predict.py`), unit tests (`code/tests/`), and analysis/ops tools (`code/tools/`) |
| `notebooks/` | `COMP3057_Colab_Runner.ipynb` — Colab Pro training & interactive demo notebook |
| `data/` | `corpus/manifest_v2.json` (40 books), `corpus/vocab_mf4.json` (V=28,181), `corpus/subsets/` |
| `runs/` | Append-only experiment artifacts, v2 arm results (`runs/2026-12-03-corpus-v2/`), Phase-2 Colab checkpoints (`runs/2026-12-08-phase2-colab/`), v2 baselines (`runs/2026-12-08-v2-baselines/`), paired bootstrap CIs (`runs/2026-12-08-v2-bootstrap/`), qualitative demo logs (`runs/2026-12-11-final-demos/`), and fair 3-model Beam Search sweep (`runs/2026-12-18-beam-sweep/`) |
| `report/` | 6-page Final Report (`report/COMP3057_Final_Report_WangFeiran_24262366.pdf`), 300-DPI figures & diagrams (`report/figures/`), 12-slide presentation & subtitled video package (`report/presentation/` — local PDF/PPTX, `COMP3057_Presentation_WangFeiran_24262366.mp4` + `.srt`, `VIDEO_SCRIPT_4MIN.md`), and analysis reports (`ARM_TREE.md`, `ARM_SUMMARY.md`, `FAILURE_ANALYSIS.md`, `dashboard.html`) |
| `state/` | Live state (`STATE.md`), training queue (`training_queue.json`), arm registry (`arm_registry.json`), decisions, and task cards |
| `archive/` | Read-only retired pre-v2 prototypes and void v0 runs (`archive/2026-12-03-pre-v2/`) |

## Final Capstone Deliverables

- **Final Report PDF (6 pages)**: [`report/COMP3057_Final_Report_WangFeiran_24262366.pdf`](report/COMP3057_Final_Report_WangFeiran_24262366.pdf)
- **Publication Figures & Slide Diagrams (300 DPI / 3× Retina)**: [`report/figures/`](report/figures/) (`fig1_progression_ppl.png` .. `fig4_copy_attention_heatmap.png`, `slides/slide_diag_corpus_v2.png`, `slides/slide_diag_arch_v2.png`, `slides/slide_demo_part1_v2.png`, `slides/slide_demo_part2_v2.png`)
- **Presentation Slides (12-Slide Google Slides, Zero-Switch Keynote Edition)**: https://docs.google.com/presentation/d/1ItbZAVgN_AiYDZ_Xr30XRZ_AgGcxKHKAC1a9hs1DJDI/edit (local PDF/PPTX backups in [`report/presentation/`](report/presentation/))
- **Narrated Presentation Video & Subtitles (`00:04:11`, 1920×1200, burned-in cinema-bar English subtitles)**: [`report/presentation/COMP3057_Presentation_WangFeiran_24262366.mp4`](report/presentation/COMP3057_Presentation_WangFeiran_24262366.mp4) & [`COMP3057_Presentation_WangFeiran_24262366.srt`](report/presentation/COMP3057_Presentation_WangFeiran_24262366.srt)
- **4-Minute Zero-Switch Voice-Over Script & Live Demo Script**: [`report/presentation/VIDEO_SCRIPT_4MIN.md`](report/presentation/VIDEO_SCRIPT_4MIN.md) & [`code/tools/video_live_demo.py`](code/tools/video_live_demo.py)

> **Note on retired v0 archive**: Earlier 8-book / 20-book / 31-book runs (including `runs/2026-11-24-four-variant`) used a retired corpus contract and are retained as historical archive only.
