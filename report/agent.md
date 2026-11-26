# agent.md — Report Zone

**Path:** `report/`
**Owner:** report agent
**Last updated:** 2026-11-25

Read `../agent.md` first. This zone owns two things that must never drift apart: **the record of
what the user actually required**, and **the documents that claim to satisfy it**. Any figure in a
document must trace to `../runs/`; any requirement change lands in §3 here before it lands in prose.

---

## 1. Custody and what is frozen

| File | Status |
|---|---|
| `PROPOSAL_FINAL.md` | **frozen** — source of the submitted one-page proposal. Do not edit; keep it as the record of what was submitted |
| `COMP3057_Project_Proposal_Final.pdf` | **frozen** — the file actually submitted 2026-10-26 |
| `COMP3057_Project_Proposal_WangFeiran24262366.docx` | frozen — earlier version, filename-convention copy |
| `PROJECT_OVERVIEW.md` | **working document** — the report skeleton. This is what gets revised |
| `PROJECT_OVERVIEW.docx` / `.pdf` | derived from `PROJECT_OVERVIEW.md`; regenerate, never hand-edit |
| `Project_Requirement_2026-27.pdf` | course specification, read-only reference |
| `Project_Topics_2026-27.pdf` | topic guide, read-only reference |
| `Project_Proposal_Sample_Outline_2026-27.pdf` | sample structure, read-only reference |
| `make_docs.py` | the md → docx generator |
| `一些ideas.txt` | the user's own idea scratchpad (style transfer, phrase-level tokens, multi-branch rollback); leave in place, never overwrite |
| `~$*.docx` | two Word lock leftovers, harmless, ignore |

`make_docs.py` resolves its inputs relative to its own directory, so it works from inside `report/`
without arguments and writes the derived files here.

---

## 2. Course spec digest (source: `Project_Requirement_2026-27.pdf`)

| Item | Requirement |
|---|---|
| Nature | individual capstone; must learn from data with **at least one deep neural component** |
| Topic | must come from the Topic Guide; a new topic is not permitted. This project uses Topic 6, "What is the next word in this book?" |
| Scope | all listed basic functionality **plus at least two custom innovation modules**; modules are compulsory, not bonus |
| What counts as a module | a substantial capability/method beyond the listed basic functionality, addressing a clear task-specific problem, integrated into the working system; state input, output, design and role; novelty relative to the basic system is enough |
| What does **not** count | required data cleaning, the basic neural model, the prescribed baseline and metrics, routine parameter tuning, swapping a library, a display-only interface |
| Isolation requirement | report **basic only, basic + module 1, basic + module 2, basic + both**, on the same held-out test set and metrics; discuss useful gains, trade-offs and negative results honestly |
| Framework | PyTorch 2.0+; matplotlib/seaborn; GPU recommended |
| Code deliverable | complete, modular, commented implementation; **switches or configurations for running the comparison variants**; a README that reproduces the results |
| Visualisation deliverable | training curves, task-specific evaluation results, examples from the basic and complete systems, comparisons showing each module's contribution |
| Report | **3–6 pages, PDF**, structure: Introduction / Methodology / Results and analysis / Conclusion and future work |
| Video | **about 3 minutes**: problem, main findings, demo of basic functionality, what each module adds |
| Marking | 100 = Code 40 + Report 30 + Video 30; the one-page proposal is continuous assessment, outside the 100 |
| Code 40 | functionality; code quality (organisation, readability, modularity, comments); documentation (run instructions, reproduction); module design + relevance + integration + **demonstrated contribution** |
| Report 30 | problem definition; methodology and analysis with controlled comparisons; discussion and reflection (results, limitations, improvements); writing quality |
| Deadlines (23:59 HKT) | proposal **26 Oct 2026** (submitted) · final submission **7 Dec 2026** · late = −10 %/day, max 3 days |

---

## 3. Requirement ledger

Status values: **done** (implemented and evidenced), **partial** (exists but a known defect
undermines the claim), **open** (not started), **frozen** (submitted, no longer changeable). Module
labels in this ledger follow the mapping in `../agent.md` §2.7; result names are the neutral
`basic / attn / copy / both / m1 / m2 / attn+morph` set.

| # | Requirement | Source | Status | Evidence / blocker |
|---|---|---|---|---|
| R1 | Topic chosen from the Topic Guide (Topic 6, next-word prediction) | spec | done | `PROPOSAL_FINAL.md` |
| R2 | At least one deep neural component | spec | done | 2-layer LSTM, 5.01 M params |
| R3 | All basic functionality of Topic 6 | spec + topic guide | done | four functions: cleaning/splitting/vocab/windows; top-5 prediction; 40-word generation; baseline comparison |
| R4 | ≥ 2 custom modules, each with input/output/design/role | spec | **partial** | M1 and M2 exist and run; M2's *integration* into `both` is decoupled from M1 (`../code/agent.md` D3) |
| R5 | Isolate each module: basic / +M1 / +M2 / +both, same test set and metrics | spec | **partial** | four variants measured; partial seed replication basic n=3, combo n=2 (EVAL-18); accuracy deltas below seed spread remain unresolved |
| R6 | A simple baseline distinct from basic functionality | spec | done | add-0.1 unigram and Jelinek-Mercer bigram, same test sets |
| R7 | Report 3–6 pages, PDF, four prescribed sections | spec | open | `PROJECT_OVERVIEW.md` is a skeleton with §10 empty |
| R8 | Video about 3 minutes | spec | open | not started |
| R9 | Modular commented code + variant switches + reproducing README | spec | **partial** | code is modular and switchable; README is stale after the zone reorganisation |
| R10 | Visualisations: curves, evaluation results, examples, module comparison | spec | **partial** | PNGs exist under `../runs/`; no curated figure set for the report yet |
| R11 | Cite data sources, download dates, and why the data is suitable | spec | done (needs refresh) | `data/agent.md` §2–3; documents still quote the pre-audit version |
| R12 | AI-use disclosure | user (proposal §6) | done | proposal §6; keep an equivalent paragraph in the report |
| R13 | Final submission by 7 Dec 2026 23:59 HKT | spec | open | 11 days from 2026-11-26 |
| R14 | Maintain per-zone `agent.md` plus a root architecture doc | user, 2026-11-25 | done | this file set |
| R15 | Expand the corpus from same-style, clean literary sources | user, 2026-11-24 | done (decision recorded) | six candidates downloaded and measured; primary corpus deliberately unchanged |
| R16 | Correct the pre-audit measurement defects before reporting | user, agreed 2026-11-24 | done 2026-11-25 | punctuation/word-target split, proper-noun rule and train-slice collection, frequency buckets, unpadded generation, early-stop metric all fixed; only D3 (M1→copy coupling) remains, behind `--copy-readout` |
| R17 | Report numbers must be honest about negative results | spec + user | **partial** | the `p_gen ≈ 0.89` analysis is exactly the required negative result, but it is not yet in any document |

---

## 4. Report versions

| Version | File | Date | Contents | Blocker |
|---|---|---|---|---|
| v1 (proposal) | `PROPOSAL_FINAL.md` → `COMP3057_Project_Proposal_Final.pdf` | 2026-10-26 | one page: 10 books, 983 K tokens, 24-word context, modules named "Hierarchical Multi-Head Attention" and "Character-Level CNN Encoder" | **submitted and frozen.** Superseded on every technical detail by what was built |
| v1 (overview) | `PROJECT_OVERVIEW.md` → `.docx` / `.pdf` | 2026-10-26 | 16 sections, full protocol, §10 results empty | stale measurements, pre-reorg paths, TBD tables |
| v2 (report) | `PROJECT_OVERVIEW.md`, revised | target 2026-11-29 | real results, 32-token context, WORD headline, honest negative results | not started |

The proposal is frozen but **not wrong about the question**: same task, same dataset family, same
two module *ideas*. It is wrong about numbers and about the module descriptions. The report must
state the difference explicitly rather than quietly rewriting history — one sentence in §1 of the
report ("the proposal anticipated X; the implemented system differs in Y because Z").

Every v0 number in v2 comes from `runs/2026-11-24-four-variant/results/*_metrics.json` **as
re-evaluated on 2026-11-25**; every morphology number comes from `runs/2026-11-26-morph/results/`;
the combined `attn+morph` checkpoint and its α scan come from `runs/2026-11-26-attn-morph/results/`.
Nothing from `results/_pre_fix/` may be quoted except when the report deliberately discusses the
defect.

---

## 5. Stale claims in `PROJECT_OVERVIEW.md` — exact fix list

| Section | What it says now | Must become |
|---|---|---|
| §3.3 splits | window counts computed at 24 tokens | 32 tokens: train 982,963 / val 122,647 / Test-ID 122,650 / Test-OOD 325,122 |
| §3.5 pilot statistics | words-per-window mean 20.00, 32.47 % of windows under 20 words | 26.67 words, p5 = 22, 0.83 % under 20 `[unverified]` — no persisted JSON field; figure traces to an audit stdout run, re-measure before it enters the report |
| §3.6 pilot baselines | bigram Test-ID 174.14 / 15.81 % / 35.19 % only | add the WORD row: 279.68 / 9.93 % / 26.15 %; state that 15.81 % counted punctuation |
| §4.2 model | describes the net without the parameter count | add 5,011,840 parameters and note the untied output matrix is 2.72 M of it |
| §4.5 checklist | "24-word context" | 32-token context, mean 26.67 words `[unverified]` — see §3.5 row |
| §5.2 M1 design | "learned gate" (implies scalar), "24 words" | element-wise H-dimensional gate; 32 tokens; add the exact ablation numbers |
| §6.2 M2 design | copy head presented as fully integrated in `both` | state that the copy head reads the raw LSTM state, not the M1 readout (D3), or fix the code first |
| §7.3 metrics | perplexity / top-1 / top-5, one family | two families, ALL and WORD, WORD as headline, with the reason (16.59 % training-stream punctuation targets; 16.65 % corpus-wide audit figure) |
| §9.1 file structure | flat repository | five zones: `code/` `data/` `runs/` `report/` `archive/` |
| §9.2 commands | `python train.py` from the root | `Set-Location code/` + `& "D:\Anything\python\python.exe"` + absolute `--output-dir/--results-dir` |
| §9.4 outputs | `checkpoints/`, `results/` | `runs/<run>/checkpoints`, `runs/<run>/results` |
| §10.1–10.3 | three tables of `TBD` | fill from `../runs/agent.md` §3, including parameters, cost, and the negative results |
| §16 appendix | pilot measurements on 2,000 tokens | either delete or relabel as superseded |

Anything not listed above but quoting 174.14 / 15.81 % / "24 words" / 8,000–10,000 vocabulary is
stale by definition and gets the same treatment. Three further markers of a stale draft: buckets
labelled `freq 1–5`, proper-noun counts of 1,121 types / 369 in vocabulary, and generation samples
starting "the old child is a mere truth of his age". The authoritative numbers are `../runs/agent.md`
§3.2 and §3.4 as re-measured on 2026-11-25.

One analysis the report should not miss: under the corrected buckets, the `freq 0–2` band scores
20.8–26.8 % top-1, which looks like rare-word competence but is accuracy on a **merged `<unk>`
class** — the model learns "a rare word comes next", not which word. The genuine rare band
(`freq 3–5`, n = 1,449) stays at 0.000. Stated that way it is a result, not a gap.

---

## 6. Documentation pipeline

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\report"
& "D:\Anything\python\python.exe" make_docs.py
```

What `make_docs.py` does: `build_proposal` renders `PROPOSAL_FINAL.md` as a one-page A4 document
with a right-aligned header and inline `**bold**` / `` `code` `` runs; `build_overview` renders
`PROJECT_OVERVIEW.md` with heading levels, bullet and numbered lists, quote blocks, pipe tables
(→ Word table, header row bold, 9 pt), and fenced code blocks (Consolas 9 pt).

What it does **not** do: images, footnotes, PDF export, sub-package bundling, page numbers. The PDF
is produced separately (Word → PDF), so a regenerated `.docx` must be re-exported by hand.

Rule: never edit a `.docx` by hand. Edit the `.md`, re-run, re-export.

---

## 7. Writing rules for the report

1. English, technical register, no marketing adjectives.
2. Two metric families always; WORD is the headline. A table that shows only ALL is a defect.
3. Perplexity to two decimals, accuracies to two decimals with a percent sign.
4. Every table states its source run directory and, when relevant, the JSON key.
5. Any comparison smaller than plausible seed variance is written as "not resolved with a single
   seed", never as an improvement.
6. Negative results are a section, not an omission: the copy gate staying at 0.89, the `freq 3–5`
   band at 0.000, the `<unk>` bucket's inflated accuracy, the one-seed limitation, and the
   `attn+morph` combination failing to beat either single module on Test-ID (127.77 WORD ppl vs
   `attn` 125.04 and morph flat 127.23; top-1 +0.0008 only). The α scan selects `α = 1.0`, so the
   composed path is a diagnostic, not a shipped decoder. Sources: `runs/2026-11-26-attn-morph/results/`,
   summary in `../runs/agent.md` §3.8.
7. The AI-use paragraph mirrors the proposal's §6 and states what was AI-assisted versus done by
   the student.
8. 3–6 pages means 3–6; a 7-page report is a marking risk, not an achievement.

---

## 8. Open questions for the user

| # | Question | Why it blocks |
|---|---|---|
| 1 | The submitted proposal says 24-word context; the implementation now uses 32 tokens. Report as a deviation, or revert the code to 24? | affects every number and the "what changed since the proposal" paragraph |
| 2 | ~~Three seeds for `basic` and `both`, or a cheaper two-seed comparison?~~ **resolved**: the full multi-seed study was cancelled by the scope decision; only basic n=3 / combo n=2 partial replication exists (EVAL-18) | closed; report deltas below seed spread as unresolved |
| 3 | Fix M1→copy coupling before submission (needs retraining `both`), or document it as a limitation? | decides whether "both" can be sold as integration |
| 4 | Is the ~3 minute video scripted by the user or drafted here? | 30 marks, not started |

---

## Requirements R18-R21

Continuing the R1–R17 ledger in §3. Status values follow the same `done` / `partial` / `open` /
`frozen` scheme. All four are `open` until their evidence lands in the M2 run directory.

| # | Requirement | Source | Status | Evidence / blocker |
|---|---|---|---|---|
| R18 | Dual-output contract: the model outputs lemma and form together; the surface string is obtained by table lookup; both the flat surface probability and the lemma × form probability are reported | user, morph design | **partial** | `results/m2_eval.json` (flat / composed / lemma groups), `results/oracle_form.json`; schema in `../code/agent.md` §M2.5; report prose not yet written |
| R19 | Joint training under the λ schedule: lemma selection is learned first, then form; the λ curve is reproducible and written into the metrics JSON | user, morph design | **partial** | per-epoch `lambda` in `results/m2_history.json`; schedule in `../code/agent.md` §M2.6; report prose not yet written |
| R20 | Structurally derivable decoding: `(lemma, form)` combinations absent from training are assembled by rule; the rule-assembled share is counted and reported | user, morph design | **partial** | `results/rule_assembly.json`, `results/edge_cases.json`; path in `../code/agent.md` §M2.8; report prose not yet written |
| R21 | Provenance and test ledger: every number traces to a commit, a command and a raw log | user, morph design | **partial** | provenance blocks in morph metrics JSON (`../runs/agent.md` §Provenance fields); rows in `runs/tests/TEST_LOG.md` |

## Version plan

| Version | Commit | Tag | Deliverables | Acceptance criterion |
|---|---|---|---|---|
| v0-baseline | `322dd05` | `v0-baseline` | Five-zone snapshot; four-variant baseline delivered | closed; baseline numbers in `runs/2026-11-24-four-variant/` |
| v1-diagnostics | `8a48d15` | `v1-diagnostics` | Docs refresh; corpus / vocabulary / punctuation / OOV baseline re-measurement; `re_evaluate.py` regression | diagnostics artefacts under `runs/2026-11-26-morph/diagnostics/`; Stage 1 ledger rows |
| v2-morph-data | `11c3709` | `v2-morph-data` | Morphology rules; lemma and form tables | five table JSONs under `runs/2026-11-26-morph/data/`; table tests exit 0; Stage 2 ledger rows |
| v3-model | `d3ba56e` | `v3-model` | `m2` dual-head model; `m1` word-family control; warm start from `basic.pt` | checkpoints and provenance-carrying metrics under `runs/2026-11-26-morph/`; Stage 3 ledger rows |
| v4-eval | `7390106` | `v4-eval` | Combo train/eval, α scan, oracle-form diagnosis, partial seed replication, thermal wrapper and document checkers; all `runs/tests/logs/*` | combo/scan/seed evidence under `results/`; Stage 4–5 ledger rows |
| v5-final | the commit tagged `v5-final` | `v5-final` | Final submission snapshot: implementation report, six zone documents, ledger closure | closed after the report-number and document-consistency checkers run at the document freeze; the full multi-seed study was cancelled by scope decision |

Stage commits and dates are filled by the orchestrator in `runs/tests/TEST_LOG.md` §2.

## M2 implementation report outline

`report/M2_IMPLEMENTATION_REPORT.md` (stage-4 implementation report; currently being rewritten by
the report agent — this zone does not edit it) follows this skeleton:

1. **Problem definition** — next-word prediction on the 10-book corpus; why a flat surface head
   struggles with inflected forms; what the dual-head output adds.
2. **Criteria choice and rejected alternatives** — inflectional rule + irregular table; why prefix
   clustering was rejected (`happen` / `happy` cluster together, `go` / `went` do not); why
   derivational suffixes are kept.
3. **Implementation** — rule engine, lemma / form tables, dual head and `E_lemma` table, λ
   schedule, warm start, decoding path, boundary cases handled.
4. **Four-group number comparison** — baseline bigram, `basic` surface model, M1 word-family
   control, M2 dual-head; same test splits and ALL / WORD metric families; every number cited to
   its metrics JSON.
5. **Negative results** — failures, coverage gaps, head or decoding weaknesses, reported verbatim
   without polishing.
6. **Next steps** — unresolved questions, seed variance, further ablations.

## Git workflow

Full rules and the verified commit/tag table live in `../agent.md` §Git workflow. Zone-local notes:

- Call git by absolute path: `& "D:\Desktop\作业\Git\cmd\git.exe"`. `git` is not on `PATH`; the
  registry-era `D:\作业\Git` path is stale and must not be used.
- Remote `origin` is the private HTTPS repository
  `https://github.com/bumeidai100110/COMP3057_NextWordProject.git`, authenticated through the bundled
  Git Credential Manager. Existing commits: `322dd05`, `8a48d15`, `11c3709`, `d3ba56e`, `0dd5efa`,
  `c6b29cc` (defect fix), `7390106` (`v4-eval`). `v5-final` will be cut on the document-final
  commit; do not invent its hash.
- This zone commits source documents and derived artifacts only; `*.pt` binaries, `__pycache__/` and
  Office lock files are git-ignored. Inspect with `git status --short` / `git diff --stat`; never
  `git reset --hard`. The orchestrator performs commits, tags and pushes; frozen proposal files are
  never edited as part of a workflow change.

## Test commands for this zone

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\report"
$py = "D:\Anything\python\python.exe"

# regenerate derived documents from the working md sources (existing pipeline)
& $py make_docs.py

# read-only check that the baseline metrics still parse
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results
```

- Expected artifacts: `make_docs.py` rewrites the derived `.docx` source under `report/`; the
  metrics summary reads the canonical run without writing into it.
- Ledger: document-pipeline checks are recorded under `runs/tests/TEST_LOG.md`; status is
  `planned` / `see runs/tests/TEST_LOG.md` until the row exists.

## 9. Changelog

| Date | Change |
|---|---|
| 2026-10-26 | Proposal and overview produced and exported; proposal submitted |
| 2026-11-25 | `report/` zone created; all documents, course PDFs and the generator moved here; requirement ledger derived from the course spec PDF; stale-claim list written against `PROJECT_OVERVIEW.md` section by section |
| 2026-11-25 | R16 closed after the metric fix; §5 gains the stale-draft markers and the merged-`<unk>` reading; all v2 numbers now point at the re-measured run |
| 2026-11-25 | R18–R21 ledger rows added; version plan v0–v4; M2 implementation report outline; Git workflow and zone test commands |
| 2026-11-26 | Git facts aligned with root; version plan carries commit hashes and the v5-final placeholder; R18–R21 evidence pointed at existing morph JSONs; v2 source split into v0 and morph runs; naming pointer added |
| 2026-11-26 | Combo and α-scan evidence pointed at `runs/2026-11-26-attn-morph/results/`; §7.6 adds the combo negative result and the flat-decode conclusion; v5-final row narrowed to multi-seed and self-check |
| 2026-11-26 | Finalization: version plan records `v4-eval` = `7390106` and cuts `v5-final` at the document freeze; R5 and open question 2 reflect the cancelled full seed study (partial basic n=3, combo n=2); Git facts aligned to `c6b29cc` and `7390106`; checkers were open at that pass and were closed at the freeze |
