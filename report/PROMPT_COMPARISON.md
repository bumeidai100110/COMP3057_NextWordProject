# Prompt Output Comparison — T-0028

## Scope and decoding

- Device: `cuda`; torch `2.7.1+cu118`; CUDA available: `True`.
- Greedy main table: `temperature 0`, `top-k 0`, `max-len 30`, all four prompts.
  `temperature <= 0` follows the argmax branch; top-k is ignored on that branch.
- Sampled column: prompt 1 only, `max-len 40`, `temperature 0.8`, `top-k 10`, fixed `seed 1234`.
- Probabilities are reported to four decimals. Full top-5, continuation tokens and copy diagnostics are in the per-arm JSON under `runs/2026-12-06-prompt-compare/`.

> **Qualitative evidence only: this prompt comparison is descriptive and is not used to rank arms.**
> Greedy decoding is deterministic; every arm was decoded on the same GPU card with the same torch version.

## Arm inventory and held-out metrics

| Arm | Checkpoint | Params | Mechanism | Test-ID ppl | Test-ID top1 | Test-ID top5 | Test-ID n | Test-OOD ppl | Test-OOD top1 | Test-OOD top5 | Test-OOD n | Best val loss | Status |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| a01-tied256-base-s42 | `runs\2026-12-03-corpus-v2\a01-tied256-base-s42\checkpoints\both.pt` | 9479190 | standard copy score | 89.7428 | 0.2426 | 0.4767 | 824923 | 98.6212 | 0.2345 | 0.4631 | 554203 | 4.2602 | ok |
| a02-untied256-base-s42 | `runs\2026-12-03-corpus-v2\a02-untied256-base-s42\checkpoints\both.pt` | 16693526 | standard copy score | 95.9543 | 0.2444 | 0.4773 | 824923 | 106.2472 | 0.2344 | 0.4626 | 554203 | 4.3337 | ok |
| a03-untied128-base-s42 | `runs\2026-12-03-corpus-v2\a03-untied128-base-s42\checkpoints\both.pt` | 12659734 | standard copy score | 95.6737 | 0.2442 | 0.4776 | 824923 | 105.2286 | 0.2349 | 0.4639 | 554203 | 4.3277 | ok |
| a04-tied256-base-s43 | `runs\2026-12-03-corpus-v2\a04-tied256-base-s43\checkpoints\both.pt` | 9479190 | standard copy score | 89.9983 | 0.2410 | 0.4758 | 824923 | 98.2480 | 0.2319 | 0.4623 | 554203 | 4.2619 | ok |
| a05-tied256-copyembed-s42 | `runs\2026-12-03-corpus-v2\a05-tied256-copyembed-s42\checkpoints\both.pt` | 9413398 | copy-embed-score | 92.3758 | 0.2391 | 0.4714 | 824923 | 101.2420 | 0.2307 | 0.4588 | 554203 | 4.2799 | ok |
| a06-tied256-copyresid-s42 | `runs\2026-12-03-corpus-v2\a06-tied256-copyresid-s42\checkpoints\both.pt` | 9544728 | copy-residual-embed | 89.8518 | 0.2425 | 0.4768 | 824923 | 99.1439 | 0.2331 | 0.4622 | 554203 | 4.2595 | failed |
| a07-tied256-interlyr-s42 | `runs\2026-12-03-corpus-v2\a07-tied256-interlyr-s42\checkpoints\both.pt` | 9610263 | interlayer-attn | 88.9766 | 0.2423 | 0.4770 | 824923 | 97.8080 | 0.2343 | 0.4635 | 554203 | 4.2543 | ok |
| a08-tied256-interlyr-s43 | `runs\2026-12-03-corpus-v2\a08-tied256-interlyr-s43\checkpoints\both.pt` | 9610263 | interlayer-attn | 90.7652 | 0.2416 | 0.4769 | 824923 | 100.2190 | 0.2325 | 0.4627 | 554203 | 4.2563 | ok |
| a11-tied256-copyctx-s42 | `runs\2026-12-03-corpus-v2\a11-tied256-copyctx-s42\checkpoints\both.pt` | 9561112 | copy-ctx-key | 89.8176 | 0.2427 | 0.4766 | 824923 | 97.3773 | 0.2350 | 0.4640 | 554203 | 4.2612 | ok |
| a14-tied256-copyctx-s43 | `runs\2026-12-03-corpus-v2\a14-tied256-copyctx-s43\checkpoints\both.pt` | 9561112 | copy-ctx-key | 90.4118 | 0.2419 | 0.4769 | 824923 | 99.3417 | 0.2323 | 0.4629 | 554203 | 4.2586 | ok |

## Greedy top-1 per prompt (word: probability)

| Arm | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| a01-tied256-base-s42 | the (0.1517) | , (0.2199) | the (0.1478) | " (0.6668) |
| a02-untied256-base-s42 | a (0.2195) | young (0.4261) | the (0.1790) | , (0.4445) |
| a03-untied128-base-s42 | it (0.1584) | of (0.2550) | a (0.1174) | " (0.5099) |
| a04-tied256-base-s43 | the (0.1376) | of (0.1259) | a (0.1695) | " (0.5009) |
| a05-tied256-copyembed-s42 | the (0.1648) | . (0.3415) | age (0.0800) | " (0.7449) |
| a06-tied256-copyresid-s42 | — | — | — | — |
| a07-tied256-interlyr-s42 | the (0.1858) | of (0.2478) | mine (0.1200) | " (0.4244) |
| a08-tied256-interlyr-s43 | it (0.2541) | . (0.1730) | his (0.1150) | " (0.6251) |
| a11-tied256-copyctx-s42 | it (0.1402) | young (0.2053) | a (0.0773) | " (0.4209) |
| a14-tied256-copyctx-s43 | the (0.1503) | , (0.2459) | a (0.1947) | " (0.6555) |

## Copy-head diagnostics

All loaded checkpoints expose a copy head (`use_copy=True`). `mean_p_generate` averages the prompt-forward gate with the 30 greedy continuation steps. Prompt 3's target slot is the surface word `casaubon`; it is OOV in the vocab and encoded as `<unk>`, so the slot is matched by prompt-token position.

| Arm | mean_p_generate | P3 argmax token | P3 argmax decoded | P3 argmax weight | P3 `casaubon` slot mass |
|---|---:|---|---|---:|---:|
| a01-tied256-base-s42 | 0.8193 | a | a | 0.8650 | 0.0044 |
| a02-untied256-base-s42 | 0.9263 | mr | mr | 0.9997 | 0.0001 |
| a03-untied128-base-s42 | 0.9220 | a | a | 0.6498 | 0.2714 |
| a04-tied256-base-s43 | 0.9281 | casaubon | <unk> | 0.8976 | 0.8976 |
| a05-tied256-copyembed-s42 | 0.9848 | casaubon | <unk> | 0.1660 | 0.1660 |
| a06-tied256-copyresid-s42 | — | — | — | — | — |
| a07-tied256-interlyr-s42 | 0.8088 | mr | mr | 0.8025 | 0.0089 |
| a08-tied256-interlyr-s43 | 0.8517 | mr | mr | 0.6588 | 0.2418 |
| a11-tied256-copyctx-s42 | 0.8975 | a | a | 0.9418 | 0.0090 |
| a14-tied256-copyctx-s43 | 0.8957 | a | a | 0.5242 | 0.4328 |

## Sampled continuation — prompt 1 (seed 1234, 40 tokens)

| Arm | Unique tokens / 40 | Continuation |
|---|---:|---|
| a01-tied256-base-s42 | 33/40 | miss crawford could not help her , and she felt a great deal too much to think of that ; but she had not thought of it in a very short tone . " i have been to think of |
| a02-untied256-base-s42 | 21/40 | the the the the question the the the the the the the proposition is the the object of the man . " " i hope you will , " said magdalen . she stood still . " what do you |
| a03-untied128-base-s42 | 27/40 | mr . glascock had never been a man of any sort ; and , as he went out , the man had never been at the house ; but he did not think of anything else . but he did |
| a04-tied256-base-s43 | 29/40 | miss garth are not able to be able to speak that you have any right to know . " " i have been very sorry , " said mr . gibson , with a sudden solemnity . " i am |
| a05-tied256-copyembed-s42 | 25/40 | we are not in this state of mind . it is a natural , a very small piece of work , of a very small one . we know nothing . the world is not a man . ' ' |
| a06-tied256-copyresid-s42 | — | failed: see `a06-tied256-copyresid-s42.json` |
| a07-tied256-interlyr-s42 | 32/40 | she should be very well acquainted with her own own powers . her spirits were not at all acknowledged in the course of her conversation ; but when she was so happy as to have her own own , she |
| a08-tied256-interlyr-s43 | 28/40 | miss marjoribanks was in his way . she had a right to make out of her the greatest encouragement . she had not been a person to tell her what he had to do with her . he had never |
| a11-tied256-copyctx-s42 | 30/40 | mr . boldwood has come to be a fool ; but it would be a very different thing . it is not a matter of course that she is to go and look at him . " " you would |
| a14-tied256-copyctx-s43 | 26/40 | a woman may not a woman have a great taste , but , though she is a person of great nature , has a little right to have the advantage of being so , and to have no doubt of |

## Greedy continuations — 30 tokens per prompt

### a01-tied256-base-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: the 0.1517; mr 0.0792; it 0.0773; a 0.0654; she 0.0642
  - continuation: the admiral is not the most agreeable of the party . " " i am sure i am very glad to see you , " said miss crawford , with
- **P2** `pip was a young orphan`
  - top-5: , 0.2199; . 0.1754; of 0.1699; to 0.1309; ; 0.0678
  - continuation: , and a little young man , and a little young man , and a little boy , and a little boy , and a little boy , and a
- **P3** `mr. casaubon had never been a man of`
  - top-5: the 0.1478; his 0.1454; a 0.0906; her 0.0187; any 0.0178
  - continuation: the world . " " i am sure i am very glad to see him . " " i am sure i am very glad to see him . "
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.6668; she 0.0727; the 0.0520; and 0.0464; ' 0.0269
  - continuation: " i am sure i am not the only person to be able to be the only person in the world . " " i am sure i am very

### a02-untied256-base-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: a 0.2195; the 0.1284; it 0.0415; his 0.0325; , 0.0174
  - continuation: a a a a a a a a a a a a a a a a a a a a a a a a a a a man , a
- **P2** `pip was a young orphan`
  - top-5: young 0.4261; a 0.1192; poor 0.0095; , 0.0083; clever 0.0074
  - continuation: young young woman young woman young young woman young young woman young young woman young young woman a young man of her age , and a young woman of her
- **P3** `mr. casaubon had never been a man of`
  - top-5: the 0.1790; his 0.0934; a 0.0782; an 0.0423; mr 0.0394
  - continuation: the old man . the old man was a man of the old squire , and he was a man of the kind . he was a man of the
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: , 0.4445; " 0.1026; and 0.0690; the 0.0606; she 0.0422
  - continuation: , as she had been in the room , she had been in the room , and had been in the room , and had been in the room ,

### a03-untied128-base-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: it 0.1584; the 0.1076; i 0.0597; there 0.0436; a 0.0337
  - continuation: it is a great deal better than a man . " " i am sure it is a very great thing to be sure , " said mrs . trevelyan
- **P2** `pip was a young orphan`
  - top-5: of 0.2550; , 0.1503; in 0.0660; . 0.0564; to 0.0246
  - continuation: of the family . the family were a great deal of the most agreeable importance to them . the family were a great deal of the most agreeable importance to
- **P3** `mr. casaubon had never been a man of`
  - top-5: a 0.1174; the 0.0955; his 0.0555; fashion 0.0385; an 0.0181
  - continuation: a man who had been a man of a man who had been a man of a man . he had been a man of a man who had been
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.5099; and 0.0965; but 0.0784; - 0.0568; ' 0.0389
  - continuation: " i am sure i am sure i am sure i am sure i am sure i am sure i am sure i am sure i am sure i am

### a04-tied256-base-s43

- **P1** `it is a truth universally acknowledged that`
  - top-5: the 0.1376; she 0.1215; it 0.1092; a 0.0802; mrs 0.0548
  - continuation: the truth is that the truth is that the truth is that the truth is that the truth is that the truth is that the truth is that the truth
- **P2** `pip was a young orphan`
  - top-5: of 0.1259; , 0.0950; . 0.0737; who 0.0681; to 0.0667
  - continuation: of her own . she was a little too much for her . she was a little for her , and she was a little for her . she was
- **P3** `mr. casaubon had never been a man of`
  - top-5: a 0.1695; his 0.1556; the 0.1113; any 0.0243; an 0.0203
  - continuation: a man . he had been a man of a man who had been a man of a man who had been a man of a man who had been
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.5009; she 0.0771; but 0.0532; ' 0.0443; and 0.0419
  - continuation: " i don't know what i have done , " said mrs . dodd . " i don't know what i have done , " said the doctor . "

### a05-tied256-copyembed-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: the 0.1648; she 0.1098; it 0.0971; i 0.0796; you 0.0389
  - continuation: the lady is not a woman of the most importance . " " i am sure i am not so sure of it , " said miss garth , with
- **P2** `pip was a young orphan`
  - top-5: . 0.3415; , 0.2151; ; 0.0874; ! 0.0667; of 0.0594
  - continuation: . " " i am sure i am sure i am very glad to see you , " said the doctor . " i am sure i am not so
- **P3** `mr. casaubon had never been a man of`
  - top-5: age 0.0800; the 0.0778; his 0.0482; a 0.0458; fashion 0.0222
  - continuation: age . he had been a little older than he had been , and he had been a little older than he had been . he had been a little
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.7449; ' 0.0583; and 0.0312; but 0.0235; she 0.0228
  - continuation: " i am sure i am not to be a fool . " " i am sure i am not so sure of it . " " i am sure

### a06-tied256-copyresid-s42

**Failed:** FileNotFoundError — missing checkpoint: D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-03-corpus-v2\a06-tied256-copyresid-s42\checkpoints\both.pt

### a07-tied256-interlyr-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: the 0.1858; she 0.1556; mr 0.0941; he 0.0914; it 0.0861
  - continuation: the general should be in the same way , and that the general was not in the least in the least in the way of the conversation . " i
- **P2** `pip was a young orphan`
  - top-5: of 0.2478; , 0.1149; . 0.0969; to 0.0457; girl 0.0262
  - continuation: of the family , who had been a little more than a young lady , and who had been a little more than a young lady , and had been
- **P3** `mr. casaubon had never been a man of`
  - top-5: mine 0.1200; his 0.0784; the 0.0457; age 0.0436; a 0.0428
  - continuation: mine . " " i am sure i am not sure of that . " " i am sure i am sure i am not sure of that . "
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.4244; and 0.0931; she 0.0734; but 0.0466; it 0.0464
  - continuation: " i am sure you will not be able to make me happy . " " i am sure i am not sure of that . " " i am

### a08-tied256-interlyr-s43

- **P1** `it is a truth universally acknowledged that`
  - top-5: it 0.2541; the 0.1500; mr 0.0523; i 0.0353; you 0.0343
  - continuation: it is a truth to be supposed that it is a truth to be supposed that it is a truth to be a matter of course . " " i
- **P2** `pip was a young orphan`
  - top-5: . 0.1730; man 0.1075; , 0.1045; ; 0.0608; woman 0.0551
  - continuation: . " " i don't know what you mean , " said mrs . dodd . " i don't know what you mean . " " i don't know what
- **P3** `mr. casaubon had never been a man of`
  - top-5: his 0.1150; age 0.0354; a 0.0346; thirty 0.0265; forty 0.0240
  - continuation: his . he had been a man of his . he had been a man of his . he had been a man of his own . he had been
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.6251; and 0.0811; ' 0.0740; but 0.0280; she 0.0278
  - continuation: " i have no doubt i have been so much obliged to you , my dear , that i have been very sorry to see you . " " i

### a11-tied256-copyctx-s42

- **P1** `it is a truth universally acknowledged that`
  - top-5: it 0.1402; the 0.1065; she 0.0940; you 0.0651; i 0.0621
  - continuation: it is not to be acknowledged that it is not a matter of course to be acknowledged . " " i am sure you will not be able to be
- **P2** `pip was a young orphan`
  - top-5: young 0.2053; , 0.1729; . 0.1253; ! 0.0575; ; 0.0545
  - continuation: young man . he had a young man , and he had a great deal of good - humour , and had been a very good man , and had
- **P3** `mr. casaubon had never been a man of`
  - top-5: a 0.0773; age 0.0722; the 0.0522; his 0.0490; mine 0.0276
  - continuation: a man . he had been a man of a man , and had been a man of a man , and had been a man of a man to
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.4209; she 0.0942; and 0.0837; but 0.0656; ' 0.0577
  - continuation: " i am sure i am not so much obliged to you , " said she , " that i am not to be obliged to be obliged to be

### a14-tied256-copyctx-s43

- **P1** `it is a truth universally acknowledged that`
  - top-5: the 0.1503; she 0.1376; it 0.0968; miss 0.0567; mrs 0.0497
  - continuation: the truth is that the truth is that the truth is that the truth is , that the truth is , that the truth is , that the truth is
- **P2** `pip was a young orphan`
  - top-5: , 0.2459; of 0.2087; . 0.0705; ; 0.0425; who 0.0418
  - continuation: , who was a young man of a very kind young man , and who was a young man of a very kind young man , who was a man
- **P3** `mr. casaubon had never been a man of`
  - top-5: a 0.1947; the 0.1236; his 0.0615; forty 0.0281; age 0.0205
  - continuation: a family , and had been a man of a family , and had been a man of a family , and had been a man of a family ,
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.6555; ' 0.0665; and 0.0545; she 0.0327; - 0.0315
  - continuation: " i am sure i am not the man to be the man of the world . " " i am not the man to be the man , "

## Notes and failures

- `a06-tied256-copyresid-s42` did not load: `checkpoints/both.pt` is missing; only `epoch_01.pt` … `epoch_11.pt` remain. No epoch checkpoint was substituted. The failure traceback and command are in `a06-tied256-copyresid-s42.json`. The appendix below uses a derived inference bundle built from epoch_08.pt (see appendix provenance).
- Several greedy continuations fall into short repetition loops; this is recorded as observed behaviour, not scored against any arm.
> Round 1 note (superseded): the CLI at that time lacked `--seed`, `--json`, `mean_p_generate` and copy-attention diagnostics; the driver used the `nwlm` Python API (gaps filed in `NEEDS_CODE_CHANGE.md`). `predict.py` has since gained `--seed` / `--json` / copy diagnostics, and round 2 re-ran every arm through the CLI with 9/9 strict agreement (see "CLI rerun consistency").
## CLI rerun consistency (round 2)

- Re-run through `code/predict.py` CLI (`--seed`, `--json`, `--device`). Compared against the round-1 API records: **9/9 arms strict match** (top-5 word order, 4-decimal probability, continuation text and tokens, copy-attention slot).
- Per-arm CLI records: `runs/2026-12-06-prompt-compare/cli_rerun/<arm>.json`; strict-match detail: `cli_rerun/consistency.json`; command list: `commands_cli.json`.
- `mean_p_generate` is not compared as a strict field: the CLI averages continuation steps only, while the round-1 API driver averaged the prompt step plus continuation steps. Values are close; see `consistency.json` `mean_p_generate` per prompt.
- No main-table numeric value changed; there are no mismatches requiring a footnote.

## Appendix: A06 from epoch_08.pt (not in main table, not ranked)

> **Best-epoch snapshot, not the final bundle.** This arm died during the post-training eval stage, so `both.pt` was never written. The prompt outputs below come from `epoch_08.pt` (best epoch 8). **Appendix only: not merged into the main table and not ranked.** The CLI loader requires the vocab bundle fields, so a scratch inference bundle was derived: weights copied verbatim from `epoch_08.pt` `best_state_dict`, vocab attached from frozen `vocab_mf4.json`.

| Item | Value |
|---|---|
| Source epoch checkpoint | `runs\2026-12-03-corpus-v2\a06-tied256-copyresid-s42\checkpoints\epoch_08.pt` |
| Derived inference bundle | `runs\2026-12-06-prompt-compare\cli_rerun\_scratch\a06_epoch08_bundle.pt` |
| Parameters | 9544728 |
| Test-ID ppl / top1 / top5 / n | 89.8518 / 0.2425 / 0.4768 / 824923 |
| Test-OOD ppl / top1 / top5 / n | 99.1439 / 0.2331 / 0.4622 / 554203 |
| Best val loss | 4.2595 |

### Appendix greedy continuations (epoch_08 snapshot)

- **P1** `it is a truth universally acknowledged that`
  - top-5: it 0.1291; she 0.1010; the 0.0924; i 0.0682; a 0.0508
  - copy argmax: it (it) weight 0.4884
  - continuation: it is a very nice truth . " " i am sure i am very glad to see you , " said miss garth , with a sigh . "
- **P2** `pip was a young orphan`
  - top-5: , 0.2519; . 0.1954; ; 0.1232; ! 0.0644; of 0.0572
  - copy argmax: young (young) weight 0.4861
  - continuation: , and he was a little too much for a man to be a man to be a man to be a man to be a man to be a
- **P3** `mr. casaubon had never been a man of`
  - top-5: a 0.1079; the 0.0670; his 0.0556; age 0.0419; fortune 0.0278
  - copy argmax: a (a) weight 0.9158
  - continuation: a kind . " " i am sure i am not a man of a kind , " said mr . glascock . " i am sure i am not
- **P4** `the word was quite new to her, and she repeated it aloud:`
  - top-5: " 0.5924; she 0.0838; ' 0.0402; and 0.0391; but 0.0353
  - copy argmax: she (she) weight 0.5900
  - continuation: " i am sure i am not so sure that i am not so sure that i am not so sure that i am not so sure that i am

### Appendix sampled continuation (seed 1234, 40 tokens, 22/40 unique)

we have nothing to fear to be of the same to the family . " " the world is not a very nice sort - - very nice family - - the very good man - - - - "
