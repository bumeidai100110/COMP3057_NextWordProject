> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# B3 and B4: corpus discovery and the piece-level model

This note records the two batches that the model-improvement plan left open after
B1 returned a negative result. It is written against `42ab471` and reports only
what was measured.

## 1. B4: a self-written BPE, and why it loses

The plan asked for a subword model: merges learnt in pure Python, a word end
marker, a whole word's probability taken as the product of its pieces, and a
word-target perplexity reported next to the window's real word coverage. All of
that is now in `code/nwlm/bpe.py`, `code/nwlm/bpe_data.py` and
`code/bpe_train.py`, and the training recipe is untouched: same LSTM, same
attention readout, same optimiser, same 30-epoch budget with patience 4, same
seed 42, same 0.8/0.1/0.1 book split.

Two inventories were trained, because the first one exposed a problem worth
separating from the mechanism itself.

| Arm | Vocabulary | Merges | Train expansion | Words per 32-piece window | Test-ID word ppl | Test-OOD word ppl | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPE 16k | 16,000 | 15,939 | 1.0176 | 28.0 | 182.1309 | 448.8869 | 7,674,368 |
| BPE 3k | see section 2 | - | - | - | - | - | - |
| word-level `attn` (reference) | 10,624 | n/a | 1.0000 | 32.0 | 125.0361 | 138.6625 | 5,604,608 |

The 16k arm is the plan's headline configuration and it is a clear loss: +45.6%
on Test-ID and +223.7% on Test-OOD, against a vocabulary that never reached its
target. There were only 20,486 word types in the training split, so 16,000 pieces
buy almost no sharing - the expansion ratio is 1.0176, i.e. the average word is
still one piece - while the output layer grows from 10,624 rows to 16,000 and the
parameter count grows by 37%. Rare words that used to collapse into one `<unk>`
symbol now occupy their own rows that appear once or twice in 983k tokens, so
those rows are effectively untrained and the model pays for them twice: once in
capacity and once in probability mass spread over rows it cannot estimate.

That reading is why the 3k arm exists. Reducing the inventory is the only way to
force the sharing that makes a subword model worth its extra steps, and the
expansion ratio tells you whether it worked before you look at perplexity.

Word-level perplexity here is the sum of the piece log-probabilities belonging to
each word occurrence, counted over non-punctuation word targets only (102,176 of
them on Test-ID, the same target set used everywhere else in this repository),
and it is reported alongside the piece-level number so the two do not get
confused. Because the piece vocabulary differs from the word vocabulary, the
comparison is between two different output spaces and is stated as such; the
share of the loss that is attributable to the tokenisation change cannot be
separated from the share that is attributable to the smaller effective training
signal per step.

Coverage is now complete rather than partial: every word type in the training
split is representable, `word_type_coverage` is 1.0000, and the unknown piece
rate on Test-ID is 0.0001. That is the one thing BPE delivers as designed - the
word-level model still carries 1.6533% OOV on Test-ID and 4.5233% on Test-OOD -
and it is not enough to pay for the 45% perplexity regression on the same split.

The trade the plan asked to be reported is real and it is small: a 32-piece
window covers 28 words at 16k (18 at 3k), not 32. Every window therefore sees
less context than the word-level model it replaces, and the loss above is
measured against a model that gets the full 32.

## 2. B4 second arm and the reading

The 3k arm is the one that actually subdivides: expansion 1.2040 on training
instead of 1.0176, so a 32-piece window covers 18 words rather than 28. It also
uses a quarter of the parameters of the 16k arm (2,669,368 against 7,674,368),
because the output layer is the smaller side of the cost.

| Arm | Vocabulary | Train expansion | Best val word ppl | Test-ID word ppl | Test-OOD word ppl | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| BPE 16k | 16,000 | 1.0176 | 185.78 at epoch 12 | 182.1309 | 448.8869 | 7,674,368 |
| BPE 3k | 3,000 | 1.2040 | 172.84 at epoch 20 | 168.9719 | 361.8669 | 2,669,368 |
| word-level `attn` | 10,624 | 1.0000 | 124.75 at epoch 11 | 125.0361 | 138.6625 | 5,604,608 |

Both arms stopped early: the 16k at epoch 16 with best epoch 12, the 3k at epoch
26 with best epoch 22. The 3k arm is the better subword model by 13.2 points of
Test-ID perplexity and by 87 points out of domain, and it is still 35.1% behind a
word-level model that it feeds 1.2 times as many steps. Reducing the inventory
buys back 6.2 of the 45.6 points the 16k arm lost, and buys back the parameter
count outright; it does not buy back the perplexity.

Both arms reduce the unknown rate to 0.0001 on Test-ID and 0.0000 out of domain,
against 1.6533% and 4.5233% word-level OOV. That improvement is real and it is
visible where it should be - the piece-level loss on unseen books is 5.8913 nats
per word rather than 6.1068 at 16k - but the whole per-word bill is still 35% to
46% higher than the word-level model's 4.8293 nats. The mechanism is not paying
for itself on this corpus.
## 3. B3: which books, and why those

The plan's constraint was same-era, same-register English prose from the
Gutenberg family, with the existing ten books excluded and no single author
dominating. The main site refused every request (HTTP 503 on
`www.gutenberg.org` for the catalogue and for individual files, with and without
a browser user agent), and `gutendex.com` timed out. The mirror
`gutenberg.pglaf.org` serves the same files: `pg161.txt` from it is byte-identical
to the `Sense and Sensibility` already in `data/books`, same size, same START
marker. Everything below came from that mirror.

Selection is by canonical title, resolved against `GUTINDEX.ALL` (the November
2026 index, 9.5 MB, 234,931 lines, 69,502 listing rows). A first attempt that
selected by surname was discarded: it returned translations (`Ylpeys ja
ennakkoluulo`), volume fragments (`Alice, or the Mysteries, Book 9`) and
non-fiction (`South Australia and Western Australia`) under the right author
names. Matching a known English title to an index row is deterministic, and the
id always comes from the index rather than from recall, so a wrong title simply
finds nothing instead of finding the wrong book.

Result: 57 canonical novels resolved, 56 fetched and verified, 1 unavailable. The
one loss is `The Absentee` (id 1473), which the mirror answers with HTTP 404.

Verification is per file and against the file's own header, not against the
manifest: `Language: English`, both START and END markers present, and the stated
Title and Author matching the row that asked for it. A file that fails any of the
three is marked rejected rather than silently kept.

| Measure | Value |
|---|---:|
| Candidates resolved from the index | 57 |
| Fetched and verified | 56 |
| Rejected by the header checks | 0 |
| Unavailable at source | 1 |
| Tokens across the verified set | 12,251,329 |
| Mean tokens per book | 218,774 |
| Punctuation share, range | 0.1532 to 0.1897 |
| Non-ASCII share, verified sample | 0.0000 |

The punctuation share matters because the existing corpus sits at 16.70% on
Test-ID targets; a candidate set that drifted far from that would change the
headline number for a reason unrelated to the model.

Forty books are selected for the corpus addition, round robin across 19 authors
with a cap of 4 books per author, totalling 8,891,179 tokens. The plan estimated
about 5M tokens for 40 books; these novels average 218,774 tokens rather than the
125,000 the estimate implies, so the addition is about 1.8x the planned size while
keeping the planned book count and the per-author cap. Both numbers are recorded
so the difference is visible rather than absorbed.

Not done, and deliberately so: the corpus is not yet wired into training. B3
phase 2 needs the frozen frequency-ranked vocabulary, the frequency-bucket redefinition, and the leave-one-book-out evaluation the plan specifies, and those
are a separate landing with their own acceptance run. What exists now is the
data, its provenance (`data/candidates/manifest.csv`: url, bytes, sha256,
language, token count per book) and the selection (`data/candidates/selection.json`).

## 4. What this changes in the plan

B4 is answered: the piece-level model does not ship, in either inventory. The
rollback clause in the plan is written for a case where the expansion ratio
exceeds 1.6 and the gain is under 1%; here the expansion ratio is fine and the
loss is 45%, which is a stronger reason to roll back than the clause anticipated.

B3 is unblocked but not complete. The blocking question it was meant to answer -
whether more of the same kind of text helps - still needs a training run on the
expanded corpus, and that run has to use the LOBO split, because Test-ID is built
from books that are already in training and adding more books of the same kind
can only flatter it.
