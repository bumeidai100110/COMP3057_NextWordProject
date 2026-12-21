> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# Next Word Prediction with Dual-View Attention and Pointer-Copy Decoding

## 1. Research question and target

Given 24 preceding words from a public-domain novel, can a neural language model predict the next word, return the five most likely words with probabilities, and generalise to a novel it has never seen? The system outputs a probability distribution over the vocabulary and a ranked list of next-word candidates.

## 2. Data and pilot check

Training uses eight Project Gutenberg novels: Austen (#1342, #161, #158, #141, #121), Brontë sisters (#1260, #768) and Eliot (#550). Persuasion (#105, same author) and Great Expectations (#1400, unseen author) are held out. All were downloaded on 25 October 2026 from https://www.gutenberg.org/ebooks/<id> (text: https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt); headers and licence footers are removed. Each training book is split contiguously 80/10/10 into train/validation/Test-ID; the held-out books form Test-OOD. The pilot file (pg1342.txt) confirmed clean UTF-8 prose and non-trivial OOV; the full corpus has 983,219 training tokens, 122,906 Test-ID tokens, 325,186 Test-OOD tokens and a 10,624-type vocabulary (min_freq=3). OOV is 1.65% on Test-ID and 4.52% on Test-OOD. A smoothed bigram baseline reaches 15.8%/16.5% top-1 and 35.2%/36.3% top-5 on Test-ID/Test-OOD. I expect the LSTM to reach validation perplexity below 150 and top-5 above 40%, beating the bigram baseline.

## 3. Basic functionality and neural model

The basic system implements all four required functions: (1) cleaning, contiguous per-book splitting, training-only vocabulary, explicit <unk>, and 24-word sliding windows; (2) training a next-word model and returning the five highest-scoring words with probabilities for any prompt; (3) generating at least 30 words by feeding predictions back, with two prompts and fixed sampling settings; (4) comparison with smoothed unigram and bigram on test perplexity, top-1 and top-5. I use a 2-layer LSTM with 128-dimensional embeddings, 256 hidden units and dropout 0.3, trained with AdamW, early stopping and gradient clipping.

## 4. Two custom innovation modules

**Module 1: Dual-View Gated Attention Readout.** Problem: the final LSTM state must compress all 24 words into one vector, blurring evidence from earlier character names and events. Input: token embeddings E, final-layer LSTM states H and final state h_T. Output: a fused readout and next-word distribution. Integration: two multi-head attention views use h_T as the query—lexical heads attend over E, contextual heads over H. A learned vector gate fuses the two context vectors; the result is added to h_T, layer-normalised, and passed to the output layer. Evaluation: basic vs +M1 on perplexity, top-1 and top-5; context-length ablation (8/16/24/40); an early-mention subset; token-only vs context-only vs both; attention diagnostics and cost. Citations: Bahdanau et al. (2015); Vaswani et al. (2017).

**Module 2: Pointer-Copy Output Head.** Problem: a fixed vocabulary cannot predict names or rare words unseen in training, and generated text often replaces a character name with a frequent word. Input: 24 context ids, LSTM states H and final state h_T. Output: a next-word distribution combining vocabulary generation with copying from the context, plus interpretable copy weights. Integration: context attention produces α_t; p_copy sums α_t for positions whose token is w; a gate p_gen mixes them: p = p_gen·p_vocab + (1−p_gen)·p_copy. The head adds a copy distribution after the final linear layer and can be disabled. Evaluation: basic vs +M2; rare-word and proper-noun subsets; an OOV-copy subset where the target is in the context but not the vocabulary (extended-vocabulary evaluation); p_gen and attention diagnostics; generation repetition and distinct-n; cost. Citations: Vinyals et al. (2015); See et al. (2017).

## 5. Baseline and evaluation

The baselines are smoothed unigram and interpolated bigram models, distinct from the basic system. Test-ID and Test-OOD are held out and never used for training or tuning. I report perplexity, top-1 and top-5 overall and on rare-word, proper-noun, OOV-context and OOV-copy subsets, plus generation repetition, distinct-n and repetition/incoherence analysis. Controlled comparisons are basic, basic+M1, basic+M2, and basic+both on the same test sets.

## 6. AI use and evidence of your work

I used AI assistance for proposal structuring, module descriptions and code/documentation drafting; I will review, run and verify all code and reported results and take full responsibility.
