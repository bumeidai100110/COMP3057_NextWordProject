"""
COMP3057 Next Word Prediction — Feasibility Test Script
Topic 6: Pride and Prejudice (Gutenberg ebook 1342)

Run:  python next_word.py
GPU:  auto-detect CUDA / MPS / CPU
"""

import sys
import os
import re
import math
import time
import urllib.request
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 0. Config
# ============================================================
CONFIG = {
    "url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    "data_path": "pg1342.txt",
    "context_len": 24,          # >= 20 as required
    "vocab_min_freq": 1,
    "embed_dim": 128,
    "hidden_dim": 256,
    "num_layers": 1,
    "dropout": 0.3,
    "batch_size": 128,
    "lr": 5e-4,
    "weight_decay": 1e-4,
    "epochs": 50,
    "patience": 3,              # early stopping
    "seed": 42,
    "gen_max_len": 40,          # words to generate
    "gen_temperature": 0.8,
    "gen_top_k": 10,
}

# Reproducibility
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

# Device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
print(f"[Device] {DEVICE}")


# ============================================================
# 1. Data: Download & Clean
# ============================================================
def download_data(url, path):
    if not os.path.exists(path):
        print(f"[Data] File not found at {path}")
        print(f"[Data] Please manually download from:")
        print(f"       {url}")
        print(f"[Data] Save it as: {path}")
        print(f"[Data] Then re-run this script.")
        sys.exit(1)
    else:
        print(f"[Data] Found existing {path}")

def clean_gutenberg_text(raw_text):
    """Remove Gutenberg header/footer, normalise whitespace."""
    # Find start marker
    start_marker = r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*"
    end_marker = r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*"

    start_match = re.search(start_marker, raw_text, re.DOTALL | re.IGNORECASE)
    end_match = re.search(end_marker, raw_text, re.DOTALL | re.IGNORECASE)

    if start_match:
        text = raw_text[start_match.end():]
    else:
        text = raw_text

    if end_match:
        text = text[:end_match.start()]

    # Normalise whitespace
    text = text.replace("\r", "")
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def tokenize(text):
    """
    Lowercase + regex tokenisation.
    Punctuation becomes separate tokens.
    Example: "Mr. Darcy said," -> ["mr", ".", "darcy", "said", ","]
    """
    text = text.lower()
    # Insert space around punctuation
    text = re.sub(r"([.,!?;:\"'()\-—])", r" \1 ", text)
    tokens = text.split()
    # Remove empty strings
    tokens = [t for t in tokens if t]
    return tokens


# ============================================================
# 2. Vocabulary
# ============================================================
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

class Vocabulary:
    def __init__(self, tokens, min_freq=2):
        counter = Counter(tokens)
        # Keep words with freq >= min_freq, sorted by frequency desc
        kept = [w for w, c in counter.most_common() if c >= min_freq]

        self.itos = [PAD_TOKEN, UNK_TOKEN] + kept
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id = 0
        self.unk_id = 1
        self.vocab_size = len(self.itos)
        print(f"[Vocab] Size = {self.vocab_size} (min_freq={min_freq})")

    def encode(self, tokens):
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids):
        return [self.itos[i] for i in ids]


# ============================================================
# 3. Dataset: Context Windows
# ============================================================
class NextWordDataset(Dataset):
    """
    Creates (context, target) pairs via sliding window.
    context: [w_{i}, ..., w_{i+context_len-1}]
    target:  w_{i+context_len}
    """
    def __init__(self, token_ids, context_len):
        self.data = token_ids
        self.context_len = context_len
        self.n_samples = len(token_ids) - context_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        context = self.data[idx : idx + self.context_len]
        target = self.data[idx + self.context_len]
        return (
            torch.tensor(context, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
        )


# ============================================================
# 4. Model: LSTM Language Model
# ============================================================
class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, context):
        # context: [batch, seq_len]
        emb = self.embed(context)            # [batch, seq, embed_dim]
        lstm_out, _ = self.lstm(emb)         # [batch, seq, hidden_dim]
        last_hidden = lstm_out[:, -1, :]     # [batch, hidden_dim]
        last_hidden = self.dropout(last_hidden)
        logits = self.fc(last_hidden)        # [batch, vocab_size]
        return logits


# ============================================================
# 5. Baselines: Smoothed Unigram & Bigram
# ============================================================
class SmoothedUnigram:
    def __init__(self, train_tokens, vocab, lam=1.0):
        self.vocab = vocab
        self.counter = Counter(train_tokens)
        self.total = len(train_tokens)
        self.V = vocab.vocab_size
        self.lam = lam

    def predict_top5(self, context):
        probs = []
        for i in range(self.V):
            w = self.vocab.itos[i]
            c = self.counter.get(w, 0)
            p = (c + self.lam) / (self.total + self.lam * self.V)
            probs.append((i, p))
        probs.sort(key=lambda x: -x[1])
        return probs[:5]

    def log_prob(self, word_id):
        w = self.vocab.itos[word_id]
        c = self.counter.get(w, 0)
        return math.log((c + self.lam) / (self.total + self.lam * self.V))


class SmoothedBigram:
    def __init__(self, train_tokens, vocab, lam=1.0):
        self.vocab = vocab
        self.lam = lam
        self.unigram_counter = Counter(train_tokens)
        self.total = len(train_tokens)
        self.V = vocab.vocab_size
        # Build bigram counts
        self.bigram_counter = Counter()
        for i in range(len(train_tokens) - 1):
            self.bigram_counter[(train_tokens[i], train_tokens[i+1])] += 1

    def predict_top5(self, context):
        prev_word = context[-1] if context else self.vocab.unk_id
        probs = []
        for i in range(self.V):
            c_bi = self.bigram_counter.get((prev_word, i), 0)
            c_uni = self.unigram_counter.get(self.vocab.itos[prev_word], 0)
            p = (c_bi + self.lam) / (c_uni + self.lam * self.V)
            probs.append((i, p))
        probs.sort(key=lambda x: -x[1])
        return probs[:5]

    def log_prob(self, prev_word_id, word_id):
        c_bi = self.bigram_counter.get((prev_word_id, word_id), 0)
        c_uni = self.unigram_counter.get(self.vocab.itos[prev_word_id], 0)
        return math.log((c_bi + self.lam) / (c_uni + self.lam * self.V))


# ============================================================
# 6. Training
# ============================================================
def train_model(model, train_loader, val_loader, config):
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    train_losses, val_losses = [], []

    for epoch in range(1, config["epochs"] + 1):
        # --- Train ---
        model.train()
        total_loss = 0
        n_batches = 0
        t0 = time.time()

        for context, target in train_loader:
            context, target = context.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            logits = model(context)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_train_loss = total_loss / n_batches
        train_losses.append(avg_train_loss)

        # --- Validate ---
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for context, target in val_loader:
                context, target = context.to(DEVICE), target.to(DEVICE)
                logits = model(context)
                loss = criterion(logits, target)
                val_loss += loss.item()
                n_val += 1

        avg_val_loss = val_loss / n_val
        val_losses.append(avg_val_loss)
        val_ppl = math.exp(avg_val_loss)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:2d}/{config['epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val PPL: {val_ppl:.2f} | "
              f"{elapsed:.1f}s")

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print(f"  [Early stopping] No improvement for {config['patience']} epochs.")
                break

    # Restore best
    if best_state:
        model.load_state_dict(best_state)

    return model, train_losses, val_losses


# ============================================================
# 7. Evaluation
# ============================================================
def evaluate_model(model, test_loader, vocab):
    """Returns perplexity, top-1 acc, top-5 acc."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0
    n_samples = 0
    top1_correct = 0
    top5_correct = 0

    with torch.no_grad():
        for context, target in test_loader:
            context, target = context.to(DEVICE), target.to(DEVICE)
            logits = model(context)  # [batch, vocab_size]

            # Loss
            loss = criterion(logits, target)
            total_loss += loss.item() * context.size(0)
            n_samples += context.size(0)

            # Top-1
            pred1 = logits.argmax(dim=1)
            top1_correct += (pred1 == target).sum().item()

            # Top-5
            top5 = logits.topk(5, dim=1).indices  # [batch, 5]
            for i in range(target.size(0)):
                if target[i].item() in top5[i].tolist():
                    top5_correct += 1

    avg_loss = total_loss / n_samples
    ppl = math.exp(avg_loss)
    top1_acc = top1_correct / n_samples
    top5_acc = top5_correct / n_samples

    return {"perplexity": ppl, "top1": top1_acc, "top5": top5_acc}


def evaluate_unigram(model, test_ids, vocab):
    """Evaluate smoothed unigram on test set."""
    context_len = CONFIG["context_len"]
    total_log_prob = 0
    n_samples = 0
    top1_correct = 0
    top5_correct = 0

    for i in range(len(test_ids) - context_len):
        context = test_ids[i : i + context_len]
        target = test_ids[i + context_len]

        top5 = model.predict_top5(context)
        total_log_prob += model.log_prob(target)
        n_samples += 1

        if top5[0][0] == target:
            top1_correct += 1
        if target in [t[0] for t in top5]:
            top5_correct += 1

    avg_loss = -total_log_prob / n_samples
    ppl = math.exp(avg_loss)
    return {
        "perplexity": ppl,
        "top1": top1_correct / n_samples,
        "top5": top5_correct / n_samples,
    }


def evaluate_bigram(model, test_ids, vocab):
    """Evaluate smoothed bigram on test set."""
    context_len = CONFIG["context_len"]
    total_log_prob = 0
    n_samples = 0
    top1_correct = 0
    top5_correct = 0

    for i in range(len(test_ids) - context_len):
        context = test_ids[i : i + context_len]
        target = test_ids[i + context_len]

        top5 = model.predict_top5(context)
        prev_word = context[-1]
        total_log_prob += model.log_prob(prev_word, target)
        n_samples += 1

        if top5[0][0] == target:
            top1_correct += 1
        if target in [t[0] for t in top5]:
            top5_correct += 1

    avg_loss = -total_log_prob / n_samples
    ppl = math.exp(avg_loss)
    return {
        "perplexity": ppl,
        "top1": top1_correct / n_samples,
        "top5": top5_correct / n_samples,
    }


# ============================================================
# 8. Text Generation
# ============================================================
def generate_text(model, vocab, prompt_tokens, max_len=40, temperature=0.8, top_k=10):
    """Autoregressive generation from a prompt."""
    model.eval()
    context_len = CONFIG["context_len"]

    # Encode prompt
    ids = vocab.encode(prompt_tokens)

    # Pad or truncate to context_len
    if len(ids) < context_len:
        ids = [vocab.pad_id] * (context_len - len(ids)) + ids
    else:
        ids = ids[-context_len:]

    generated = list(ids)

    with torch.no_grad():
        for _ in range(max_len):
            context_tensor = torch.tensor([ids], dtype=torch.long).to(DEVICE)
            logits = model(context_tensor)  # [1, vocab_size]
            logits = logits / temperature

            # Top-k sampling
            if top_k > 0:
                top_k_vals, top_k_idx = logits.topk(top_k, dim=1)
                probs = torch.softmax(top_k_vals, dim=1)
                sampled_idx = torch.multinomial(probs, num_samples=1)
                next_id = top_k_idx.gather(1, sampled_idx).item()
            else:
                probs = torch.softmax(logits, dim=1)
                next_id = torch.multinomial(probs, num_samples=1).item()

            ids.append(next_id)
            ids = ids[-context_len:]  # slide window
            generated.append(next_id)

    # Decode (skip padding)
    result = [vocab.itos[i] for i in generated if i != vocab.pad_id]
    return result


# ============================================================
# 9. Main Pipeline
# ============================================================
def main():
    print("=" * 60)
    print("  Next Word Prediction — Feasibility Test")
    print("  Pride and Prejudice (Gutenberg #1342)")
    print("=" * 60)

    # --- Step 1: Download ---
    download_data(CONFIG["url"], CONFIG["data_path"])

    with open(CONFIG["data_path"], "r", encoding="utf-8") as f:
        raw_text = f.read()
    print(f"[Data] Raw text length: {len(raw_text)} chars")

    # --- Step 2: Clean ---
    clean_text = clean_gutenberg_text(raw_text)
    print(f"[Data] Cleaned text length: {len(clean_text)} chars")

    # --- Step 3: Tokenize ---
    tokens = tokenize(clean_text)
    print(f"[Data] Total tokens: {len(tokens)}")

    # --- Step 4: Split (contiguous) ---
    n = len(tokens)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train_tokens = tokens[:train_end]
    val_tokens = tokens[train_end:val_end]
    test_tokens = tokens[val_end:]

    print(f"[Split] Train: {len(train_tokens)} | Val: {len(val_tokens)} | Test: {len(test_tokens)}")

    # --- Step 5: Build Vocab (from train only) ---
    vocab = Vocabulary(train_tokens, min_freq=CONFIG["vocab_min_freq"])

    train_ids = vocab.encode(train_tokens)
    val_ids = vocab.encode(val_tokens)
    test_ids = vocab.encode(test_tokens)

    # Count OOV in test
    test_oov = sum(1 for t in test_tokens if t not in vocab.stoi)
    print(f"[Vocab] OOV in test: {test_oov}/{len(test_tokens)} ({100*test_oov/len(test_tokens):.1f}%)")

    # --- Step 6: Datasets ---
    train_ds = NextWordDataset(train_ids, CONFIG["context_len"])
    val_ds = NextWordDataset(val_ids, CONFIG["context_len"])
    test_ds = NextWordDataset(test_ids, CONFIG["context_len"])

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False)

    print(f"[Dataset] Train samples: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # --- Step 7: Train LSTM ---
    print("\n" + "=" * 60)
    print("  Training LSTM Language Model")
    print("=" * 60)

    model = LSTMLanguageModel(
        vocab_size=vocab.vocab_size,
        embed_dim=CONFIG["embed_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Parameters: {n_params:,}")

    model, train_losses, val_losses = train_model(model, train_loader, val_loader, CONFIG)

    # --- Step 8: Evaluate ---
    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)

    # LSTM
    lstm_results = evaluate_model(model, test_loader, vocab)

    # Unigram baseline
    print("[Eval] Computing unigram baseline...")
    unigram_model = SmoothedUnigram(train_tokens, vocab, lam=0.1)
    unigram_results = evaluate_unigram(unigram_model, test_ids, vocab)

    # Bigram baseline
    print("[Eval] Computing bigram baseline...")
    bigram_model = SmoothedBigram(train_ids, vocab, lam=0.1)
    bigram_results = evaluate_bigram(bigram_model, test_ids, vocab)

    # Print comparison table
    print(f"\n{'Model':<25} {'Perplexity':>12} {'Top-1 Acc':>10} {'Top-5 Acc':>10}")
    print("-" * 60)
    print(f"{'Smoothed Unigram':<25} {unigram_results['perplexity']:>12.2f} "
          f"{unigram_results['top1']:>10.4f} {unigram_results['top5']:>10.4f}")
    print(f"{'Smoothed Bigram':<25} {bigram_results['perplexity']:>12.2f} "
          f"{bigram_results['top1']:>10.4f} {bigram_results['top5']:>10.4f}")
    print(f"{'LSTM (basic)':<25} {lstm_results['perplexity']:>12.2f} "
          f"{lstm_results['top1']:>10.4f} {lstm_results['top5']:>10.4f}")

    # --- Step 9: Text Generation ---
    print("\n" + "=" * 60)
    print("  Text Generation")
    print("=" * 60)

    prompts = [
        "it is a truth universally acknowledged that",
        "mr darcy looked at elizabeth with",
    ]

    for prompt in prompts:
        prompt_tokens = tokenize(prompt)
        generated = generate_text(
            model, vocab, prompt_tokens,
            max_len=CONFIG["gen_max_len"],
            temperature=CONFIG["gen_temperature"],
            top_k=CONFIG["gen_top_k"],
        )
        # Format output
        gen_text = " ".join(generated)
        print(f"\n[Prompt] {prompt}")
        print(f"[Generated] {gen_text}")

    # --- Step 10: Save model ---
    save_path = "lstm_next_word.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_itos": vocab.itos,
        "vocab_stoi": vocab.stoi,
        "config": CONFIG,
    }, save_path)
    print(f"\n[Save] Model saved to {save_path}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("  Feasibility Summary")
    print("=" * 60)
    print(f"  LSTM Top-1: {lstm_results['top1']:.4f}  vs  Bigram Top-1: {bigram_results['top1']:.4f}")
    print(f"  LSTM Top-5: {lstm_results['top5']:.4f}  vs  Bigram Top-5: {bigram_results['top5']:.4f}")
    print(f"  LSTM PPL:   {lstm_results['perplexity']:.2f}  vs  Bigram PPL:   {bigram_results['perplexity']:.2f}")

    improvement = (lstm_results['top1'] - bigram_results['top1']) / bigram_results['top1'] * 100 if bigram_results['top1'] > 0 else 0
    print(f"\n  LSTM improvement over bigram (Top-1): {improvement:+.1f}%")

    if lstm_results['top1'] > bigram_results['top1']:
        print("  ✓ LSTM outperforms baselines — project is feasible!")
    else:
        print("  ⚠ LSTM did not outperform baselines — check training.")


if __name__ == "__main__":
    main()
