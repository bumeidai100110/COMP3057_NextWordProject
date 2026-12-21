"""Unit tests for Phase 2b upgrades: cosine LR, open-vocab Pointer-Copy, and disk cleanup."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
TOOLS_DIR = CODE_DIR / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cleanup_disk  # noqa: E402
from nwlm.config import Config, validate_config  # noqa: E402
from nwlm.data import NextWordDataset, Segment, UNK_ID, Vocabulary  # noqa: E402
from nwlm.evaluation import evaluate_copy_oov  # noqa: E402
from nwlm.generation import generate_text, predict_aux  # noqa: E402
from nwlm.models import build_model, compute_open_vocab_copy_loss  # noqa: E402
from nwlm.training import _build_optimizer, _build_scheduler  # noqa: E402


def test_default_config_backwards_compatible() -> None:
    cfg = Config(use_attention=True, use_copy=True)
    assert cfg.lr_scheduler == "none"
    assert cfg.open_vocab_copy is False
    assert validate_config(cfg) == []

    bad = Config(use_attention=False, use_copy=False, open_vocab_copy=True)
    errs = validate_config(bad)
    assert any("open_vocab_copy" in e for e in errs)


def test_cosine_lr_scheduler_warmup_and_decay_and_resume() -> None:
    cfg = Config(
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        epochs=4,
        lr=1e-3,
        min_lr=1e-4,
        lr_scheduler="cosine",
        warmup_epochs=1,
    )
    model = build_model(32, cfg)
    opt = _build_optimizer(model, cfg)
    sched = _build_scheduler(opt, cfg, steps_per_epoch=4)
    assert sched is not None

    lrs = []
    for _ in range(16):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    assert lrs[0] < lrs[2]
    assert max(lrs) <= 1e-3 + 1e-9
    assert lrs[-1] <= 1.5e-4
    assert lrs[-1] >= 1e-4 - 1e-9

    saved = sched.state_dict()
    sched2 = _build_scheduler(_build_optimizer(model, cfg), cfg, steps_per_epoch=4)
    assert sched2 is not None
    sched2.load_state_dict(saved)
    assert sched2.last_epoch == sched.last_epoch


def test_open_vocab_dataset_oov_match_mask() -> None:
    vocab = Vocabulary.from_itos(["<pad>", "<unk>", "mr", "was", "a", "man", "said"])
    raw = ["mr", "casaubon", "was", "a", "man", "said", "casaubon"]
    seg = Segment(book_id=145, title="Middlemarch", raw=raw, ids=vocab.encode(raw))
    ds = NextWordDataset([seg], context_len=6, return_raw=False, open_vocab_copy=True)
    assert len(ds) == 1
    ctx, tgt, mask = ds[0]
    assert int(tgt.item()) == UNK_ID
    assert mask.dtype == torch.bool
    assert mask.tolist() == [False, True, False, False, False, False]


def test_open_vocab_copy_loss_gradients_and_no_nan() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 6, 12
    log_probs = torch.log_softmax(torch.randn(B, V, requires_grad=True), dim=-1)
    target = torch.tensor([UNK_ID, 5], dtype=torch.long)
    p_gen = torch.tensor([[0.8], [0.8]], dtype=torch.float32, requires_grad=True)
    attn_logits = torch.zeros(B, T, requires_grad=True)
    copy_attn = torch.softmax(attn_logits, dim=-1)
    oov_match = torch.tensor(
        [[False, True, False, False, False, False], [False, False, False, False, False, False]]
    )

    loss = compute_open_vocab_copy_loss(
        log_probs, target, p_gen, copy_attn, oov_match, oov_weight=1.0
    )
    assert torch.isfinite(loss)
    loss.backward()

    assert p_gen.grad[0, 0].item() > 0.0
    assert attn_logits.grad[0, 1].item() < 0.0
    assert attn_logits.grad[0, 4].item() > 0.0

    no_match = torch.zeros_like(oov_match)
    loss_plain = compute_open_vocab_copy_loss(
        log_probs.detach(), target, p_gen.detach(), copy_attn.detach(), no_match
    )
    assert torch.isfinite(loss_plain)


def test_open_vocab_generation_emits_oov_name() -> None:
    vocab = Vocabulary.from_itos(["<pad>", "<unk>", "mr", "had", "never", "been", "a", "man", "of"])
    cfg = Config(
        context_len=8,
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        use_attention=False,
        use_copy=True,
        tie_weights=True,
    )

    class _StubCopyModel(torch.nn.Module):
        def forward_with_aux(self, context: torch.Tensor):
            B, T = context.shape
            p_vocab = torch.full((B, vocab.vocab_size), 1.0 / vocab.vocab_size)
            copy_attn = torch.zeros(B, T)
            copy_attn[:, 1] = 1.0
            p_gen = torch.full((B, 1), 0.05)
            p_copy = torch.zeros_like(p_vocab)
            p_copy.scatter_add_(1, context, copy_attn)
            p_next = p_gen * p_vocab + (1.0 - p_gen) * p_copy
            return torch.log(p_next.clamp_min(1e-12)), {
                "p_vocab": p_vocab,
                "p_generate": p_gen,
                "copy_attention": copy_attn,
            }

    model = _StubCopyModel()
    prompt = "mr casaubon had never been a man of"
    closed = predict_aux(model, vocab, prompt, cfg, torch.device("cpu"), open_vocab=False)
    opened = predict_aux(model, vocab, prompt, cfg, torch.device("cpu"), open_vocab=True)

    assert all(item["word"] != "casaubon" for item in closed["top5"])
    assert opened["top5"][0]["word"] == "casaubon"
    assert opened["top5"][0]["probability"] > 0.9

    gen = generate_text(
        model, vocab, prompt, cfg, torch.device("cpu"), max_len=3, temperature=0.0, open_vocab=True
    )
    assert "casaubon" in gen["continuation"]


def test_cleanup_disk_protects_final_bundles_and_a06() -> None:
    inter = cleanup_disk.find_intermediate_epochs()
    for p in inter:
        assert p.name.startswith("epoch_")
        assert not p.as_posix().endswith("a06-tied256-copyresid-s42/checkpoints/epoch_08.pt")
        assert p.name not in cleanup_disk.FINAL_BUNDLES

    arch = cleanup_disk.find_archive_binaries()
    for p in arch:
        if p.suffix == ".pt":
            assert p.name.startswith("epoch_")
        else:
            assert p.suffix == ".arpa"


def test_evaluate_copy_oov_handles_lemma_eight_tuple_batch() -> None:
    vocab = Vocabulary.from_itos(["<pad>", "<unk>", "mr", "had", "never", "been", "a", "man", "of"])

    class _StubCopyEvalModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.copy_head = torch.nn.Identity()

        def forward_with_aux(self, context: torch.Tensor):
            b, t = context.shape
            p_vocab = torch.full((b, vocab.vocab_size), 1.0 / vocab.vocab_size)
            copy_attn = torch.zeros(b, t)
            copy_attn[:, 1] = 1.0
            p_gen = torch.full((b, 1), 0.05)
            p_copy = torch.zeros_like(p_vocab)
            p_copy.scatter_add_(1, context, copy_attn)
            p_next = p_gen * p_vocab + (1.0 - p_gen) * p_copy
            return torch.log(p_next.clamp_min(1e-12)), {
                "p_vocab": p_vocab,
                "p_generate": p_gen,
                "copy_attention": copy_attn,
            }

    context = torch.tensor([[2, UNK_ID, 3, 4, 5, 6]], dtype=torch.long)
    target = torch.tensor([UNK_ID], dtype=torch.long)
    target_raw = ("casaubon",)
    context_raw = ("mr casaubon had never been a",)
    book_ids = torch.tensor([145], dtype=torch.long)
    lemma_target = torch.tensor([UNK_ID], dtype=torch.long)
    lemma_mask = torch.tensor([0], dtype=torch.long)
    lemma_fallback = torch.tensor([1], dtype=torch.long)
    eight_tuple_loader = [
        (context, target, target_raw, context_raw, book_ids, lemma_target, lemma_mask, lemma_fallback)
    ]

    result = evaluate_copy_oov(_StubCopyEvalModel(), eight_tuple_loader, vocab, torch.device("cpu"))
    assert result["n"] == 1
    assert result["top1"] == 1.0
    assert result["perplexity"] < 1.2


def test_beam_search_beats_greedy_on_two_step_lookahead() -> None:
    # Step 1: w1=0.60, w2=0.40; Step 2: after w1 best=0.05 (0.030 total),
    # after w2 -> w3=0.90 (0.360 total). Greedy picks w1; beam picks w2 w3.
    vocab = Vocabulary.from_itos(["<pad>", "<unk>", "the", "w1", "w2", "w3", "other"])
    cfg = Config(context_len=4, embed_dim=8, hidden_dim=8, num_layers=1)

    class _LookaheadStub(torch.nn.Module):
        def forward_with_aux(self, context: torch.Tensor):
            last_id = int(context[0, -1].item())
            probs = torch.full((1, vocab.vocab_size), 1e-4)
            if last_id == vocab.stoi["the"]:
                probs[0, vocab.stoi["w1"]] = 0.60
                probs[0, vocab.stoi["w2"]] = 0.40
            elif last_id == vocab.stoi["w1"]:
                # Flat uncertainty: every word gets equal probability (~0.20 < 0.90)
                probs[0, 2:] = 0.20
            elif last_id == vocab.stoi["w2"]:
                probs[0, vocab.stoi["w3"]] = 0.90
            probs = probs / probs.sum(dim=1, keepdim=True)
            return torch.log(probs), {}

    model = _LookaheadStub()
    greedy = generate_text(
        model, vocab, "the", cfg, torch.device("cpu"),
        max_len=2, temperature=0.0, beam_width=1,
    )
    beam = generate_text(
        model, vocab, "the", cfg, torch.device("cpu"),
        max_len=2, beam_width=3, length_penalty=0.7, no_repeat_ngram_size=0,
    )
    assert greedy["continuation"][0] == "w1"
    assert beam["continuation"] == ["w2", "w3"]


def test_beam_search_open_vocab_and_no_repeat_ngram() -> None:
    vocab = Vocabulary.from_itos(["<pad>", "<unk>", "mr", "spoke", "to", "his", "friend"])
    cfg = Config(
        context_len=8, embed_dim=8, hidden_dim=8, num_layers=1,
        use_attention=False, use_copy=True, tie_weights=True,
    )

    class _LoopingCopyStub(torch.nn.Module):
        def forward_with_aux(self, context: torch.Tensor):
            b, t = context.shape
            p_vocab = torch.zeros(b, vocab.vocab_size)
            p_vocab[:, vocab.stoi["spoke"]] = 0.45
            p_vocab[:, vocab.stoi["to"]] = 0.35
            p_vocab[:, vocab.stoi["his"]] = 0.15
            p_vocab[:, vocab.stoi["friend"]] = 0.05
            copy_attn = torch.zeros(b, t)
            copy_attn[:, 1] = 1.0  # points to "casaubon" when at slot 1
            p_gen = torch.full((b, 1), 0.1)
            p_copy = torch.zeros_like(p_vocab)
            p_copy.scatter_add_(1, context, copy_attn)
            p_next = p_gen * p_vocab + (1.0 - p_gen) * p_copy
            return torch.log(p_next.clamp_min(1e-12)), {
                "p_vocab": p_vocab, "p_generate": p_gen, "copy_attention": copy_attn,
            }

    out = generate_text(
        _LoopingCopyStub(), vocab, "mr casaubon spoke to", cfg, torch.device("cpu"),
        max_len=5, open_vocab=True, beam_width=3, no_repeat_ngram_size=2,
    )
    assert "casaubon" in out["continuation"]
    # With no_repeat_ngram_size=2, no bigram repeats inside prompt+continuation
    seq = out["prompt_tokens"] + out["continuation"]
    bigrams = [tuple(seq[i : i + 2]) for i in range(len(seq) - 1)]
    assert len(bigrams) == len(set(bigrams))
