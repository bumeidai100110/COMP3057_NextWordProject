import json

d = json.load(open("results/data_inspection.json"))
print("proper_noun_types", d["data"]["proper_noun_types"], "| in vocab", d["data"]["proper_noun_in_vocab"])
print("examples:", ", ".join(d["proper_noun_examples"][:20]))
for split, r in d["baselines"].items():
    for model in ("unigram", "bigram"):
        a = r[model]
        w = a["word"]
        print(
            f"{split:9} {model:8} ALL  n={a['n']:>7,} ppl {a['perplexity']:7.2f} "
            f"t1 {a['top1']:.4f} t5 {a['top5']:.4f}"
        )
        print(
            f"{split:9} {model:8} WORD n={w['n']:>7,} ppl {w['perplexity']:7.2f} "
            f"t1 {w['top1']:.4f} t5 {w['top5']:.4f}"
        )
