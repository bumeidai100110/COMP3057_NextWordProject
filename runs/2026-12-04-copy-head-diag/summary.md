# Copy-head diagnosis: C1 vs D1 (read-only)

Split: `test_id`; low-frequency cutoff: train count <= 5; discrimination groups: 100.

## Corpus signature

- manifest sha256: `521d0fbc6f9790b00147f2227ba3852b813ff4e55d5e024fbf9d4fdc79a55b31`
- vocab size: 28181; min_freq: 4
- selected books: 21
- splits: train 3396125 / val 424514 / Test-ID 826139 / Test-OOD 554267

## C1: tied, additive hidden-state MLP copy head

- checkpoint: `runs/2026-12-03-corpus-v2/c1-tied256/checkpoints/both.pt`
- (a) main top-1 hit rate: n=821891, hit=123993, hit_rate=0.1509, random_baseline_mean_1_over_K=0.0312, mean_candidates_K=32.0000
- (a) OOV target: n=3815, hit=185, hit_rate=0.0485
- (a) low-frequency target: n=1873, hit=10, hit_rate=0.0053
- (a) target absent from context: n=3032
- (b) p_copy on target (all): mean=0.1300, p50=0.0000, p90=0.6707, n=824923
- (b) p_copy on target (in context): mean=0.1304, p50=0.0000, p90=0.6730, n=821891
- (b) copy entropy nats: mean=1.5494, p50=1.5860, p90=2.3126, n=824923
- (b) uniform entropy log K: mean=3.4657, p50=3.4657, p90=3.4657, n=821891
- (b) normalized entropy: mean=0.4470, p50=0.4576, p90=0.6673, n=824923
- (c) key-equal groups: 0/100 (tol=1e-06); key diff mean/max: 2.6567 / 5.5430; score diff mean/max: 4.3117 / 14.2878

## D1: tied, shared-embedding dot-product copy head

- checkpoint: `runs/2026-12-03-corpus-v2/c1-copy-embed/checkpoints/both.pt`
- (a) main top-1 hit rate: n=821891, hit=77606, hit_rate=0.0944, random_baseline_mean_1_over_K=0.0312, mean_candidates_K=32.0000
- (a) OOV target: n=3815, hit=11, hit_rate=0.0029
- (a) low-frequency target: n=1873, hit=16, hit_rate=0.0085
- (a) target absent from context: n=3032
- (b) p_copy on target (all): mean=0.0291, p50=0.0000, p90=0.1029, n=824923
- (b) p_copy on target (in context): mean=0.0292, p50=0.0000, p90=0.1031, n=821891
- (b) copy entropy nats: mean=3.3425, p50=3.3757, p90=3.4223, n=824923
- (b) uniform entropy log K: mean=3.4657, p50=3.4657, p90=3.4657, n=821891
- (b) normalized entropy: mean=0.9645, p50=0.9740, p90=0.9875, n=824923
- (c) key-equal groups: 100/100 (tol=1e-06); key diff mean/max: 0.0000 / 0.0000; score diff mean/max: 0.6465 / 3.0379

