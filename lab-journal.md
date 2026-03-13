# Lab Journal — autoresearch/mar12b

## Context

Fresh experiment run on RTX 5090 Laptop (24GB VRAM, Blackwell sm_120). Starting from the best config found in the mar12 run:
- DEPTH=4, ASPECT_RATIO=128 (512 dim), 33.5M params
- DEVICE_BATCH_SIZE=64, TOTAL_BATCH_SIZE=2^17
- FlexAttention (FA3 doesn't work on Blackwell)
- MATRIX_LR=0.06, EMBEDDING_LR=1.0, UNEMBEDDING_LR=0.008
- Previous best val_bpb: 1.1001

Key findings from mar12: LR tuning + model width > architectural novelty on a 5-min budget. More optimizer steps matters more than larger models on this hardware.

---

## Experiments

### Experiment 1: Baseline

**Hypothesis**: Establish the starting point with the current tuned config. Expect val_bpb ~1.10 based on previous run.

**Result**: val_bpb=1.1084, peak_vram=12,473 MB, ~33.5M params

**Interpretation**: Slightly worse than mar12's best (1.1001) — likely run-to-run variance from random seed + data shuffling. This is our reference point: 1.1084.

**Next idea**: Begin Phase 1 ablations. Start by removing value embeddings (VE) — they add significant params and compute.

---

### Experiment 2: Ablation — Remove Value Embeddings

**Hypothesis**: Value embeddings (ResFormer-style VE with learned gating) add significant parameters. Removing them should hurt quality but will tell us how much they contribute. If the damage is small, we can reallocate those params elsewhere.

**Result**: val_bpb=1.1200 (+0.0116 vs baseline), peak_vram=12,167 MB. Discarded.

**Interpretation**: VE contributes ~0.012 bpb — moderate but not negligible. Removing it saves ~300MB VRAM and some params. VE is worth keeping but isn't the most critical component.

**Next idea**: Ablate x0 residual stream (x0_lambdas mixing initial embeddings back in).

---

### Experiment 3: Ablation — Remove x0 Residual Stream

**Hypothesis**: The x0 residual (mixing initial embeddings back in at each layer) is a form of skip connection to the input. With only 4 layers, this might not matter much since the residual stream doesn't degrade as fast in shallow models. Removing it should tell us if it's helping or just adding noise.

**Result**: val_bpb=1.1161 (+0.0077 vs baseline), peak_vram=12,089 MB. Discarded.

**Interpretation**: x0 residual contributes ~0.008 bpb — helpful but less than VE. With only 4 layers, the signal degradation isn't severe enough for x0 to be critical. Still worth keeping.

**Next idea**: Ablate QK-normalization after rotary embeddings.

---

### Experiment 4: Ablation — Remove QK-Normalization

**Hypothesis**: QK-norm after RoPE stabilizes attention logits and prevents explosion. Removing it might cause training instability or just slightly worse quality. At depth 4 the attention logits may not get too large.

**Result**: val_bpb=1.1318 (+0.0234 vs baseline), peak_vram=11,433 MB. Discarded.

**Interpretation**: QK-norm is the single most important component tested so far! Without it, attention logits likely grow too large and destabilize training. The 0.023 bpb hit is substantial. This is load-bearing — don't touch it.

**Next idea**: Ablate sliding window pattern — switch from SSSL to all-long (L).

---

### Experiment 5: Ablation — All-Long Attention (no sliding window)

**Hypothesis**: SSSL means 3 short-window + 1 long-window layers in the 4-layer model (short, short, short, long — but last layer is always forced long). With only 4 layers, half-context windows on 3 of them might be limiting. Switching to all-long might help if the model benefits from full context at every layer, or hurt if the local/global mix is actually beneficial.

**Result**: val_bpb=1.1124 (+0.0040 vs baseline), peak_vram=12,473 MB. Discarded.

**Interpretation**: Sliding window barely matters with 4 layers. The +0.004 is within noise range. The short-window layers save some computation but don't meaningfully change quality. This is a "free" component — negligible cost, negligible benefit at this depth.

**Next idea**: Ablate logit soft-capping.

---

### Experiment 6: Ablation — Remove Logit Soft-Capping

**Hypothesis**: The tanh soft-cap at 15 prevents logit explosion and acts as a regularizer. Removing it might cause overconfident predictions and slightly worse calibration, but the effect might be small since cross-entropy loss already penalizes overconfidence.

**Result**: val_bpb=1.1163 (+0.0079 vs baseline), peak_vram=12,473 MB. Discarded.

**Interpretation**: Soft-capping contributes ~0.008 bpb. It acts as a regularizer preventing overconfident logits. Comparable contribution to x0 residual. Worth keeping.

**Next idea**: Ablate ReLU-squared activation — try standard GELU instead.

---

### Experiment 7: Ablation — GELU instead of ReLU-squared

**Hypothesis**: ReLU-squared is sparsifying (zeros out negatives, then squares). GELU is the standard modern choice. This will tell us if the squared activation sparsity is helping or if a smoother activation works better.

**Result**: val_bpb=1.1256 (+0.0172 vs baseline), peak_vram=12,473 MB. Discarded.

**Interpretation**: ReLU-squared is clearly better than GELU (+0.017 bpb). The sparsification from squaring the ReLU output appears to be a genuine advantage. This is the second most important component after QK-norm.

**Next idea**: Ablate the Muon optimizer — use AdamW for everything (most impactful test).

---

### Experiment 8: Ablation — AdamW for all params (no Muon)

**Hypothesis**: Muon (with polar express orthogonalization) is used for 2D matrix params. The mar12 run found that LR tuning was critical. If Muon is doing most of the heavy lifting on optimization, replacing it with AdamW should cause a big regression. If the regression is small, then the LR tuning was the real driver.

**Result**: val_bpb=1.2798 (+0.1714 vs baseline), peak_vram=12,521 MB. Discarded.

**Interpretation**: HOLY COW. Muon is the single most important component by a massive margin. The 0.17 bpb gap is enormous — it's the difference between a mediocre and a decent model. Muon's polar express orthogonalization and NorMuon variance reduction are doing tremendous work for the 2D matrix parameters. Never remove Muon. In fact, we should look at ways to make Muon even more effective.

**Next idea**: Ablate learned resid_lambdas — fix them at 1.0 (standard residual).

---

### Experiment 9: Ablation — Fixed resid_lambdas (no learnable scaling)

**Hypothesis**: The per-layer resid_lambdas allow learned residual scaling. With only 4 layers this might not matter much. If it doesn't help, it's free params we can simplify away.

**Result**: val_bpb=1.1103 (+0.0019 vs baseline), peak_vram=12,089 MB. Discarded.

**Interpretation**: resid_lambdas barely matter at depth 4 (+0.002 is noise). The learned per-layer scaling has almost no effect with so few layers. Could simplify if needed, but essentially free to keep.

**Next idea**: Try adjusting warmdown ratio — the current 0.5 means half the training time is spent in LR cooldown. Maybe a shorter cooldown gives more time at peak LR.

---

### Experiment 10: Warmdown ratio 0.3 (shorter cooldown)

**Hypothesis**: WARMDOWN_RATIO=0.5 means 2.5 minutes of the 5-minute budget is spent cooling down. Reducing to 0.3 gives 1.5 more minutes at peak LR, which might allow more effective learning. But if 0.5 is optimal for this budget, shorter cooldown could hurt final convergence.

**Result**: val_bpb=1.1116 (+0.0032 vs baseline), peak_vram=12,473 MB. Discarded.

**Interpretation**: WARMDOWN_RATIO=0.5 is already well-tuned. Shorter cooldown didn't help — the model benefits from the gradual LR decay.

---

## Phase 1 Summary — Contribution Map

Ranked by impact (delta bpb when ablated, higher = more important):

| Rank | Component | Delta bpb | Verdict |
|------|-----------|-----------|---------|
| 1 | **Muon optimizer** | +0.1714 | CRITICAL — never touch |
| 2 | **QK-normalization** | +0.0234 | Very important — stabilizes attention |
| 3 | **ReLU-squared** (vs GELU) | +0.0172 | Important — sparsity helps |
| 4 | **Value Embeddings** | +0.0116 | Moderate — worth keeping |
| 5 | **Logit soft-capping** | +0.0079 | Moderate — good regularizer |
| 6 | **x0 residual stream** | +0.0077 | Moderate — mild benefit at depth 4 |
| 7 | **Warmdown ratio** (0.5→0.3) | +0.0032 | Minimal — 0.5 is well-tuned |
| 8 | **Sliding window** (SSSL→L) | +0.0040 | Minimal — barely matters at depth 4 |
| 9 | **resid_lambdas** | +0.0019 | Negligible — noise level |

---

## Phase 2: Targeted Mutations

### Experiment 11: SwiGLU MLP

**Hypothesis**: Since activation function is the #3 most important component, try SwiGLU (SiLU-gated linear unit) — the standard in modern LLMs (Llama, etc.). Uses 3 projections with hidden_dim=8/3*n_embd to match param count. SwiGLU's smooth gating might outperform the harsh sparsity of ReLU-squared, or it might not.

**Result**: val_bpb=1.1130 (+0.0046 vs baseline), 29.6M params, 933 steps, 12.6GB. Discarded.

**Interpretation**: SwiGLU is marginally worse than ReLU-squared despite being the modern standard. The hard sparsity of ReLU-squared seems to be genuinely better for this setup — maybe because it creates a more efficient representation with fewer active neurons per token. Interestingly, SwiGLU had fewer params (29.6M vs 33.5M) because of the 8/3 ratio vs 4x, which might partially explain the gap.

**Next idea**: Increase model width — ASPECT_RATIO=160 for 640-dim. More params in matrices where Muon excels.

---

### Experiment 12: Wider model (ASPECT_RATIO=160, 640-dim)

**Hypothesis**: Since Muon is the most important component and works on 2D matrix params, making the model wider gives Muon more to work with. The 4*160=640 dim gives 5 heads at HEAD_DIM=128. More params but fewer steps due to slower per-step time. Mar12 showed that width helped (128→current), but there's diminishing returns.

**Result**: val_bpb=1.1191 (+0.0107 vs baseline), 40.6M params, 671 steps, 15.1GB. Discarded.

**Interpretation**: Wider model hurt because fewer optimizer steps (671 vs ~1060). Confirms mar12 finding: on this hardware with 5-min budget, step count matters more than model size. ASPECT_RATIO=128 (512 dim) is the sweet spot.

**Next idea**: Try HEAD_DIM=64 — same model width but 8 heads instead of 4. More attention patterns, same compute.

---

### Experiment 13: Smaller heads (HEAD_DIM=64, 8 heads)

**Hypothesis**: Reducing head dimension from 128 to 64 doubles the number of attention heads from 4 to 8. More heads = more attention patterns = potentially richer representations. Each head sees a smaller slice of the embedding, but there are more of them. The total compute stays similar since we're redistributing the same n_embd across more heads.

**Result**: val_bpb=1.1133 (+0.0049 vs baseline), 29.4M params, 959 steps, 12.5GB. Discarded.

**Interpretation**: HEAD_DIM=64 doesn't help — the model_dim rounds to a smaller value (from 512 to a smaller multiple of 64), losing params. More heads with smaller dim doesn't compensate. HEAD_DIM=128 is better.

**Next idea**: Push MATRIX_LR higher — since Muon is by far the most important component, a higher LR might extract more from it.

---

### Experiment 14: Higher Muon LR (MATRIX_LR=0.08)

**Hypothesis**: If Muon is contributing 0.17 bpb, pushing its learning rate higher might help the model learn faster in the 5-minute window. We went from 0.02→0.06 in mar12 with great results. Let's try 0.08.

**Result**: val_bpb=1.1115 (+0.0031 vs baseline), 955 steps, 12.5GB. Discarded.

**Interpretation**: MATRIX_LR=0.08 is slightly too high — 0.06 is near the optimum. The LR tuning from mar12 was already good.

**Next idea**: Try adding warmup. Currently 0.0 warmup — maybe a short warmup stabilizes early learning.

---

### Experiment 15: Add short warmup (WARMUP_RATIO=0.05)

**Hypothesis**: Zero warmup means the model starts training at full LR immediately. A small warmup (15 seconds) might stabilize the initial steps, especially for Muon which uses momentum. This is a common best practice.

**Result**: val_bpb=1.1107 (+0.0023 vs baseline), 950 steps, 12.5GB. Discarded.

**Interpretation**: Warmup doesn't help — the model is fine jumping in at full LR. The 10-step compile warmup is sufficient.

**Next idea**: Value embeddings on all layers instead of alternating. VE contributes 0.012 bpb when removed entirely — maybe adding it to ALL layers doubles the benefit.

---

### Experiment 16: Value Embeddings on ALL layers

**Hypothesis**: Currently VE is applied on alternating layers (2 out of 4). Adding it to all 4 layers gives every attention layer access to value residuals. This adds params (more embeddings) but could improve information flow. The extra cost is ~4.2M params in VE weights.

**Result**: val_bpb=1.1083 (essentially identical to baseline 1.1084), 37.7M params, 952 steps, 12.8GB. Discarded.

**Interpretation**: VE on all layers adds params but no benefit. The alternating pattern was already extracting most of the VE benefit. The extra layers' VE embeddings probably don't provide unique value since they're all looking at the same input tokens.

**Next idea**: Try larger MLP hidden dimension (6x instead of 4x). Since ReLU-squared is the #3 component, making the MLP wider gives it more expressiveness.

---

### Experiment 17: Wider MLP (6x hidden dim)

**Hypothesis**: The MLP is 4x the model dim (512→2048). Increasing to 6x (512→3072) gives the MLP 50% more capacity. Since ReLU-squared's sparsity is important, a wider MLP with more activated neurons might capture more complex patterns. More params but each step is slower.

**Result**: val_bpb=1.1132 (+0.0048 vs baseline), 33.6M params, 829 steps, 14.6GB. Discarded.

**Interpretation**: Wider MLP hurt due to fewer steps (829 vs ~1060). The extra compute per step isn't worth it. The 4x ratio is already well-balanced. This confirms the core tradeoff on this hardware: step count trumps model capacity.

**Next idea**: Increase DEVICE_BATCH_SIZE to 96 — same TOTAL_BATCH_SIZE but processing more tokens per forward pass. Might improve GPU utilization.

---

### Experiment 18: Larger device batch (DEVICE_BATCH_SIZE=96)

**Hypothesis**: Increasing from 64 to 96 tokens per forward pass might improve GPU utilization (better matrix sizes). TOTAL_BATCH_SIZE stays at 2^17, so we'd need to check that 96*2048 divides evenly. 96*2048=196,608 > 131,072, so this would actually mean we process more tokens per step with no grad accum (floor to 1 step). Let me recalculate: 131072 / (96*2048) = 0.67 — this won't divide evenly. Need to adjust.

Revised: Try DEVICE_BATCH_SIZE=32 with TOTAL_BATCH_SIZE=2^16 (65536). This halves tokens per step, roughly doubling optimizer steps. More steps = potentially faster learning, but noisier gradients.

**Result**: val_bpb=1.1115 (+0.0031), 1879 steps, 6.4GB. Discarded.

**Interpretation**: Smaller batch = more steps but noisier gradients + fewer total tokens. The noise penalty outweighs the step count benefit. Batch size of 64 with TOTAL_BATCH_SIZE=2^17 is already optimal.

**Next idea**: Try structural changes — LayerNorm instead of RMSNorm for normalization.

---

### Experiment 19: LayerNorm instead of RMSNorm

**Hypothesis**: RMSNorm skips mean centering. LayerNorm includes it and might better center the activations. This is a cheap experiment — just changes the norm function.

**Result**: CRASH — dtype mismatch. F.layer_norm upcasts to float32, breaking FlexAttention which expects matching dtypes for Q/K/V.

**Interpretation**: RMSNorm preserves input dtype (bf16) while LayerNorm doesn't. Would need a wrapper to cast back, but that adds overhead. Not worth pursuing.

**Next idea**: Try Grouped Query Attention (GQA) — use fewer KV heads than Q heads to reduce attention compute.

---

### Experiment 20: Grouped Query Attention (n_kv_head=2)

**Hypothesis**: With 4 Q heads and 4 KV heads, attention is fully multi-head. Using 2 KV heads (GQA-2) halves the KV projection cost and reduces attention memory. This frees up compute budget for more steps, and research shows GQA barely hurts quality. The key question is whether the saved compute translates to more steps in 5 minutes.

**Result**: CRASH then fix, val_bpb=1.1129 (+0.0045), 24.1M params, 999 steps, 11.5GB. Discarded.

**Interpretation**: GQA saves compute/VRAM but doesn't help quality at this tiny scale. With only 4 heads to begin with, halving KV heads removes too much capacity. GQA is more valuable at larger scales.

**Next idea**: Time for more ambitious structural changes. Let me try DEPTH=5 with a smaller ASPECT_RATIO to keep param count similar but get more layers. More layers = more sequential computation = potentially richer representations.

---

### Experiment 21: Deeper model (DEPTH=5, ASPECT_RATIO=102)

**Hypothesis**: The current setup is DEPTH=4, ASPECT_RATIO=128 (512 dim, 33.5M params). What if we add a 5th layer but reduce width to ~512? DEPTH=5, ASPECT_RATIO=102 gives 5*102=510 → rounded to 512 dim (same as now). More layers with same width. The extra layer adds parameters AND slows each step, but might capture more complex patterns.

**Result**: val_bpb=1.1119 (+0.0035), 36.7M params, 795 steps, 15.1GB. Discarded.

**Interpretation**: Extra layer doesn't help — confirms the "more steps > more depth" rule for this hardware. 795 steps vs ~1060 is too big a reduction. Staying at DEPTH=4.

**Next idea**: Try reducing weight decay. Currently 0.2 — that's aggressive. Lower WD might let the model fit better in 5 minutes.

---

### Experiment 22: Lower weight decay (WEIGHT_DECAY=0.05)

**Hypothesis**: Weight decay 0.2 is quite aggressive — it regularizes heavily, which might be counterproductive for a 5-minute training run where overfitting isn't the issue. Lower WD (0.05) might allow more aggressive weight updates.

**Result**: val_bpb=1.1062 (-0.0022 vs baseline!) KEPT! 950 steps, 12.5GB.

**Interpretation**: Lower weight decay HELPED! The aggressive 0.2 WD was over-regularizing for a 5-minute run. At 0.05, the model can fit the data better without overfitting (overfitting isn't really an issue in 5 minutes on a huge dataset). First improvement of this run!

**New baseline: val_bpb=1.1062**

**Next idea**: Push WD even lower — try 0.01 or even 0.0.

---

### Experiment 23: Even lower weight decay (WEIGHT_DECAY=0.0)

**Hypothesis**: If 0.05 helped vs 0.2, maybe zero weight decay is even better. With only 5 minutes of training on a massive dataset, overfitting isn't a concern, so regularization may be purely harmful.

**Result**: val_bpb=1.1052 (-0.0010 vs prev, -0.0032 vs original baseline!) KEPT!

**Interpretation**: Zero weight decay is even better! With a 5-minute training run on essentially infinite data, there's no overfitting risk. Weight decay is pure regularization tax — it slows down learning without any benefit. Note: the Muon weight decay code applies cautious WD (only when aligned with gradient), but even that's harmful here.

**New baseline: val_bpb=1.1052**

**Next idea**: Now that WD is 0, the cautious WD masking code in Muon is dead code but doesn't hurt. Let me try another approach — modifying the Muon ns_steps (Newton-Schulz iterations). Currently 5, maybe 3 is enough (faster per step) or 6 is better (more orthogonal).

---

### Experiment 24: Fewer Muon Newton-Schulz steps (ns_steps=3)

**Hypothesis**: The polar express orthogonalization uses 5 Newton-Schulz iterations. Fewer iterations mean less compute per Muon step but less perfect orthogonalization. 3 might be enough — faster iterations = more training steps.

**Result**: val_bpb=1.1130 (+0.0078), 969 steps, 12.5GB. Discarded.

**Interpretation**: 5 NS iterations are necessary. Reducing to 3 saves minimal time but significantly hurts quality. The orthogonalization quality matters more than the compute savings.

**Next idea**: Try non-zero final LR. Currently decays to 0 — maybe maintaining some LR at the end keeps learning useful.

---

### Experiment 25: Non-zero final LR (FINAL_LR_FRAC=0.1)

**Hypothesis**: The LR schedule decays to 0 during warmdown. If we stop at 10% of peak instead, the model keeps learning (slowly) even at the end. This might help squeeze out a bit more quality from the last ~30 seconds of training.

**Result**: val_bpb=1.1054 (+0.0002), essentially tied with baseline. Discarded (not better).

**Interpretation**: The LR already decays nicely to 0. The last few seconds of training at near-zero LR contribute essentially nothing, and keeping it at 10% doesn't help either.

---

## Phase 3: Mad Science

Time to swing for the fences. The model is well-tuned — incremental changes give ~0.003 at best. Need structural novelty.

### Experiment 26: Auxiliary intermediate loss

**Hypothesis**: Add a prediction head after layer 2 (halfway). Mix its loss with the final loss (0.1 weight). This provides a direct gradient signal to the early layers, forcing them to learn useful representations faster. In a short 5-minute run, faster early layer learning might compound into better final results. This is inspired by progressive training and deep supervision in computer vision.

**Result**: val_bpb=1.2530 (+0.148!), 808 steps, 14.7GB. Discarded.

**Interpretation**: Catastrophic failure. The aux loss computation is very expensive (extra forward through lm_head at mid-layer = extra softmax over full vocab every step), reducing step count from 956 to 808. Even worse, the mixed gradient signal from a barely-trained layer 2 actively hurts the main loss. Deep supervision doesn't work well for such shallow, short-lived training.

**Next idea**: Weight tying between layers. Use the same 2 transformer blocks 2 times each — halves the params, potentially allowing the blocks to be trained more since they see 2x the gradient flow.

---

### Experiment 27: Weight-tied layers (2 blocks, each used twice)

**Hypothesis**: Instead of 4 unique layers, use 2 unique blocks applied twice each (block0, block1, block0, block1). This halves the unique parameters in transformer blocks, which means: (1) each block gets 2x the gradient updates per step, (2) fewer params = faster per step, and (3) the model acts "deeper" than its param count suggests. This is inspired by Universal Transformers and ALBERT.

**Result**: val_bpb=1.1270 (+0.0218), 23.1M params, 967 steps, 12.4GB. Discarded.

**Interpretation**: Weight tying hurts significantly. Each layer needs to specialize — the first layers learn different features than the later ones. Forcing them to share weights removes this specialization. The 2x gradient benefit doesn't compensate.

**Next idea**: Try stochastic depth — randomly skip layers during training (with probability that increases with depth). This regularizes and speeds up training.

---

### Experiment 28: Stochastic depth

**Revised**: Stochastic depth may not work well with torch.compile (data-dependent control flow). Instead, try label smoothing — a lightweight regularizer that distributes probability mass across all tokens.

**Hypothesis**: Label smoothing (0.1) prevents the model from becoming overconfident on specific tokens, spreading probability mass. Combined with the logit soft-capping, this might improve generalization. It's computationally free — just a change to the loss function.

**Result**: val_bpb=1.4356 (+0.33!), 16.5GB. Discarded immediately.

**Interpretation**: Complete disaster. Label smoothing trains toward a softened target distribution, but eval uses standard cross-entropy. This mismatch means the model is optimizing the wrong thing. Also unexpectedly uses more VRAM (16.5 vs 12.5 GB). Never do this.

---

### Experiment 29: Higher softcap value (30 instead of 15)

**Hypothesis**: The logit soft-cap at 15 constrains the model's confidence. Since we removed weight decay, the model might benefit from a higher cap (30) that allows slightly more confident predictions.

**Result**: val_bpb=1.1114 (+0.0062). Discarded. Looser cap hurts.

**Interpretation**: Softcap at 15 is well-calibrated. Both removing it (+0.008) and loosening it (+0.006) hurt. The current setup benefits from moderate logit clamping.

---

### Experiment 30: Lower softcap (10 instead of 15)

**Hypothesis**: If 15 is good and 30/infinity are worse, maybe even tighter capping helps. Softcap=10 further prevents overconfident predictions.

**Result**: val_bpb=1.1076 (+0.0024). Discarded. 15 is the sweet spot.

---

### Experiment 31: DenseNet-style residuals

**Hypothesis**: Instead of just x and x0, each layer gets a weighted sum of ALL previous layer outputs. This creates richer information flow.

**Result**: val_bpb=1.1210 (+0.0158). Discarded.

**Interpretation**: Running average dilutes the signal. Each layer needs the sharp most-recent state, not a blurry average. The original x0 skip is better because it provides a clean reference point.

---

### Experiment 32: Adam beta1=0.9 (from 0.8)

**Hypothesis**: Current beta1=0.8 means fast adaptation. Higher beta1=0.9 gives smoother gradient estimates.

**Result**: val_bpb=1.1104 (+0.0052). Discarded. Faster adaptation (0.8) is better for short training.

---

### Experiment 33: Embedding tying (share wte and lm_head weights)

**Hypothesis**: Tie input and output embeddings. This halves embedding params (~4.2M freed).

**Result**: val_bpb=1.1102 (+0.0050), 29.4M params. Discarded.

**Interpretation**: The separate initialization is important — lm_head wants std=0.001 (near-zero logits initially), but wte wants std=1.0 (diverse embeddings). Forcing them to share compromises both.

---

### Experiment 34: Swap attention/MLP order (MLP-first)

**Hypothesis**: Standard transformers do attention→MLP. MLP→attention might provide richer features for attention.

**Result**: val_bpb=1.1193 (+0.0141). Discarded. Attention needs raw features first.

---

### Experiment 35: Higher Muon beta2=0.999 (from 0.95)

**Hypothesis**: Higher beta2 for smoother Muon variance estimates.

**Result**: val_bpb=1.1070 (+0.0018). Discarded. Very close but 0.95 is slightly better.

---

### Experiment 36: Parallel attention + MLP (PaLM-style)

**Hypothesis**: Parallel attention and MLP on same input.

**Result**: val_bpb=1.1343 (+0.0291). Discarded. Sequential structure is essential.

---

### Experiment 37: Higher unembedding LR (0.02 from 0.008)

**Hypothesis**: Higher unembedding LR might help the output head learn faster with zero WD.

**Result**: val_bpb=1.1111 (+0.0059). Discarded. 0.008 is already optimal.

---

### Experiment 38: Replace first attention with depthwise conv1d

**Revised**: Convolution replacement is too complex. Instead, try higher x0_lambda initialization.

**Hypothesis**: x0_lambdas are initialized to 0.2. Starting with 0.5 gives early layers better access to the input signal.

**Result**: val_bpb=1.1083 (+0.0031). Discarded. 0.2 is the right balance.

---

### Experiment 39: Faster Muon momentum warmup (100 steps instead of 300)

**Hypothesis**: Faster Muon momentum warmup (100 vs 300 steps).

**Result**: val_bpb=1.1088 (+0.0036). Discarded. Slow warmup is better for stability.

---

### Experiment 40: Variable MLP width per layer (3x early, 5x late)

**Hypothesis**: Variable MLP width — 3x early, 5x late layers.

**Result**: val_bpb=1.1062 (+0.0010), 29.4M params, 946 steps. Discarded (tie, not better).

**Interpretation**: Interesting near-miss! Fewer params but same quality — the redistribution doesn't hurt but doesn't help either. The model already allocates attention and MLP compute well enough at uniform 4x.

---

### Experiment 41: Cosine warmdown schedule (instead of linear)

**Hypothesis**: Cosine warmdown shape might be better than linear.

**Result**: val_bpb=1.1110 (+0.0058). Discarded. Linear warmdown is fine.

---

### Experiment 42: Mixture of Experts (2 experts, top-1 routing)

**Hypothesis**: Replace single MLP with 2 expert MLPs (each 2x width) + soft router.

**Result**: val_bpb=1.1210 (+0.0158), 29.4M params, 895 steps, 14.4GB. Discarded.

**Interpretation**: Soft MoE is a trap — it computes BOTH experts for every token, so there's no compute savings. It's actually more expensive than the single MLP. For true MoE benefits you need hard routing (scatter/gather), which doesn't play well with torch.compile. The smaller expert width (2x vs 4x) also hurts. Adding this to the Graveyard.

---

### Experiment 43: Higher embedding LR (1.5 from 1.0)

**Hypothesis**: Higher embedding LR (1.5) for faster token representation learning.

**Result**: val_bpb=1.1087 (+0.0035). Discarded. 1.0 is the sweet spot.

---

### Experiment 44: Lower embedding LR (0.5)

**Hypothesis**: Lower embedding LR (0.5) for more stable embeddings with zero WD.

**Result**: val_bpb=1.1074 (+0.0022). Discarded. 1.0 is already well-tuned.

---

### Experiment 45: Post-norm instead of pre-norm

**Hypothesis**: Post-norm might have better training dynamics.

**Result**: val_bpb=1.1719 (+0.0667). Discarded. Pre-norm is much better.

---

### Experiment 46: Re-tune MATRIX_LR with zero WD (try 0.05)

**Hypothesis**: Re-tune Muon LR for zero WD setting. Try 0.05.

**Result**: val_bpb=1.1065 (+0.0013). Discarded. 0.06 is still optimal.

---

### Experiment 47: Longer warmdown (WARMDOWN_RATIO=0.6)

**Hypothesis**: Longer warmdown (0.6) for smoother convergence.

**Result**: val_bpb=1.1078 (+0.0026). Discarded. 0.5 is the sweet spot.

---

### Experiment 48: ReLU-cubed activation (stronger sparsity)

**Hypothesis**: ReLU-cubed for even stronger sparsity.

**Result**: val_bpb=1.1196 (+0.0144). Discarded. Too sparse — kills gradient flow. Squared is the sweet spot.

---

### Experiment 49: Gradient clipping (max_norm=1.0)

**Hypothesis**: Gradient clipping to prevent occasional large updates.

**Result**: val_bpb=1.1066 (+0.0014). Discarded. Training is already stable.

---

### Experiment 50: Wider VE gate (128 channels from 32)

**Hypothesis**: The VE gate uses only the first 32 channels of the input to decide how much value embedding to mix in. Using all 128 (= head_dim) channels gives the gate much more information. Since VE is the #4 contributor, improving its gating mechanism might squeeze out a bit more quality.

**Result**: val_bpb=1.1084 (+0.0032). Discarded.

**Interpretation**: More gate channels doesn't help. The gate only needs a rough signal to decide how much VE to mix in — 32 channels is plenty.

---

## Phase 2 Summary — What We Learned

The model is sitting at a very flat local optimum. After 50 experiments:
1. **Muon is king** — any optimization improvements should focus on making it better, not replacing it
2. **QK-norm and ReLU-squared** are the most impactful architectural choices
3. **Value embeddings** provide meaningful gains — worth keeping, not worth enhancing
4. **Sliding window and resid_lambdas** are noise at depth 4
5. **Weight decay was the only win** (0.2 → 0.0) — the model is well-tuned otherwise

Current best: **val_bpb=1.1052** (WD=0.0). Most experiments land within 0.005 of this. The question is whether anything can break through the floor.

---

## The Overnight Experiments (51–93)

*The agent ran autonomously from here. What follows is reconstructed from results.tsv and the code changes at each commit.*

---

### Experiment 51: RoPE base frequency sweep (1,000)

**Hypothesis**: "Changing the RoPE base frequency from the default 10000 to a lower value for better positional resolution on our short (2048) sequences."

**Result**: Crashed first — `ROPE_BASE` was referenced as a default argument in the class body before the constant was defined at module scope. Fixed, then val_bpb=1.1159 (+0.0107). Discarded.

**Interpretation**: Much worse. Low RoPE frequency creates position signals that repeat too quickly — the model confuses tokens separated by a few hundred positions. Standard 10k base is well-chosen.

---

### Experiment 52: RoPE base frequency sweep (100,000)

**Hypothesis**: Higher base frequency (100,000) creates lower-frequency positional signals — positions are encoded more smoothly but nearby positions are harder to distinguish. NTK-style scaling suggests this helps extrapolation to longer sequences.

**Result**: val_bpb=1.1057 (+0.0005). Discarded. Essentially tied.

**Interpretation**: 100k barely changes anything because with 2048 token context and 4 layers, the model doesn't need to distinguish positions with high precision anyway. RoPE base is a non-issue at this scale.

---

### Experiment 53: Even shallower (DEPTH=3, ASPECT_RATIO=192)

**Hypothesis**: If "more steps > more depth" is the rule, what about DEPTH=3 with much wider layers? "DEPTH=3 with ASPECT_RATIO=192, which gives model_dim=576→640 (rounded to HEAD_DIM=128). Fewer layers = faster steps, wider model = more capacity per layer."

The agent carefully worked through the WINDOW_PATTERN interaction: "With DEPTH=3 and 'SSSL', the pattern would be S, S, S for layers 0-2, with the last layer forced to L. So layers would be S, S, L. That's fine."

**Result**: val_bpb=1.1228 (+0.0176). Discarded. 35.7M params, 837 steps.

**Interpretation**: There's a floor on depth — 3 layers isn't enough sequential computation for the model to compose features meaningfully. DEPTH=4 is the minimum viable depth for this architecture. Width can't compensate for missing layers.

---

### Experiments 54–58: Revisiting dead ends (and two silent pivots)

**Experiment 54 — The first pivot**: The agent initially planned weight sharing: "Tie alternating layers so layers 0,2 share weights and layers 1,3 share weights. 4 layers of computation but only 2 unique parameter sets." It read the GPT class code, realized the implementation would be complex, and silently pivoted to Adam beta1=0.9 instead. Result: 1.1086, discarded. The agent added retrospectively: "The low beta1=0.8 is intentional. With Muon handling matrix params, AdamW only touches embeddings/scalars. These benefit from more responsive (less momentum) updates."

**Experiment 55 — SwiGLU**: 1.1133, discarded. Agent noted: "SwiGLU adds a gate projection (3 matrices vs 2 in the MLP), which hurts step count even at matched hidden dim. ReLU-squared wins because (a) computationally cheaper, (b) hard sparsity helps at small scale, (c) more steps > smoother activations."

**Experiment 56 — HEAD_DIM=64**: 1.1162, discarded.

**Experiment 57 — Aux loss at 0.3 weight**: 1.4886, catastrophic. Agent's analysis: "The aux head is a full Linear(512, 32768) — a massive matmul at every training step. The aux loss gradient corrupted the early layers' optimization — they learned features useful for the aux head's terrible mid-layer predictions rather than features useful for actual language modeling."

**Experiment 58 — Muon ns_steps=3**: Before this experiment, the agent paused: "Let me review results for patterns." This was the only explicit pattern-review moment in the session. Result: 1.1127, discarded. "Step count barely improved (964 vs ~1049) because NS iterations aren't the per-step bottleneck."

---

### Experiment 59: Combo — MATRIX_LR=0.08 + gradient clipping

**Hypothesis**: If MATRIX_LR=0.08 is slightly too high (experiment 14) and the issue is occasional gradient spikes, maybe clipping at max_norm=1.0 lets us safely use the higher LR.

**Result**: val_bpb=1.1068 (+0.0016). Discarded.

**Interpretation**: The problem with 0.08 isn't spike instability — it's genuinely too aggressive for the optimization landscape. Clipping doesn't fix a wrong learning rate.

---

### Experiment 60: Noise floor test (seed=137) — THE HUMBLING

**Hypothesis**: How much of the 0.005 bpb difference between experiments is just random seed variance? Run the exact same config with seed=137 instead of 42 to measure the noise floor.

**Result**: val_bpb=1.1107 (vs 1.1052 with seed=42). Delta = 0.0055.

**Interpretation**: THIS IS CRITICAL. The run-to-run variance is ~0.005 bpb just from random seed. This means most "near-miss" experiments (anything within 0.005 of baseline) are indistinguishable from noise. Many of the "discards" we've been agonizing over were literally coin flips. As the agent put it: **"Much of Phase 1-2's 'analysis' was reading tea leaves in noise."**

This reframes the entire search — only improvements > 0.005 are real. Going forward, only trust results that beat the baseline by more than the noise floor.

---

### Experiment 61: DEPTH=5 (again, different config)

**Result**: val_bpb=1.1286. Discarded. 50.8M params, only 541 steps. Confirms DEPTH=5 is too slow for this GPU.

---

### Experiment 62: 3x MLP expansion (smaller MLP) — FORESHADOWING

**Hypothesis**: If the MLP is where most compute goes, making it smaller (3x instead of 4x) might buy enough speed for more steps.

**Result**: val_bpb=1.1067 (+0.0015), 27.3M params, 1056 steps. Discarded.

**Interpretation**: "The MLP isn't the bottleneck." Identical step count (1056 vs ~1049) — shrinking the MLP saves nothing in throughput but loses quality. **This fact becomes critical later**: after short windows reduce attention cost (experiment 81-82), the MLP *becomes* the bottleneck, and experiment 88 proves it by getting 10% more steps with 3x MLP. The compute bottleneck shifted, but the agent didn't recognize it in real time.

---

### Experiment 63: Cyclic LR (warm restarts)

**Hypothesis**: Instead of a single warmup→constant→warmdown schedule, use 3 cosine cycles (warm restarts). Each restart re-energizes learning and might escape local optima.

**Result**: val_bpb=1.1315 (+0.0263). Discarded.

**Interpretation**: Warm restarts destabilize training in this regime. With only 5 minutes, the model needs a smooth trajectory to converge, not repeated disruptions. Single-schedule is much better.

---

### Experiments 64–65: MATRIX_LR fine-tuning

**Hypothesis**: The current MATRIX_LR=0.06 was found in mar12. With zero WD (which changes the loss landscape), the optimal Muon LR might have shifted slightly.

**Result**: MATRIX_LR=0.07 → val_bpb=1.1049 (**KEEP!** -0.0003 vs 1.1052). MATRIX_LR=0.075 → 1.1068 (overshot).

**Interpretation**: The agent was honest about this: "Tiny improvement, within noise floor. But it's technically better, so we advance." Zero WD flattened the loss landscape enough that a slightly higher Muon LR helps. 0.07 is the new optimum.

**New baseline: val_bpb=1.1049**

---

### Experiments 66–67: Other LR knobs

Tried UNEMBEDDING_LR=0.016 (from 0.008) and SCALAR_LR=1.0 (from 0.5). Both discarded. The LRs are already well-tuned.

---

### Experiment 68: Non-zero final LR (FINAL_LR_FRAC=0.1, revisited) — COMBINATORIAL WIN

**Hypothesis**: The agent showed strategic awareness: "FINAL_LR_FRAC=0.1. Was a near-miss before (1.1054) — might combine well with new MATRIX_LR=0.07." This is exactly the kind of combinatorial thinking program.md encouraged.

**Result**: val_bpb=1.1045 (**KEEP!** -0.0004 vs 1.1049).

**Interpretation**: "At 5 minutes of training, you can't afford to 'coast to a stop' — every moment needs productive gradient updates." The interaction between zero WD + higher MATRIX_LR + non-zero final LR all compound — each change shifts the optimal for other hyperparameters.

**New baseline: val_bpb=1.1045**

---

### Experiments 69–70: FINAL_LR_FRAC sweep

Tried 0.2 (overshot, 1.1057) and 0.05 (undershot, 1.1057). 0.1 is the sweet spot.

---

### Experiments 71–74: Exhaustive hyperparameter sweep

A systematic pass through every remaining knob:
- EMBEDDING_LR=0.75 → 1.1055 (discard)
- WARMDOWN_RATIO=0.4 → 1.1052 (discard)
- WARMDOWN_RATIO=0.6 → 1.1060 (discard)

**Experiment 74 — The second silent pivot**: The agent initially planned differential attention ("each head splits into 2 sub-heads that compute separate attention maps, then subtract — cancels noise in attention patterns"). After looking at the implementation complexity, it silently pivoted to cosine warmdown shape instead. Result: 1.1056, discarded. This is the second time the agent abandoned an ambitious architectural change for a safe hyperparameter tweak — a pattern of **implementation complexity aversion** that likely cost us some potential breakthroughs.

### Experiments 75–78: More knob-turning

- x0_lambda init=0.1 → 1.1090 (discard, worse)
- No Muon momentum warmup → 1.1120 (discard, much worse)
- Embedding init std=0.5 → 1.1069 (discard)
- Disable NorMuon (beta2=None) → 1.1049 (discard, but nearly tied — validating that Muon's power is in the polar express orthogonalization, not the variance reduction)

**Interpretation**: Everything is within 0.001–0.007 of baseline. The model is parked on a plateau. Every hyperparameter is near-optimal. No more juice to squeeze from this direction.

---

### Experiments 79–80: Sliding window exploration

**Hypothesis**: The SSSL pattern means 3 short-window + 1 long-window layers. Short windows are 1/2 context (1024 tokens). What if we change the window sizes?

All-long (LLLL) → 1.1075 (discard, slower at 938 steps)
Larger short window (3/4 context) → 1.1090 (discard, even slower at 917 steps)

**Interpretation**: Bigger windows = slower per step = fewer steps. The attention compute cost matters.

---

### Experiment 81: Smaller short window (1/4 context = 512 tokens)

**Hypothesis**: If bigger windows hurt by slowing things down, what about SMALLER windows? 1/4 context (512 tokens) is much cheaper to compute. Faster attention → more steps → maybe better quality despite less context per layer.

**Result**: val_bpb=1.1015 (**KEEP!** -0.0030 vs 1.1045). 1014 steps.

**Interpretation**: BREAKTHROUGH! Smaller windows are BETTER — and it's not close. The speed advantage (more steps) massively outweighs the reduced context per layer. The model still has full context at the last layer (always long), so it can see everything. The early layers just need local context to do useful feature extraction.

This validates the core thesis of this entire run: **on a fixed time budget, speed is king**. Even attention window size follows this rule.

**New baseline: val_bpb=1.1015**

---

### Experiment 82: Even shorter windows (1/8 context = 256 tokens)

**Hypothesis**: If 1/4 was a big win, 1/8 might be even better. At 256 tokens, the short-window layers see roughly a paragraph of context. Still enough for local syntax and nearby-token patterns.

**Result**: val_bpb=1.0985 (**KEEP!** -0.0030 vs 1.1015). 1049 steps.

**Interpretation**: ANOTHER BREAKTHROUGH! The biggest single improvement of the entire overnight run. From 1.1045 → 1.0985 = -0.006 bpb in just two experiments. The short-window layers at 256 tokens are fast enough to boost throughput while the final long-window layer handles global context. This is the best result across both runs.

**New baseline: val_bpb=1.0985** (best ever! Previous all-time best was 1.1001 from mar12.)

---

### Experiment 83: Push further — 1/16 context (128 tokens)

**Hypothesis**: Keep going! 128-token windows.

**Result**: val_bpb=1.0989 (+0.0004). Discarded.

**Interpretation**: We hit the floor. At 128 tokens, the short-window layers can barely see a sentence. The speed gain doesn't compensate for the quality loss. 256 tokens (1/8) is the sweet spot — local enough to be fast, wide enough to capture useful patterns.

---

### Experiments 84–85: Post-breakthrough tuning

- FINAL_LR_FRAC=0.15 → 1.0996 (discard)
- All-short windows (no long last layer) → 1.0993 (discard)

The all-short result is interesting — even removing the full-context last layer barely hurts (1.0993 vs 1.0985). The model can get by with purely local attention, but the one long layer is worth its cost.

---

### Experiment 86: Wider model with short windows

**Hypothesis**: Now that we have faster attention from short windows, maybe we have compute budget for a wider model? ASPECT_RATIO=160 (640 dim).

**Result**: val_bpb=1.1133. Discarded. 40.6M params, only 711 steps.

**Interpretation**: Nope. Even with faster attention, the wider model is still too slow per step. The step-count penalty remains dominant. ASPECT_RATIO=128 continues to be the sweet spot.

---

### Experiment 87: Deeper model with short windows

**Hypothesis**: Same idea — short windows freed up compute, try DEPTH=5 with ASPECT_RATIO=96 (same dim=512).

**Result**: val_bpb=1.1020 (+0.0035). Discarded. 843 steps.

**Interpretation**: Closer than before! DEPTH=5 with short windows is competitive (1.1020 vs 1.0985) because the faster attention partially compensates for the extra layer. But DEPTH=4 still wins. The extra layer's sequential computation overhead can't be fully offset by attention speedup.

---

### Experiment 88: 3x MLP + short windows combo — THE BOTTLENECK SHIFT

**Hypothesis**: 3x MLP (from experiment 62) was a near-miss with similar quality but faster. Combined with short windows, the double speed boost might push us forward.

**Result**: val_bpb=1.1000 (+0.0015), **1146 steps**. Discarded.

**Interpretation**: Very close but no cigar. But the step count reveals something profound: 3x MLP now gives **10% more steps** (1146 vs 1049). In experiment 62 (before short windows), 3x MLP gave **0% more steps** (1056 vs 1049). **The compute bottleneck shifted from attention to MLP when we shortened the windows.** This is the kind of second-order effect that makes ML research interesting — optimizing one component changes which other component is the bottleneck. The agent didn't recognize this shift in real-time during experiment 62, only seeing it retrospectively here.

---

### Experiment 89: MATRIX_LR=0.08 with short windows

**Result**: val_bpb=1.0997 (+0.0012). Discarded. 0.07 is still optimal even with faster steps.

---

### Experiment 90: SLSL attention pattern

**Hypothesis**: Instead of SSSL (3 short + 1 long), try alternating short-long-short-long. This gives 2 layers of global context instead of 1.

**Result**: val_bpb=1.0985 (tied with SSSL at 1/8 windows). Discarded (not better).

**Interpretation**: SLSL uses ~1009 steps vs ~1049 for SSSL. More long layers = more compute = fewer steps, but the extra global context is worth exactly the cost. A wash. Stick with SSSL — it's cheaper and just as good.

---

### Experiment 91: DEPTH=3 with everything

**Result**: val_bpb=1.1063. Discarded. Still can't go below 4 layers.

---

### Experiment 92: VE on only the last layer

**Hypothesis**: With short windows, the early layers are doing fast local feature extraction. Maybe VE is wasted on them — put it only on the final layer where it can help with global-context output quality.

**Result**: val_bpb=1.1026 (+0.0041). Discarded.

**Interpretation**: VE on alternating layers is better than VE on just the last layer. The agent's insight: "VE provides a direct channel from input tokens to layer output, bypassing the narrow attention window." In other words, VE acts as a workaround for the limited context — the value embeddings let each layer "see" the input tokens directly, even when the attention window only covers 256 tokens.

---

### Experiment 93: Short window 1/6 context (341 tokens)

**Hypothesis**: Find the optimal window size between 1/4 (512) and 1/8 (256).

**Result**: val_bpb=1.1017 (+0.003). 1011 steps. Discarded.

**Interpretation**: Worse than both 1/4 and 1/8. The relationship is non-monotonic — FlexAttention's block masking has efficiency sweet spots at power-of-2-aligned boundaries. 256 (2^8) is optimal.

---

### Experiment 94: Short window 192 tokens (interrupted)

Interrupted by user — not completed.

---

## Overnight Run Summary

### The Numbers
- **94 total experiments** (50 from Phase 1-2, 44 overnight)
- **8 kept, 85 discarded, 1 crash, 1 interrupted**
- **Starting val_bpb: 1.1084** → **Final val_bpb: 1.0985** (0.9% improvement this run)
- **All-time best: 1.0985** (vs 1.1396 original baseline = 3.6% total improvement)

### The Three Breakthroughs
1. **Zero weight decay** (exp 22-23): 1.1084 → 1.1052. On a 5-min training run with effectively infinite data, regularization is pure tax.
2. **MATRIX_LR=0.07 + FINAL_LR_FRAC=0.1** (exp 64-68): 1.1052 → 1.1045. Tiny gains from retuning LRs with zero WD.
3. **Short window attention** (exp 81-82): 1.1045 → 1.0985. The biggest win — reducing short-layer windows from 1/2 to 1/8 context. Faster attention → more steps → better model. This was the "aha moment."

### The Meta-Pattern
Every breakthrough in this project — across both runs — follows the same principle: **on a fixed time budget, speed is quality**. Wider model (faster than deeper), higher LR (faster convergence), zero WD (less computation wasted on regularization), shorter windows (faster attention). The model doesn't need to be big or see lots of context. It needs to take as many optimizer steps as possible in 5 minutes.

### What Didn't Work (and why it's interesting)
- **Everything from the ML research playbook** — SwiGLU, GQA, MoE, post-norm, parallel attention, weight tying, warm restarts, label smoothing, DenseNet residuals — all made things worse. These techniques optimize for different regimes (longer training, bigger models, distributed setups). At 5 minutes on a single GPU, the overhead they add always outweighs the benefits.
- **Depth never helps** — tested DEPTH=3, 5, even 5 with short windows. The sequential computation overhead always dominates.
- **Noise floor is ~0.005 bpb** — discovered via seed test. Most "near-miss" experiments were random chance. As the agent said: "Much of Phase 1-2's 'analysis' was reading tea leaves in noise."

### Agent Behavioral Observations
- **Implementation complexity aversion**: Twice (experiments 54 and 74), the agent planned ambitious architectural changes (weight sharing, differential attention) and silently pivoted to simple hyperparameter tweaks when it saw the implementation complexity. This may have cost us potential breakthroughs — or it may have been the smart play given the 5-minute feedback loop rewards fast iteration.
- **Combinatorial thinking**: The agent strategically retested near-misses under new conditions (FINAL_LR_FRAC=0.1 after MATRIX_LR changed, 3x MLP after windows changed). This paid off.
- **One explicit pattern review**: In 44 experiments, the agent only paused once to review results for patterns (before experiment 58). The rest of the time it was locked in the experiment loop. As it admitted: "Running 44 experiments without documenting the thinking is like doing a science fair project and only turning in the data table."
- **The compute bottleneck shift went unnoticed in real-time**: The agent didn't recognize that short windows shifted the bottleneck from attention to MLP until the 3x MLP retest (experiment 88) showed 10% more steps. A human researcher would probably have predicted this.

---

## Graveyard of Glorious Failures

- **Label smoothing** (exp 28): val_bpb=1.4356, a +0.33 regression. Trained toward a soft target distribution then evaluated with hard targets. The model optimized the wrong thing so hard it forgot what language looks like. RIP.

- **Auxiliary intermediate loss, attempt 2** (exp 58): val_bpb=1.4886, even worse than attempt 1. Cranked the aux weight from 0.1 to 0.3. The intermediate layer's gradient signal was so confused it actively sabotaged the rest of the network. The layers below it learned features useful for *layer 2's* terrible predictions, not for actual language modeling. RIP.

- **AdamW for everything** (exp 8): val_bpb=1.2798, a +0.17 bpb regression — the single most devastating ablation. Muon's polar express orthogonalization accounts for more quality than every other component combined. Replacing it with vanilla AdamW was like replacing a Formula 1 engine with a lawnmower. RIP.

- **PaLM-style parallel attention + MLP** (exp 36): val_bpb=1.1343. Sequential is better than parallel for the same reason that a conversation works better when you listen before you speak. The attention needs to route information before the MLP processes it. Running them in parallel is just expensive noise. RIP.

- **Cyclic LR warm restarts** (exp 63): val_bpb=1.1315. Each restart undid the progress from the previous cycle. In 5 minutes you only get ~3 cycles, and the model spends most of its time recovering from the last restart instead of learning. Like trying to sleep by setting three alarms 100 minutes apart. RIP.

- **DenseNet residuals** (exp 31): val_bpb=1.1210. Each layer got a running average of all previous layers, which sounds like "richer information flow" but is actually "blurry signal dilution." The model doesn't want a committee — it wants the sharp output of the last layer plus a clean reference to the input (x0). RIP.

- **LayerNorm** (exp 19): Crashed with dtype mismatch. F.layer_norm helpfully upcasts everything to float32, which FlexAttention then refuses because it expects matching bf16 tensors. A compatibility issue dressed up as a research question. RIP.

- **MoE with soft routing** (exp 42): val_bpb=1.1210. "Mixture of experts" implies specialization and efficiency. Soft routing computes ALL experts for every token and takes a weighted sum — no specialization, no efficiency. Just an expensive way to average two mediocre MLPs. Hard routing would need scatter/gather ops that torch.compile can't handle. The GPU filed a formal complaint. RIP.

- **Weight-tied layers** (exp 27): val_bpb=1.1270. Made 2 blocks do the work of 4 by reusing them. Turns out each layer needs to specialize — layer 1 and layer 3 do fundamentally different things even if they share a name badge. Universal Transformers work better in theory than in practice at small scale. RIP.

- **Post-norm** (exp 45): val_bpb=1.1719. The pre-norm vs post-norm debate was settled years ago for small transformers, and we just confirmed it. Post-norm gradients explode in the early layers, requiring warmup hacks that eat into the 5-minute budget. RIP.
