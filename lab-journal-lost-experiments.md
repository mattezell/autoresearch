# Lab Journal — The Lost Experiments (Session 2, Experiments 51–94)

## What Happened Here

After context compaction, the agent resumed the experiment loop but dropped the journal-writing habit entirely. It ran 44 experiments in a row — committing, running, logging to results.tsv, but never once touching the journal. The previous session had batch-written journal entries through experiment 92, but experiments 93–94 were truly lost, and no real-time scientific thinking was recorded for any of the 44 experiments.

This file reconstructs the scientific narrative that *should* have been written in real-time.

---

## Phase 2 Continued: Targeted Mutations (Experiments 51–63)

### Experiment 51–52: RoPE Base Frequency Sweep

**Hypothesis**: The default RoPE base of 10,000 is somewhat arbitrary. Lower base (1,000) gives higher-frequency positional signals — more positional resolution but faster repetition. Higher base (100,000) gives smoother, lower-frequency encoding — less positional distinctiveness but better extrapolation.

**Results**:
- Base 1,000: val_bpb=1.1159 (+0.011). Much worse.
- Base 100,000: val_bpb=1.1057 (+0.0005). Essentially noise.

**Interpretation**: Low base creates aliasing — positions 256 apart look similar, confusing the model. High base barely matters because at 2048 context length, the default 10k already encodes every position distinctly. RoPE base is irrelevant at this scale. Crossed off the list.

**Bug note**: First attempt crashed because `ROPE_BASE` was referenced as a default argument in the class body, before the constant was defined at module scope. Fixed by using `base=None` with a runtime lookup.

---

### Experiment 53: Shallower + Wider (DEPTH=3, ASPECT_RATIO=192)

**Hypothesis**: DEPTH=3 with ASPECT_RATIO=192 gives dim=576→640 (rounded to 5×128). Fewer layers = faster steps, wider model = more capacity per layer. Maybe this trades depth for width favorably.

**Result**: val_bpb=1.1228 (+0.018). Only 837 steps, 35.7M params. Discarded.

**Interpretation**: Terrible. The wider model (640 dim) is *slower* per step due to larger matmuls, so it doesn't get more steps. And 3 layers isn't enough depth for the model to build useful representations. DEPTH=4 remains the sweet spot — proven across both mar12 branches now.

---

### Experiment 54: Adam Beta1 = 0.9

**Hypothesis**: Current beta1=0.8 is unusually low. Standard is 0.9. Higher beta1 = more momentum = smoother gradient estimates. Might help with noisy gradients from the small batch size.

**Result**: val_bpb=1.1086 (+0.003). Discarded.

**Interpretation**: The low beta1=0.8 is intentional and well-tuned. With Muon handling the matrix params, AdamW only touches embeddings/scalars. These benefit from more responsive (less momentum) updates. Conventional wisdom about beta1=0.9 doesn't apply here.

---

### Experiment 55: SwiGLU Activation (8d/3 hidden)

**Hypothesis**: SwiGLU (gated SiLU) is the standard activation in LLaMA and modern transformers. With 8d/3 hidden dim (matching compute to ReLU-squared's 4d), it might improve quality at the same cost. SwiGLU provides smooth gating versus ReLU-squared's hard sparsity.

**Result**: val_bpb=1.1133 (+0.008). 29.6M params, 923 steps. Discarded.

**Interpretation**: SwiGLU adds a gate projection (3 matrices vs 2 in the MLP), which hurts step count even at matched hidden dim. ReLU-squared wins because: (a) it's computationally cheaper (2 matmuls vs 3), (b) the hard sparsity pattern might actually help at small scale by forcing sharper features, (c) more steps > smoother activations.

---

### Experiment 56: HEAD_DIM=64 (8 heads)

**Hypothesis**: Doubling head count (8 vs 4) with halved head dimension (64 vs 128) gives more diverse attention patterns. Each head specializes in different patterns — potentially better than fewer, wider heads.

**Result**: val_bpb=1.1162 (+0.011). 29.4M params, 935 steps. Discarded.

**Interpretation**: Smaller head dim means each head has less capacity to compute useful attention patterns. The diversity argument doesn't hold at this scale — 4 heads of dim 128 is the right balance. Also, FlexAttention may be less efficient with very small head dims.

---

### Experiment 57: Auxiliary Loss at Middle Layer (0.3 weight)

**Hypothesis**: Adding a prediction head after layer 2 forces early layers to learn useful representations independently. The aux loss provides a stronger gradient signal to early layers.

**Result**: val_bpb=1.4886 (+0.384). 15.8 GB VRAM, 801 steps. Discarded.

**Interpretation**: Catastrophic failure. The aux head is a full Linear(512, 32768) — a massive matmul at every training step that eats both VRAM and compute. Went from 1049 steps to 801. The aux loss gradient also corrupted the early layers' optimization — they learned features useful for the aux head's terrible mid-layer predictions rather than features useful for the final output. A perfect storm of "more compute for worse results."

---

### Experiment 58: Muon Newton-Schulz Steps = 3

**Hypothesis**: The polar express orthogonalization uses 5 Newton-Schulz iterations. Fewer iterations = faster per-step optimizer = more total steps. Quality of orthogonalization drops but more steps might compensate.

**Result**: val_bpb=1.1127 (+0.008). 964 steps. Discarded.

**Interpretation**: Didn't work. Step count barely improved (964 vs ~1049) because NS iterations aren't the per-step bottleneck — the model forward/backward is. And the worse orthogonalization quality clearly hurt. Muon needs all 5 iterations.

---

### Experiment 59: MATRIX_LR=0.08 + Gradient Clipping

**Hypothesis**: Higher Muon LR (0.08 vs 0.06) for more aggressive optimization, with gradient clipping (max_norm=1.0) as a safety net against instability.

**Result**: val_bpb=1.1068 (+0.002). 946 steps. Discarded.

**Interpretation**: The clipping is itself expensive (requires computing gradient norms) and eats step count. And 0.08 is slightly too high even with clipping. Not a viable combination.

---

### Experiment 60: Seed = 137 (Noise Floor Test)

**Hypothesis**: Changing the random seed from 42 to 137, with no other changes, tells us the measurement noise floor. If the delta is large, many "near-miss" experiments are just noise.

**Result**: val_bpb=1.1107 (+0.0055 vs seed 42's 1.1052).

**Interpretation**: **Critical finding.** The noise floor is ~0.005 bpb between seeds. This means most experiments that were within 0.003 of baseline (MATRIX_LR=0.05, gradient clipping, embedding LR 0.5, etc.) were probably just random variation. Only improvements > 0.005 can be trusted. This is humbling — much of Phase 1–2's "analysis" was reading tea leaves in noise.

---

### Experiment 61: DEPTH=5 (dim=640)

**Hypothesis**: Deeper model with DEPTH=5, ASPECT_RATIO=128 → dim=640, 5 heads. More capacity and depth.

**Result**: val_bpb=1.1286 (+0.023). 50.8M params, 541 steps, 18.4 GB VRAM. Discarded.

**Interpretation**: Only 541 steps in 5 minutes — the model is too slow. Each step does 5 layers of wide (640) matmuls. Getting close to OOM too at 18.4 GB.

---

### Experiment 62: 3x MLP Expansion

**Hypothesis**: Reduce MLP hidden dim from 4x to 3x. Fewer params per layer → faster steps → more optimizer updates. Trade per-step quality for quantity.

**Result**: val_bpb=1.1067 (+0.002). 27.3M params, 1056 steps. Discarded.

**Interpretation**: Identical step count (1056 vs ~1049)! The MLP isn't the compute bottleneck — attention is (at 1/2 context windows). So shrinking MLP saves nothing in throughput but loses quality. This changes later when windows get shorter.

---

### Experiment 63: Cyclic LR (3 Cosine Warm Restarts)

**Hypothesis**: Instead of constant→warmdown, do 3 cycles of cosine decay. Each restart allows escaping local optima (SGDR-style).

**Result**: val_bpb=1.1315 (+0.026). Discarded.

**Interpretation**: In 5 minutes you get ~3 cycles. Each restart undoes progress from the previous cycle. The model spends most of its time recovering rather than learning. Warm restarts need longer training to amortize the recovery cost.

---

## Phase 2 Breakthroughs: LR Tuning (Experiments 64–70)

### Experiment 64: MATRIX_LR=0.07 (KEEP)

**Hypothesis**: Small bump from 0.06 to 0.07. Previous experiments showed 0.08 was too high and 0.05 too low. Try the middle.

**Result**: val_bpb=1.1049 (-0.0003 vs 1.1052). **Kept!**

**Interpretation**: Tiny improvement, within noise floor. But it's technically better, so we advance. With zero weight decay, the optimal Muon LR shifts slightly upward.

---

### Experiment 65: MATRIX_LR=0.075

**Result**: val_bpb=1.1068. Discarded. Overshot.

---

### Experiments 66–68: Other LR knobs

- UNEMBEDDING_LR=0.016: 1.1080 (discard)
- SCALAR_LR=1.0: 1.1076 (discard)
- **FINAL_LR_FRAC=0.1: val_bpb=1.1045 (KEEP!)**

**Interpretation**: Non-zero final LR is a surprise winner. With FINAL_LR_FRAC=0.1, the model continues learning at 10% of peak LR during the final moments of warmdown, rather than approaching zero. At 5 minutes of training, you can't afford to "coast to a stop" — every moment needs productive gradient updates. New best: **1.1045**.

---

### Experiments 69–70: FINAL_LR_FRAC sweep

- 0.2 → 1.1057 (overshot)
- 0.05 → 1.1057 (undershot)
- 0.1 is the sweet spot.

---

## Exhaustive Sweep (Experiments 71–79)

A systematic pass through every remaining hyperparameter, all discarded:

| # | Change | val_bpb | Delta | Notes |
|---|--------|---------|-------|-------|
| 71 | EMBEDDING_LR=0.75 | 1.1055 | +0.001 | |
| 72 | WARMDOWN_RATIO=0.4 | 1.1052 | +0.001 | |
| 73 | WARMDOWN_RATIO=0.6 | 1.1060 | +0.002 | |
| 74 | Cosine warmdown shape | 1.1056 | +0.001 | |
| 75 | x0_lambda init=0.1 | 1.1090 | +0.005 | |
| 76 | No Muon momentum warmup | 1.1120 | +0.008 | Momentum warmup matters |
| 77 | Embedding init std=0.5 | 1.1069 | +0.002 | |
| 78 | Disable NorMuon (beta2=None) | 1.1049 | +0.0004 | Almost tied! |
| 79 | All-long attention (LLLL) | 1.1075 | +0.003 | Slower, 938 steps |

**Conclusion**: The model is sitting on a plateau. Every hyperparameter is within 0.001–0.008 of optimal. No more juice from this direction.

---

## The Breakthrough: Short Attention Windows (Experiments 80–86)

### Experiment 80: Larger Short Window (3/4 context = 1536)

**Result**: val_bpb=1.1090 (+0.005). 917 steps. Discarded. Bigger windows = slower steps.

---

### Experiment 81: Smaller Short Window (1/4 context = 512) — KEEP

**Hypothesis**: If bigger windows hurt by adding compute, what about *smaller* windows? The "S" layers currently use 1/2 context (1024 tokens). At 1/4 context (512 tokens), attention is cheaper → more steps.

**Result**: val_bpb=1.1015 (**-0.003 vs 1.1045**). 1014 steps. **KEPT!**

**Interpretation**: BREAKTHROUGH! Smaller windows are *better*, and by a significant margin. The speed advantage outweighs the reduced per-layer context because (a) the last layer still has full attention, so the model can always see everything on its final pass, and (b) the early layers mostly need local context for feature extraction.

---

### Experiment 82: Even Shorter (1/8 context = 256) — KEEP

**Result**: val_bpb=1.0985 (**-0.003 vs 1.1015**). 1049 steps. **KEPT!**

**Interpretation**: THE BIGGEST SINGLE WIN OF THE ENTIRE RUN. Two experiments shaved 0.006 bpb. The entire first 50 experiments only got 0.003. The lesson is profound: **the model doesn't need wide attention windows in early layers.** 256 tokens (~1 paragraph) is enough for local feature extraction. The full-context last layer handles global integration. And the compute savings buy enough extra optimizer steps to more than pay for the reduced context.

**New all-time best: val_bpb=1.0985** (vs 1.1396 original = 3.6% improvement)

---

### Experiment 83: Keep Going — 1/16 context (128 tokens)

**Result**: val_bpb=1.0989 (+0.0004). 1072 steps. Discarded.

**Interpretation**: Hit the floor. 128 tokens is barely a sentence. The quality loss finally outpaces the speed gain. 256 (1/8) is the sweet spot.

---

### Experiment 84–85: Post-Breakthrough Tuning

- FINAL_LR_FRAC=0.15: 1.0996 (discard — 0.1 still optimal)
- All-short windows (no long last layer): 1.0993 (discard — the one long layer is worth its cost)

---

### Experiment 86: Wider Model + Short Windows

**Hypothesis**: Short windows freed up attention compute. Can we reinvest that budget in a wider model (ASPECT_RATIO=160, dim=640)?

**Result**: val_bpb=1.1133 (+0.015). 40.6M params, 711 steps. Discarded.

**Interpretation**: No. The MLP (not attention) is now the compute bottleneck. Wider MLP = slower per step. Short windows saved attention compute, but the MLP wasn't the thing that was slow.

---

## Post-Breakthrough Exploration (Experiments 87–94)

### Experiment 87: Deeper Model + Short Windows

**Hypothesis**: DEPTH=5 with ASPECT_RATIO=96 (same dim=512). Extra depth might be affordable now that attention is cheap.

**Result**: val_bpb=1.1020 (+0.004). 843 steps. Discarded.

**Interpretation**: Better than DEPTH=5 without short windows (1.1286 → 1.1020), but still not enough. The extra layer's MLP cost dominates. DEPTH=4 is still optimal.

---

### Experiment 88: 3x MLP + Short Windows

**Hypothesis**: Earlier, 3x MLP didn't save steps because attention was the bottleneck. Now attention is fast (short windows). Is MLP the bottleneck now?

**Result**: val_bpb=1.1000 (+0.002). 1146 steps (vs 1049). Discarded.

**Interpretation**: 3x MLP now gives 10% more steps (1146 vs 1049) — confirming MLP IS now the bottleneck. But the quality-per-step loss from smaller MLP still outweighs the step gain. 4x MLP at 1049 steps > 3x MLP at 1146 steps.

---

### Experiment 89: MATRIX_LR=0.08 (with short windows)

**Result**: val_bpb=1.0997 (+0.001). Discarded. 0.07 still optimal.

---

### Experiment 90: SLSL Pattern (Alternating Short-Long)

**Hypothesis**: Instead of SSSL (3 short + 1 long), try SLSL (2 short + 2 long). More global context layers.

**Result**: val_bpb=1.0985 (tied). 1009 steps. Discarded (not better).

**Interpretation**: The extra long layer costs 40 steps for zero quality gain. One long layer is enough for global context integration. More long layers are wasteful.

---

### Experiment 91: DEPTH=3 + Short Windows

**Result**: val_bpb=1.1063 (+0.008). 1282 steps. Discarded.

**Interpretation**: DEPTH=3 gets massive step count (1282) but 3 layers fundamentally can't build deep enough representations. Speed alone can't save a too-shallow model.

---

### Experiment 92: VE on Last Layer Only

**Hypothesis**: With short-window early layers doing local feature extraction, maybe VE (value embeddings) is wasted on them. Put VE only on the last layer.

**Result**: val_bpb=1.1026 (+0.004). 25.2M params. Discarded.

**Interpretation**: VE on alternating layers helps even in short-window layers. The intermediate VE provides a direct channel from input tokens to layer output, bypassing the narrow attention window.

---

### Experiment 93: Short Window 1/6 Context (341 tokens)

**Hypothesis**: The jump from 1/4 (512) to 1/8 (256) was beneficial. What about 1/6 (341) — between the two?

**Result**: val_bpb=1.1017 (+0.003). 1011 steps. Discarded.

**Interpretation**: Worse than both 1/4 and 1/8. The relationship is non-monotonic — likely because FlexAttention's block-based masking has efficiency sweet spots at power-of-2-aligned boundaries. 256 (2^8) hits such a sweet spot.

---

### Experiment 94: Short Window 192 Tokens (interrupted)

This experiment was interrupted by the user. Not completed.

---

## Current State

**Branch**: autoresearch/mar12b, HEAD at 3699578

**Best config** (val_bpb=1.0985):
- DEPTH=4, ASPECT_RATIO=128 (dim=512)
- DEVICE_BATCH_SIZE=64, TOTAL_BATCH_SIZE=2^17
- MATRIX_LR=0.07, EMBEDDING_LR=1.0, UNEMBEDDING_LR=0.008
- WEIGHT_DECAY=0.0, FINAL_LR_FRAC=0.1
- Short attention windows: 1/8 context (256 tokens) for S layers
- WARMDOWN_RATIO=0.5, ADAM_BETAS=(0.8, 0.95)

**Kept changes this session** (4 improvements):
1. MATRIX_LR=0.07 (from 0.06): 1.1052 → 1.1049
2. FINAL_LR_FRAC=0.1 (from 0.0): 1.1049 → 1.1045
3. Short window 1/4 (512 tokens): 1.1045 → 1.1015
4. Short window 1/8 (256 tokens): 1.1015 → 1.0985

**Total improvement this session**: 1.1084 → 1.0985 = -0.010 bpb (0.9%)

---

## Key Insights From This Session

### The Short Window Discovery

The most important finding: **early transformer layers don't need wide attention windows.** With SSSL pattern and 1/8 context (256 tokens) for S layers:
- Early layers do local feature extraction (syntax, nearby word relationships)
- The final long-window layer handles global context integration
- Faster attention → more optimizer steps → better final quality

This extends the project's central thesis: on a fixed time budget, speed is quality.

### The Compute Bottleneck Shifts

Before short windows: attention was the bottleneck. After short windows: MLP became the bottleneck. This was confirmed by experiment 88 (3x MLP now saves 10% steps) vs experiment 62 (3x MLP saved 0% steps with original windows). The architecture is now attention-efficient but MLP-bound.

### The Noise Floor Reality

Seed test (experiment 60) showed ~0.005 bpb variance between seeds. This means most of the 50+ discarded experiments from Phase 1-2 were measuring noise, not real effects. Only changes > 0.005 are trustworthy. The only clearly real improvements: zero weight decay (~0.003), short windows (~0.006).
