# Autoresearch on RTX 5090 Laptop: 127 Experiments

This fork documents running [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) on consumer hardware — an RTX 5090 Laptop GPU (24GB VRAM, Blackwell sm_120) instead of the intended H100 (80GB).

Two fully autonomous experiment sessions produced 127 experiments, 8 global improvements, and a 3.6% reduction in val_bpb. The full writeup is on [The New Guard](https://thenewguard.ai).

## Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA RTX 5090 Laptop (24GB VRAM, Blackwell sm_120) |
| Environment | WSL2 on Windows |
| Agent | Claude Code (Claude Opus) |
| Attention | FlexAttention (FA3 has no Blackwell kernel) |

## Results

**val_bpb: 1.1396 → 1.0985 (3.6% improvement)**

### The Improvement Path

![Improvement Path](improvement_path.png)

8 changes survived out of 127 experiments:

| # | Change | val_bpb | Run |
|---|--------|---------|-----|
| 1 | Wider model (256→384→512 dim) | 1.1396 → 1.1094 | mar12 |
| 2 | Higher Muon LR (0.04→0.06) | → 1.1037 | mar12 |
| 3 | Higher embedding LR (0.6→1.0) | → 1.1025 | mar12 |
| 4 | Higher unembedding LR (0.004→0.008) | → 1.1004 | mar12 |
| 5 | Stronger x0 residual (init 0.1→0.2) | → 1.1001 | mar12 |
| 6 | Zero weight decay (0.2→0.0) | → 1.1052* | mar12b |
| 7 | MATRIX_LR=0.07 + FINAL_LR_FRAC=0.1 | → 1.1045* | mar12b |
| 8 | Short attention windows (1/2→1/8 context) | → 1.0985 | mar12b |

*Run 2 started from a fresh baseline (1.1084) due to seed variance, so these are relative improvements within that run.

### All 127 Experiments

![Full Trajectory](experiment_trajectory.png)

### What Worked vs What Didn't

![Category Breakdown](experiment_breakdown.png)

## Key Findings

**"On a fixed time budget, speed is quality."** Every breakthrough followed this pattern — wider (not deeper) models, higher learning rates, zero weight decay, shorter attention windows. The model doesn't need to be big or see lots of context. It needs to take as many optimizer steps as possible in 5 minutes.

**Short attention windows were the biggest single discovery.** Reducing early-layer windows from 1/2 to 1/8 context (256 tokens) produced -0.006 bpb in two experiments. The previous 60 experiments combined produced -0.003. Early layers only need local context for feature extraction; the full-context final layer handles global integration.

**The entire ML research playbook failed.** SwiGLU, GQA, MoE, parallel attention, weight tying, warm restarts, label smoothing, DenseNet residuals, post-norm — all worse. These techniques optimize for different regimes (longer training, bigger models, distributed setups).

**Muon optimizer is the most important component.** Ablation showed +0.171 bpb when replaced with AdamW — larger than every other component combined.

**Noise floor is ±0.005 bpb.** A seed-change test revealed most "near-miss" experiments were statistically indistinguishable from random chance.

## Branches

| Branch | What | Experiments |
|--------|------|-------------|
| `master` | Karpathy's base (upstream) | — |
| `autoresearch/mar12` | Run 1: initial tuning + LR optimization | 33 |
| `autoresearch/mar12b` | Run 2: ablations + overnight autonomous session + docs | 94 |

## Files Added in This Fork

| File | Description |
|------|-------------|
| `docs/RTX5090-EXPERIMENTS.md` | This overview |
| `docs/environment.md` | Technical environment reference |
| `docs/post-draft.md` | Article draft |
| `docs/plot_results.py` | Visualization generator |
| `docs/*.png` | Experiment charts |
| `lab-journal.md` | Full lab journal (94 experiments, contribution map, Graveyard of Glorious Failures) |
| `results.tsv` | Raw experiment data (run 2; run 1 data in plot_results.py) |
| `program.md` | Modified agent instructions (3-phase research protocol) |

## FA3 → FlexAttention Migration

Flash Attention 3 has no Blackwell (sm_120) kernel. We replaced it with PyTorch's built-in FlexAttention:

- `from torch.nn.attention.flex_attention import flex_attention, create_block_mask`
- Tensor layout change: `(B, T, H, D)` → `(B, H, T, D)` (transpose before/after)
- Precomputed `BlockMask` objects via `create_block_mask()` for sliding window + causal masking
- ~20 line change, no external dependencies

This is the first obstacle any Blackwell GPU user will hit with autoresearch.

## Optimal Config for 24GB VRAM

```
DEPTH = 4                    # (H100 default: 8)
ASPECT_RATIO = 128           # 512-dim model
DEVICE_BATCH_SIZE = 64       # (H100 default: 128)
TOTAL_BATCH_SIZE = 2**17     # (H100 default: 2**19)
MATRIX_LR = 0.07
EMBEDDING_LR = 1.0
UNEMBEDDING_LR = 0.008
WEIGHT_DECAY = 0.0
FINAL_LR_FRAC = 0.1
WINDOW_PATTERN = "SSSL"      # short windows = 1/8 context (256 tokens)
```

Peak VRAM: ~12.5 GB (well within 24 GB limit).
