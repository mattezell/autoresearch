# Autonomous AI Research While You Sleep: Setting Up Karpathy's Autoresearch

*Draft for thenewguard.ai*

---

What if you could hand your GPU to an AI agent, go to sleep, and wake up to 100 completed ML experiments — each one an autonomous attempt to improve a language model? That's the premise of [autoresearch](https://github.com/karpathy/autoresearch), a project from Andrej Karpathy that turns an AI coding agent into an autonomous ML researcher.

We set it up on a consumer laptop GPU to see what happens when you let Claude loose on neural network architecture search.

## The Concept

Autoresearch is deliberately simple. Three files:

- **`prepare.py`** — Downloads training data, trains a tokenizer. Run once, never touch again.
- **`train.py`** — A complete GPT model, optimizer, and training loop in a single file. This is the only file the AI agent modifies.
- **`program.md`** — Instructions for the agent. This is what *you* iterate on — your "research org code."

The agent enters an infinite loop: modify `train.py` → train for exactly 5 minutes → check if validation loss improved → keep or discard → repeat. The fixed time budget means every experiment is directly comparable regardless of what the agent changes — model size, architecture, optimizer, anything.

The metric is **val_bpb** (validation bits per byte). Lower is better. It's vocab-size-independent, so even if the agent changes the tokenizer interaction, results remain comparable.

## Our Setup

We're running this on hardware Karpathy didn't explicitly target:

- **GPU**: NVIDIA RTX 5090 Laptop (24GB VRAM, Blackwell architecture)
- **Environment**: WSL2 on Windows
- **Agent**: Claude Code

The original project was built for H100 (80GB VRAM). Running on 24GB means we need to tune down the defaults — smaller model depth, smaller batch sizes — but the autoresearch framework handles this gracefully since the 5-minute time budget normalizes everything to your hardware.

## The Setup Process

Getting running is straightforward:

```bash
uv sync                  # install dependencies
uv run prepare.py        # download data + train tokenizer (~2 min)
uv run train.py          # baseline run (~5 min)
```

The interesting part is what comes next. You point Claude at `program.md` and it takes over — creating a git branch, establishing a baseline, then iterating autonomously. Each experiment gets a git commit. Improvements advance the branch; failures get reverted. A `results.tsv` file accumulates the full history.

## The First Obstacle: Flash Attention 3 Doesn't Support Blackwell

Our first surprise came before any training happened. The code uses Flash Attention 3 via Hugging Face's `kernels` package, and FA3 simply has no compiled kernel for Blackwell (sm_120). It was built for Hopper (sm_90).

The fix: swap in PyTorch's built-in FlexAttention (`torch.nn.attention.flex_attention`), which supports sliding window + causal masking natively and compiles well. The change was ~20 lines — replace the FA3 call with FlexAttention, transpose tensors from `(B, T, H, D)` to `(B, H, T, D)`, and precompute block masks. No external dependencies needed.

This is exactly the kind of problem a consumer GPU runner will hit that an H100 user never sees.

## Finding the Right Config

With 24GB VRAM instead of 80GB, we needed to tune the hyperparameters. We ran six configurations systematically:

| Config | val_bpb | VRAM | Steps | Verdict |
|--------|---------|------|-------|---------|
| DEPTH=4, batch=16 | 1.177 | 1.9 GB | 2,159 | GPU underutilized |
| DEPTH=8, batch=64 | 1.972 | 22.8 GB | 23 | 13 min compile overhead |
| DEPTH=6, batch=32 | 1.197 | 7.0 GB | 513 | Decent but fewer steps |
| DEPTH=4, batch=64 | **1.141** | **7.2 GB** | **2,215** | **Best** |

The key insight: on a 5-minute budget with a smaller GPU, **more optimizer steps beats a bigger model**. DEPTH=4 with a batch size that keeps the GPU busy — without wasting time on gradient accumulation — gave the best result. We landed on exactly 1 gradient accumulation step (DEVICE_BATCH_SIZE=64 * SEQ_LEN=2048 = TOTAL_BATCH_SIZE).

Our baseline: **val_bpb 1.141** with 11.5M parameters, using 7.2 GB of 24 GB available. For reference, the H100 baseline is ~0.998 with 50.3M parameters — so we're paying about 0.14 bpb for having 3.3x fewer VRAM.

## First Experiment Run: 33 Experiments in ~3 Hours

We kicked off the autonomous loop and let Claude run. Here's what happened across 33 experiments:

**6 kept, 27 discarded.** Final val_bpb: **1.1001** (3.5% improvement over our 1.1396 baseline).

The kept changes, in order:
1. **Wider model** (ASPECT_RATIO 64→128): 512-dim model with 4 heads. Biggest single win.
2. **Higher Muon LR** (0.04→0.06): Faster matrix parameter updates.
3. **Higher embedding LR** (0.6→1.0): Faster token embedding learning.
4. **Higher unembedding LR** (0.004→0.008): Faster lm_head adaptation.
5. **Stronger x0 residual** (init 0.1→0.2): More initial embedding signal in residual stream.

What *didn't* work was more interesting:
- **Deeper models** (DEPTH=5 or 6): More layers = fewer steps in 5 minutes. The speed-quality trade-off consistently favored the shallower, faster model.
- **SwiGLU activation**: Worse than the existing ReLU-squared, despite being the standard in production LLMs like LLaMA.
- **Removing QK-normalization**: Catastrophic. val_bpb jumped from 1.10 to 1.13.
- **Removing value embeddings**: -0.018 bpb. The ResFormer-style value residual is earning its keep even at 4 layers.
- **GQA (grouped-query attention)**: Saved params and memory but quality dropped.
- **Reducing Muon's polar express iterations** (5→3): Faster optimizer, but the orthogonalization quality matters too much.

The pattern that emerged: on a constrained time budget, **the fastest path to low val_bpb is learning rate tuning + model width, not architectural novelty**. Every structural change that added computation (more layers, wider MLP, more heads) lost to the baseline because it reduced the number of optimizer steps.

<!-- TODO: Add overnight autonomous run results -->

## What Makes This Interesting

The meta-layer is what stands out. You're not writing Python to train a model. You're writing *English* — the `program.md` file — to program a research organization. The agent's quality of experimentation depends on how well you've written those instructions. It's prompt engineering applied to research methodology.

There's also something revealing about watching an AI agent do ML research. It doesn't get attached to ideas. It doesn't spend three days debugging a clever approach that's fundamentally flawed. It tries something, measures the result, and moves on. The 5-minute time budget enforces this discipline ruthlessly.

Running on a consumer GPU rather than an H100 adds another dimension. The agent has to find architectures that work well in a much tighter VRAM budget. Whether that leads to different research directions than what works on 80GB is an open question we'll be tracking.

<!-- TODO: Add reflections from actual overnight run experience -->
<!-- TODO: Add comparison of agent vs human intuition on what changes helped -->

---

*We'll update this post with results as our experiments progress. The full experiment logs and code modifications will be available in our repository.*
