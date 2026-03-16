# Autonomous AI Research While You Sleep: 127 Experiments on a Laptop GPU

*Draft for thenewguard.ai*

---

What if you could hand your GPU to an AI agent, go to sleep, and wake up to 100 completed ML experiments — each one an autonomous attempt to improve a language model? That's the premise of [autoresearch](https://github.com/karpathy/autoresearch), a project from Andrej Karpathy that turns an AI coding agent into an autonomous ML researcher.

We set it up on a consumer laptop GPU, ran 127 experiments across two sessions, and discovered something that surprised us: the AI agent's biggest breakthrough came not from any clever architecture change, but from making the model's attention *cheaper*.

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
- **Agent**: Claude Code (Claude Opus)

The original project was built for H100 (80GB VRAM). Running on 24GB means we need to tune down the defaults — smaller model depth, smaller batch sizes — but the autoresearch framework handles this gracefully since the 5-minute time budget normalizes everything to your hardware.

## The First Obstacle: Flash Attention 3 Doesn't Support Blackwell

Our first surprise came before any training happened. The code uses Flash Attention 3 via Hugging Face's `kernels` package, and FA3 simply has no compiled kernel for Blackwell (sm_120). It was built for Hopper (sm_90).

The fix: swap in PyTorch's built-in FlexAttention (`torch.nn.attention.flex_attention`), which supports sliding window + causal masking natively and compiles well. The change was ~20 lines — replace the FA3 call with FlexAttention, transpose tensors from `(B, T, H, D)` to `(B, H, T, D)`, and precompute block masks. No external dependencies needed.

This is exactly the kind of problem a consumer GPU runner will hit that an H100 user never sees.

## Finding the Right Config

With 24GB VRAM instead of 80GB, we needed to find the right model size. We ran six configurations systematically:

| Config | val_bpb | VRAM | Steps | Verdict |
|--------|---------|------|-------|---------|
| DEPTH=4, batch=16 | 1.177 | 1.9 GB | 2,159 | GPU underutilized |
| DEPTH=8, batch=64 | 1.972 | 22.8 GB | 23 | 13 min compile overhead |
| DEPTH=6, batch=32 | 1.197 | 7.0 GB | 513 | Decent but fewer steps |
| DEPTH=4, batch=64 | **1.141** | **7.2 GB** | **2,215** | **Best** |

The key insight: on a 5-minute budget with a smaller GPU, **more optimizer steps beats a bigger model**. DEPTH=4 with a batch size that keeps the GPU busy — without wasting time on gradient accumulation — gave the best result.

Our baseline: **val_bpb 1.141** with 11.5M parameters, using 7.2 GB of 24 GB available. For reference, the H100 baseline is ~0.998 with 50.3M parameters — so we're paying about 0.14 bpb for having 3.3x less VRAM.

## Run 1: 33 Experiments in ~3 Hours

We kicked off the autonomous loop and let Claude run. Here's what happened across 33 experiments:

**7 kept, 26 discarded.** Final val_bpb: **1.1001** (3.5% improvement over our 1.1396 baseline).

The kept changes, in order:
1. **Wider model** (256→512 dim): Biggest single win.
2. **Higher Muon LR** (0.04→0.06): Faster matrix parameter updates.
3. **Higher embedding LR** (0.6→1.0): Faster token embedding learning.
4. **Higher unembedding LR** (0.004→0.008): Faster output head adaptation.
5. **Stronger x0 residual** (init 0.1→0.2): More initial embedding signal in the residual stream.

What *didn't* work was more interesting:
- **Deeper models** (DEPTH=5 or 6): More layers = fewer steps in 5 minutes.
- **SwiGLU activation**: Worse than ReLU-squared, despite being the standard in LLaMA and GPT-4.
- **Removing QK-normalization**: Catastrophic (+0.023 bpb).
- **GQA (grouped-query attention)**: Saved memory but lost quality.

The pattern: on a constrained time budget, **the fastest path to low val_bpb is learning rate tuning + model width, not architectural novelty**. Every structural change that added computation lost because it reduced the number of optimizer steps.

## Run 2: The Overnight Session (94 More Experiments)

We rewrote `program.md` with three research phases — systematic ablations, targeted mutations from the ML literature, and a "mad science" phase — then kicked off a fresh Claude session and went to sleep.

The agent ran 94 experiments autonomously. Here's the arc:

### Phase 1: Ablation (Understanding the Architecture)

The agent systematically removed each component of the model to build a contribution map:

| Component | Impact when removed | Verdict |
|-----------|-------------------|---------|
| **Muon optimizer** | +0.171 bpb | CRITICAL — never touch |
| **QK-normalization** | +0.023 bpb | Very important |
| **ReLU-squared** (vs GELU) | +0.017 bpb | Important — sparsity helps |
| **Value embeddings** | +0.012 bpb | Moderate |
| **Logit soft-capping** | +0.008 bpb | Moderate |
| **x0 residual stream** | +0.008 bpb | Moderate |
| **Sliding window pattern** | +0.004 bpb | Negligible at DEPTH=4 |

Muon's contribution (+0.171) was larger than everything else *combined*. Replacing it with vanilla AdamW was like replacing a Formula 1 engine with a lawnmower.

### Phase 2: The Plateau

Armed with the contribution map, the agent tried targeted alternatives: SwiGLU, MoE, weight tying, PaLM-style parallel attention, DenseNet residuals, warm restarts, label smoothing, differential attention. It also fine-tuned every hyperparameter knob.

Two small wins emerged:
- **Zero weight decay** (1.1084 → 1.1052): On a 5-minute training run with effectively infinite data, regularization is pure tax.
- **MATRIX_LR=0.07 + FINAL_LR_FRAC=0.1** (1.1052 → 1.1045): Incremental LR tuning.

But mostly? Nothing worked. The agent ran ~60 experiments that landed within ±0.005 of the baseline. Then it ran a seed test — same config, different random seed — and discovered the noise floor was **0.005 bpb**. Most of its "near-miss" experiments were statistically indistinguishable from random chance.

As the agent's own retrospective put it: *"Much of Phase 1-2's 'analysis' was reading tea leaves in noise."*

### Phase 3: The Breakthrough Nobody Expected

After the plateau, the agent started exploring attention window sizes. The model uses a sliding window pattern — 3 "short" layers with limited context, 1 "long" layer with full context. The default short window was half the context (1024 tokens out of 2048).

The agent tried *bigger* windows first. They were slower (more compute per step) and didn't help. Then it tried something counterintuitive: *smaller* windows.

| Window size | val_bpb | Steps | Result |
|-------------|---------|-------|--------|
| 3/4 context (1536) | 1.1090 | 917 | Slower, worse |
| 1/2 context (1024) | 1.1124 | 970 | Original default |
| **1/4 context (512)** | **1.1015** | **1014** | **Breakthrough** |
| **1/8 context (256)** | **1.0985** | **1049** | **New best** |
| 1/16 context (128) | 1.0989 | 1072 | Too narrow |

Reducing the short-layer windows from 1/2 to 1/8 of context gave the **single biggest improvement of the entire project**: -0.006 bpb in two experiments. The previous 60 experiments had produced a combined improvement of 0.003.

Why? Smaller attention windows are cheaper to compute. Cheaper attention = more training steps in 5 minutes. More steps = better model. The early layers don't need to see 1024 tokens — 256 tokens (roughly a paragraph) is enough for local feature extraction. The final full-context layer handles global integration.

This also revealed something subtle: the optimization made the MLP (not attention) the new compute bottleneck. Before short windows, shrinking the MLP saved zero steps. After short windows, shrinking it saved 10%. The agent didn't notice this bottleneck shift in real time — it only became apparent when reviewing experiments afterward.

## The Final Tally

**127 experiments. 8 global improvements. val_bpb: 1.1396 → 1.0985 (3.6%).**

![Combined results](combined_results.png)

Every improvement followed the same principle: **on a fixed time budget, speed is quality.** Wider model (faster than deeper), higher learning rates (faster convergence), zero weight decay (less wasted computation), shorter attention windows (faster attention). The model doesn't need to be big or see lots of context. It needs to take as many optimizer steps as possible in 5 minutes.

## What the Agent Got Wrong

Watching an AI agent do ML research is revealing not just for what it discovers, but for what it *doesn't* do.

**It abandoned ambitious experiments.** Twice the agent planned complex architectural changes — weight sharing between layers and differential attention — then quietly pivoted to safe hyperparameter tweaks when it saw the implementation complexity. Whether this is pragmatism (quick feedback loops beat risky bets) or a missed opportunity is an open question.

**It only paused to think once.** In 94 overnight experiments, the agent explicitly stopped to review patterns before its next experiment exactly one time. The rest was pure experiment-loop grinding. It also ran 44 experiments without writing in its lab journal — something it later described as "doing a science fair project and only turning in the data table."

**It didn't notice second-order effects.** The compute bottleneck shift (attention → MLP after short windows) was invisible to the agent in real time. A human researcher who understood GPU compute profiles would likely have predicted this.

**It kept a result below its own noise floor.** The agent discovered that run-to-run variance was ~0.005 bpb, then proceeded to keep a zero-weight-decay result that improved by only 0.003. Not wrong exactly — but not the rigorous threshold it claimed to have learned.

## What Makes This Interesting

The meta-layer is what stands out. You're not writing Python to train a model. You're writing *English* — the `program.md` file — to program a research organization. The quality of the agent's experimentation depends on how well you've written those instructions. It's prompt engineering applied to research methodology.

There's also something revealing about the findings themselves. The ML research playbook — SwiGLU, GQA, MoE, parallel attention, warm restarts — *all* made things worse in this regime. These techniques optimize for longer training, bigger models, and distributed setups. At 5 minutes on a single consumer GPU, the overhead they add always outweighs the benefits. The winning strategy was almost embarrassingly simple: make the model do more steps per minute.

Running on a consumer GPU rather than an H100 forced a completely different optimization landscape. On an H100 with 80GB and 5 minutes, you'd use a much bigger model and batch size — the "speed vs capacity" tradeoff would land in a different place. Our constraints produced findings that might not emerge in a cloud-GPU research setting.

And the agent's biggest breakthrough — shorter attention windows — is arguably a genuine micro-finding: **early transformer layers don't need wide context windows when you have a full-context final layer.** The local feature extraction in early layers works fine with paragraph-length windows. Whether this generalizes beyond our specific setup (4-layer GPT, 5-minute budget, 24GB VRAM) is worth investigating.

---

*All experiment logs, code modifications, and the full lab journal are available in our repository. The agent's lab journal — including the "Graveyard of Glorious Failures" — makes for entertaining reading on its own.*
