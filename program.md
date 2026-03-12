# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
   - `docs/environment.md` — hardware constraints, previous tuning results, known issues for this machine.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Initialize lab-journal.md**: Create `lab-journal.md` (see Lab Journal section below).
7. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Hardware constraints

This machine has an **RTX 5090 Laptop GPU (24GB VRAM, Blackwell sm_120)**. Key things to know:
- Flash Attention 3 does NOT work on this GPU. The code already uses FlexAttention instead.
- Peak VRAM must stay under ~23,000 MB. The current config uses ~12.5 GB — there's headroom.
- `torch.compile` warmup takes significant time for new model shapes. If you make the model dramatically larger, the first run will spend minutes just compiling, leaving little time for actual training. Factor this in.
- MFU % is calculated against H100 peak FLOPS, so the number will be inaccurately low. Ignore it.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but must stay under 23 GB.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Research phases

Your experiments should follow three phases. You MUST progress through them — do not spend the entire run in Phase 1.

### Phase 1: Understand the landscape (experiments 1–10)

**Goal: Systematic ablation. Understand what each component contributes.**

For the major architectural components in the current model, run an ablation — remove or simplify it and measure the damage. Components to investigate:

- Value embeddings (the ResFormer-style VE with learned gating)
- The x0 residual stream (x0_lambdas mixing initial embeddings back in)
- QK-normalization after rotary embeddings
- The sliding window attention pattern (SSSL vs all-long)
- The logit soft-capping (tanh at 15)
- The ReLU-squared activation (vs alternatives)
- The Muon optimizer for matrix params (vs AdamW for everything)

For each ablation, record in your lab journal: what you removed, how much it hurt (or helped!), and what this tells you about the architecture. By the end of Phase 1 you should have a **contribution map** — a ranked list of what matters most.

### Phase 2: Targeted mutations (experiments 11–25)

**Goal: For the components that matter most (from Phase 1), try alternatives.**

Now that you know what's load-bearing, try replacing those components with alternatives from the ML research literature:

- **Attention variants**: Differential attention (subtract two attention maps), multi-scale attention (different head dims per head), linear attention approximations
- **Activation functions**: GELU, SwiGLU, squared-ReLU variants, Mish — but also weird ones: sin activation, learnable activations
- **Normalization**: LayerNorm vs RMSNorm, pre-norm vs post-norm, normalization-free approaches
- **Positional encoding**: ALiBi instead of RoPE, relative position bias, NoPE (no positional encoding at all)
- **Residual connections**: DenseNet-style (connect all previous layers), highway networks, stochastic depth
- **Mixture of Experts**: Replace the single MLP with 2-4 small expert MLPs + a router. This is a big change but potentially high reward — MoE can dramatically improve quality per FLOP.

Also try **combinations** of near-miss experiments from Phase 1. Two things that individually don't help sometimes help together.

### Phase 3: Mad science (experiments 26+)

**Goal: Swing for the fences. Structural novelty. Things that shouldn't work but might.**

The conservative phase is over. Every experiment in Phase 3 must be a **structural change to the computation graph**, not a hyperparameter tweak. If you can describe the change in under 10 words, it's too boring.

Ideas to draw from (but don't limit yourself to these):
- **Weight sharing**: Tie weights between layers (use the same block 4 times). Dramatically fewer params, more steps per 5 min.
- **Progressive growing**: Start with 2 layers, add a 3rd at 40% through training, add a 4th at 70%. Faster early training, deeper final model.
- **Auxiliary losses**: Add a prediction head at an intermediate layer. Force earlier layers to be useful on their own.
- **Sparse attention patterns**: Random sparse masks, local+global hybrid, dilated attention
- **Hybrid architectures**: Replace 1-2 attention layers with a simple convolution or MLP-mixer style layer. Does the model even need attention at every layer?
- **Curriculum strategies**: Train on shorter sequences first, increase to full length partway through. Or start with a smaller model and grow it.
- **Extreme ideas**: Train two small models and ensemble them. Use a tiny "draft" model to pre-filter tokens. Reverse the layer order halfway through training. Whatever you can think of.

**If you're not occasionally crashing, you're not thinking big enough.** A crash from an ambitious idea is worth more than a 0.001 improvement from tweaking a learning rate.

## Lab journal

Maintain a file called `lab-journal.md` (untracked, like results.tsv) with running commentary on your experiments. This is NOT a dry log — it's your scientific notebook. For each experiment, write:

1. **Hypothesis**: What you expect to happen and why
2. **Result**: What actually happened
3. **Interpretation**: What this tells you about the model/training dynamics
4. **Next idea**: What this result makes you want to try next

Also maintain a **"Graveyard of Glorious Failures"** section at the bottom — your wildest ideas that crashed and burned, with a one-line eulogy for each. Examples:
- *"Replaced all attention with random projections. The model had the linguistic sophistication of a random number generator. RIP."*
- *"Tried to implement MoE with 8 experts. OOM'd so hard the GPU filed a restraining order."*

The lab journal is the most important output of this run besides the code itself. A human will read it to understand your research process. Make it engaging.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Decide which phase you're in and pick an experiment accordingly
3. Tune `train.py` with an experimental idea by directly hacking the code
4. git commit
5. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
6. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
7. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
8. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
9. Update the lab journal with hypothesis, result, interpretation, and next idea
10. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
11. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, add it to the Graveyard in your lab journal, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read your lab journal for patterns, try combining previous near-misses, try more radical ideas from Phase 3. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
