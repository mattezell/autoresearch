# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Autoresearch: an autonomous AI research loop for LLM pretraining. An AI agent iteratively modifies `train.py`, runs 5-minute training experiments on a single GPU, and keeps or discards changes based on val_bpb (validation bits per byte, lower is better). Derived from [nanochat](https://github.com/karpathy/nanochat).

## Commands

```bash
uv sync                    # install dependencies
uv run prepare.py          # one-time data download + tokenizer training (~2 min)
uv run train.py            # run a single training experiment (~5 min wall clock)
uv run train.py > run.log 2>&1   # run with output redirected (used in experiment loop)
grep "^val_bpb:\|^peak_vram_mb:" run.log   # extract key metrics from a run
```

## Three Files That Matter

- **`prepare.py`** — Read-only. Constants (`MAX_SEQ_LEN=2048`, `TIME_BUDGET=300`, `EVAL_TOKENS`), data download, BPE tokenizer training, dataloader (`make_dataloader`), and the fixed evaluation function (`evaluate_bpb`). Do not modify.
- **`train.py`** — The only file the agent edits. Contains the full GPT model, MuonAdamW optimizer, hyperparameters, and training loop. Everything is fair game.
- **`program.md`** — Agent instructions. Describes the setup procedure and autonomous experiment loop. Edited by the human, not the agent.

## Architecture of train.py

**Model (GPT):** Transformer with RMSNorm, rotary embeddings, Flash Attention 3, ReLU-squared MLP, value embeddings (ResFormer-style on alternating layers with learned gating), per-layer residual/x0 lambdas, and logit soft-capping at 15. Sliding window attention pattern (`SSSL` = 3 short + 1 long per cycle, last layer always long). Model dimensions derived from `DEPTH * ASPECT_RATIO`, rounded up to `HEAD_DIM` multiples.

**Optimizer (MuonAdamW):** Combined optimizer — Muon (with polar express orthogonalization and NorMuon variance reduction) for 2D matrix parameters, AdamW for embeddings/unembeddings/scalars. Learning rates scaled by `1/sqrt(d_model/768)`. Both step functions are `torch.compile`d.

**Training loop:** Time-budget based (not epoch-based). First 10 steps are warmup (excluded from time accounting to skip compilation overhead). LR schedule: warmup → constant → cosine warmdown. Gradient accumulation to reach `TOTAL_BATCH_SIZE`. Fast-fails on NaN or loss > 100.

## Experiment Loop Protocol (from program.md)

1. Create branch `autoresearch/<tag>`, establish baseline by running unmodified `train.py`
2. Log results to `results.tsv` (tab-separated: commit, val_bpb, memory_gb, status, description) — kept untracked
3. Loop: modify `train.py` → commit → run → if val_bpb improved keep, else `git reset` → repeat
4. Never pause to ask the human; run autonomously until manually stopped

## Key Constraints

- Only `train.py` may be modified; `prepare.py` is read-only
- No new dependencies beyond what's in `pyproject.toml`
- Training always runs for exactly 5 minutes (wall clock); kill runs exceeding 10 minutes
- Data cached at `~/.cache/autoresearch/`
- Requires single NVIDIA GPU (Flash Attention 3; Hopper-optimized path for H100)

## This Machine

RTX 5090 Laptop GPU (24GB VRAM, Blackwell sm_120), WSL2, Python 3.12.3. Default H100 config will OOM — must reduce `DEPTH`, `DEVICE_BATCH_SIZE`, and `TOTAL_BATCH_SIZE`. See `docs/environment.md` for full tuning details.

## Documentation Maintenance

Two living documents in `docs/` must be kept up to date as work progresses:

### `docs/environment.md` — Technical Environment Design Document
Personal reference for the autoresearch setup on this machine. Update when:
- Hardware or software versions change
- New tuning parameters are discovered (e.g., optimal DEPTH/batch size for 24GB)
- Known issues are resolved or new ones found (e.g., FA3 Blackwell compatibility)
- Baseline metrics are established or improved
- Any environment configuration changes

### `docs/post-draft.md` — Post Draft for thenewguard.ai
Overview of the project, setup process, and ongoing experiences. Update when:
- Initial baseline results are obtained (fill in the results section)
- An overnight/autonomous run completes (add experiment summary, notable discoveries)
- Interesting agent behaviors are observed (what it tried, what worked, surprises)
- Reflections on consumer GPU vs H100 experience emerge
- The post has `<!-- TODO -->` markers indicating sections awaiting real data

**When performing experiments or setup work, proactively update both docs with findings.** Don't wait to be asked — if you produce a result, record it.
