# Autoresearch Environment Design Document

Technical reference for the autoresearch setup on this machine.

## Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU |
| VRAM | 24 GB |
| GPU Architecture | Blackwell (sm_120) |
| OS | WSL2 on Windows (Linux 6.6.87.1-microsoft-standard-WSL2) |
| Machine | LEGION5090 |

## Software Stack

| Component | Version |
|-----------|---------|
| Python | 3.12.3 |
| uv | 0.7.18 |
| PyTorch | 2.9.1 (CUDA 12.8) |
| Attention | FlexAttention (`torch.nn.attention.flex_attention`) — replaced FA3 |

## Flash Attention 3 → FlexAttention Migration

**FA3 does not work on Blackwell (sm_120).** Both `varunneal/flash-attention-3` (Hopper-only) and `kernels-community/flash-attn3` fail with "no kernel image is available for execution on the device."

**Solution**: Replaced FA3 with PyTorch's built-in FlexAttention, which:
- Supports sliding window + causal masking natively via `mask_mod` functions
- Requires `(B, H, T, D)` tensor layout (FA3 used `(B, T, H, D)`) — transpose before/after
- Precomputes `BlockMask` objects per unique window size via `create_block_mask()`
- Performs well under `torch.compile` (already applied to the model)
- No additional dependencies needed

Key code changes in `train.py`:
- Import: `from torch.nn.attention.flex_attention import flex_attention, create_block_mask`
- Removed: `from kernels import get_kernel` and FA3 setup
- Added: `GPT.create_block_masks()` method, called after `model.init_weights()`
- Updated: `CausalSelfAttention.forward()` with transpose and `flex_attention()` call

## RTX 5090 vs H100 Considerations

Autoresearch was built for H100 (80GB VRAM, Hopper sm_90). Running on the RTX 5090 Laptop (24GB VRAM, Blackwell sm_120) has implications:

- **VRAM**: 24GB vs 80GB. The default H100 config (`DEPTH=8`, `DEVICE_BATCH_SIZE=128`) uses ~45GB. Must tune down.
- **MFU reporting**: The code hardcodes `H100_BF16_PEAK_FLOPS = 989.5e12`. MFU % will be inaccurately low (cosmetic only, doesn't affect training).
- **Time budget**: Fixed 5 minutes regardless of hardware. Fewer tokens processed per run due to lower throughput, but results are valid for this machine.

## Optimal Configuration for 24GB VRAM

Determined through systematic testing (2026-03-12):

| Parameter | H100 Default | **RTX 5090 Optimal** | Notes |
|-----------|-------------|----------------------|-------|
| `DEPTH` | 8 | **4** | Smaller model = more steps in 5 min |
| `DEVICE_BATCH_SIZE` | 128 | **64** | Good GPU utilization at 7.2GB VRAM |
| `TOTAL_BATCH_SIZE` | 2^19 (~524K) | **2^17 (~131K)** | = 1 grad accum step (no overhead) |
| `WINDOW_PATTERN` | "SSSL" | "SSSL" | Kept default, works fine with FlexAttention |

### Tuning Results Summary

| Config | val_bpb | VRAM (MB) | Steps | Tokens (M) | Notes |
|--------|---------|-----------|-------|------------|-------|
| D=4, B=16, T=2^17 | 1.177 | 1,932 | 2,159 | 283 | First working run, underutilized GPU |
| D=8, B=64, T=2^18 | 1.972 | 22,806 | 23 | 6 | torch.compile overhead dominated (13 min startup) |
| D=6, B=32, T=2^18 | 1.197 | 7,033 | 513 | 135 | Reasonable but fewer steps than D=4 |
| D=6, B=32, T=2^19 | 1.274 | 7,031 | 263 | 138 | Larger batch = fewer steps = worse |
| D=4, B=64, T=2^19 | 1.203 | 7,275 | 575 | 302 | More tokens but fewer optimizer steps |
| **D=4, B=64, T=2^17** | **1.141** | **7,243** | **2,215** | **290** | **Best: good GPU util + max steps** |

**Key insight**: On this hardware, more optimizer steps matters more than larger models or bigger batches. The sweet spot is DEVICE_BATCH_SIZE=64 (good GPU utilization, 7.2GB) with TOTAL_BATCH_SIZE=2^17 (exactly 1 grad accum step, maximizing steps per 5 minutes).

## Baseline & Best Result

**Initial baseline** (tuned for hardware, default hyperparams):
- val_bpb: 1.1396, peak_vram: 7,243 MB, 11.5M params, 2,215 steps

**Best after 33 experiments** (autoresearch/mar12 branch):
- **val_bpb: 1.1001** (3.5% improvement)
- peak_vram: 12,473 MB, 33.5M params, ~1,060 steps
- Config: DEPTH=4, ASPECT_RATIO=128 (512 dim), DEVICE_BATCH_SIZE=64, TOTAL_BATCH_SIZE=2^17
- LR tuning: MATRIX_LR=0.06, EMBEDDING_LR=1.0, UNEMBEDDING_LR=0.008
- Compare: H100 baseline is ~0.998 with 50.3M params

## Data & Cache

- Cache directory: `~/.cache/autoresearch/`
- Data: Parquet shards from `karpathy/climbmix-400b-shuffle` on HuggingFace
- Tokenizer: BPE trained via `rustbpe`, stored as tiktoken pickle
- Validation: pinned shard (shard_06542)
- Default download: 10 training shards + 1 val shard (~2 min)

## Setup Sequence

```bash
# 1. Install dependencies
uv sync

# 2. Download data and train tokenizer (one-time)
uv run prepare.py

# 3. Run baseline (config already tuned for this machine)
uv run train.py
```

## Autonomous Experiment Loop

```bash
# Start an experiment run
git checkout -b autoresearch/<tag>
# Agent takes over from here — see program.md for full protocol
```

Each experiment:
1. Agent modifies `train.py`
2. `uv run train.py > run.log 2>&1`
3. Extract: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
4. If val_bpb improved → keep commit; otherwise → `git reset`
5. Log to `results.tsv` (untracked)

## Key Metrics

- **val_bpb** (validation bits per byte): Primary metric. Lower is better. Vocab-size-independent.
- **peak_vram_mb**: Must stay under ~23,000 MB to avoid OOM on this GPU.
- **mfu_percent**: Model FLOPs utilization. Inaccurate on this hardware (calculated against H100 peak).

## Known Issues / Resolved

- [x] ~~FA3 Blackwell (sm_120) compatibility~~ — **Resolved**: replaced with FlexAttention
- [x] ~~Baseline val_bpb~~ — **Established**: 1.1407
- [x] ~~Optimal DEPTH/batch size for 24GB VRAM~~ — **Found**: D=4, B=64, T=2^17
- [ ] WSL2 GPU memory overhead — minimal impact observed (7.2GB usage well within 24GB)
- [ ] MFU calculation uses H100 peak FLOPS — cosmetic issue only
