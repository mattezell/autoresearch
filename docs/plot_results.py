"""Generate experiment result visualizations for autoresearch.

Covers both experiment runs:
- mar12: 33 experiments (initial tuning + LR optimization)
- mar12b: 93 experiments (ablations + overnight autonomous run)
"""
import csv
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ============================================================
# DATA: Combine both experiment runs
# ============================================================

# Run 1: mar12 (33 experiments, hardcoded — results.tsv was overwritten by run 2)
mar12 = [
    ("baseline", 1.139618, 7.1, "keep", "Baseline (D=4, B=64)"),
    ("exp1", 1.115022, 9.6, "keep", "Wider model (384 dim)"),
    ("exp2", 1.109353, 12.2, "keep", "Wider model (512 dim)"),
    ("exp3", 1.111612, 14.8, "discard", "Even wider (640 dim)"),
    ("exp4", 1.112186, 18.0, "discard", "Deeper (DEPTH=5)"),
    ("exp5", 1.111251, 12.2, "discard", "All full attention"),
    ("exp6", 1.103719, 12.2, "keep", "Higher Muon LR (0.06)"),
    ("exp7", 1.109997, 12.2, "discard", "Muon LR too high"),
    ("exp8", 1.102514, 12.2, "keep", "Higher embedding LR"),
    ("exp9", 1.103607, 12.2, "discard", "Add warmup"),
    ("exp10", 1.105961, 11.2, "discard", "Smaller MLP (3x)"),
    ("exp11", 1.109160, 12.2, "discard", "More heads (8)"),
    ("exp12", 1.110212, 12.3, "discard", "SwiGLU activation"),
    ("exp13", 1.106860, 12.2, "discard", "Shorter warmdown"),
    ("exp14", 1.107977, 12.2, "discard", "Higher softcap"),
    ("exp15", 1.108365, 12.2, "discard", "More weight decay"),
    ("exp16", 1.118093, 11.9, "discard", "Remove value embeds"),
    ("exp17", 1.100417, 12.2, "keep", "Higher unembedding LR"),
    ("exp18", 1.100729, 12.2, "discard", "Longer warmdown"),
    ("exp19", 1.100068, 12.2, "keep", "Stronger x0 residual"),
    ("exp20", 1.101252, 12.2, "discard", "Higher scalar LR"),
    ("exp21", 1.102641, 12.2, "discard", "Higher Adam beta1"),
    ("exp22", 1.102258, 12.5, "discard", "VE on all layers"),
    ("exp23", 1.108012, 12.2, "discard", "Smaller VE gate"),
    ("exp24", 1.108591, 12.2, "discard", "Non-zero final LR"),
    ("exp25", 1.110865, 11.3, "discard", "GQA (2 KV heads)"),
    ("exp26", 1.130339, 11.2, "discard", "Remove QK-norm"),
    ("exp27", 1.113903, 6.2, "discard", "Smaller batch"),
    ("exp28", 1.686544, 24.1, "discard", "Double batch (OOM)"),
    ("exp29", 1.118263, 12.2, "discard", "Fewer Muon iters"),
    ("exp30", 1.106413, 12.2, "discard", "LR rebalance"),
    ("exp31", 1.111155, 12.2, "discard", "Higher unembedding LR"),
    ("exp32", 1.104881, 12.2, "discard", "No weight decay"),
    ("exp33", 1.107806, 13.2, "discard", "Wider MLP (5x)"),
]

# Run 2: mar12b (read from results.tsv)
mar12b = []
with open('results.tsv', 'r') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        vbpb = float(row['val_bpb'])
        mem = float(row['memory_gb'])
        status = row['status']
        desc = row['description']
        mar12b.append((row['commit'], vbpb, mem, status, desc))

# Combined
all_experiments = mar12 + mar12b
n_mar12 = len(mar12)
n_total = len(all_experiments)

# Style
plt.style.use('dark_background')
KEEP_COLOR = '#00ff88'
DISCARD_COLOR = '#ff4466'
CRASH_COLOR = '#ffaa00'
BEST_COLOR = '#00ccff'
RUN2_COLOR = '#bb88ff'  # purple accent for run 2 markers
BG_COLOR = '#0d1117'
GRID_COLOR = '#21262d'

# ============================================================
# FIGURE 1: Full experiment trajectory — all 126 experiments
# ============================================================
fig, ax = plt.subplots(figsize=(18, 6.5))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

x = np.arange(n_total)
vals = [e[1] for e in all_experiments]
statuses = [e[3] for e in all_experiments]

# Track global running best (only from keeps)
running_best = []
best_so_far = float('inf')
for v, s in zip(vals, statuses):
    if s == 'keep' and v < best_so_far:
        best_so_far = v
    running_best.append(best_so_far)

# Clamp outliers for y-axis
plot_vals = [min(v, 1.20) for v in vals]

# Run separator
ax.axvline(x=n_mar12 - 0.5, color='white', linestyle='--', alpha=0.2, linewidth=1)
ax.text(n_mar12 / 2, 1.198, 'Run 1 (mar12)', ha='center', fontsize=8, color='white', alpha=0.3, fontfamily='monospace')
ax.text(n_mar12 + (n_total - n_mar12) / 2, 1.198, 'Run 2 (mar12b) — overnight autonomous', ha='center', fontsize=8, color='white', alpha=0.3, fontfamily='monospace')

# Plot discards
disc_x = [i for i, s in enumerate(statuses) if s == 'discard']
disc_v = [plot_vals[i] for i in disc_x]
ax.scatter(disc_x, disc_v, c=DISCARD_COLOR, s=30, zorder=3, label='Discarded', alpha=0.5, edgecolors='white', linewidths=0.3)

# Plot crashes
crash_x = [i for i, s in enumerate(statuses) if s == 'crash']
crash_v = [plot_vals[i] for i in crash_x]
if crash_x:
    ax.scatter(crash_x, crash_v, c=CRASH_COLOR, s=60, zorder=4, label='Crash', marker='x', linewidths=2)

# Plot keeps
keep_x = [i for i, s in enumerate(statuses) if s == 'keep']
keep_v = [plot_vals[i] for i in keep_x]
ax.scatter(keep_x, keep_v, c=KEEP_COLOR, s=60, zorder=5, label='Kept', edgecolors='white', linewidths=0.6)

# Running best line
ax.step(x, running_best, where='post', color=BEST_COLOR, linewidth=2, alpha=0.8, label='Best val_bpb', zorder=2)
ax.fill_between(x, running_best, max(running_best), step='post', alpha=0.04, color=BEST_COLOR)

# Key annotations
annotations = {
    0: ("Baseline\n1.1396", -15, 25),
    2: ("512 dim\n1.1094", 25, 20),
    19: ("x0 res\n1.1001", -35, -30),
    # mar12b indices offset by n_mar12
    n_mar12 + 22: ("WD=0\n1.1052", 25, 20),
    n_mar12 + 64: ("LR=0.07\n1.1049", -30, -25),
    n_mar12 + 82: ("Window 1/4\n1.1015", -40, 20),
    n_mar12 + 83: ("Window 1/8\n1.0985", 25, -25),
}
for idx, (text, xoff, yoff) in annotations.items():
    if idx < n_total:
        ax.annotate(text, (idx, plot_vals[idx]),
                    xytext=(xoff, yoff), textcoords='offset points',
                    fontsize=7, color='white', alpha=0.9,
                    arrowprops=dict(arrowstyle='->', color='white', alpha=0.5, lw=0.8),
                    ha='center', fontfamily='monospace')

# OOM marker (mar12 exp 28)
ax.annotate('OOM\n(1.69)', (28, 1.20),
            xytext=(0, 12), textcoords='offset points',
            fontsize=6, color=CRASH_COLOR, alpha=0.8,
            arrowprops=dict(arrowstyle='->', color=CRASH_COLOR, alpha=0.5),
            ha='center', fontfamily='monospace')

# Aux loss disasters in run 2
aux1_idx = n_mar12 + 26  # exp 27 in mar12b (aux loss 0.1)
aux2_idx = n_mar12 + 57  # exp 58 in mar12b (aux loss 0.3)
for ai in [aux1_idx, aux2_idx]:
    if ai < n_total and vals[ai] > 1.20:
        ax.annotate('aux\nloss', (ai, 1.20),
                    xytext=(0, 10), textcoords='offset points',
                    fontsize=5.5, color=CRASH_COLOR, alpha=0.6,
                    arrowprops=dict(arrowstyle='->', color=CRASH_COLOR, alpha=0.4),
                    ha='center', fontfamily='monospace')

# Noise floor band
noise_best = 1.0985
ax.axhspan(noise_best - 0.005, noise_best + 0.005, alpha=0.03, color='white')
ax.text(n_total + 1, noise_best, 'noise\nfloor\n±0.005', fontsize=6, color='white', alpha=0.3,
        va='center', fontfamily='monospace')

ax.set_xlabel('Experiment #', fontsize=11, labelpad=10)
ax.set_ylabel('val_bpb (lower is better)', fontsize=11, labelpad=10)
ax.set_title(f'Autoresearch: {n_total} Experiments on RTX 5090 Laptop (24GB)', fontsize=14, pad=15, fontweight='bold')
ax.legend(loc='upper right', framealpha=0.3, fontsize=8)
ax.set_xlim(-1, n_total + 6)
ax.set_ylim(1.085, 1.21)
ax.grid(True, alpha=0.15, color=GRID_COLOR)
ax.tick_params(colors='white', labelsize=9)

# Footer stats
n_keep = sum(1 for s in statuses if s == 'keep')
n_disc = sum(1 for s in statuses if s == 'discard')
n_crash = sum(1 for s in statuses if s == 'crash')
improvement = (1.139618 - 1.098471) / 1.139618 * 100
ax.text(0.02, 0.02,
        f'Total improvement: {improvement:.1f}%  |  {n_keep} kept / {n_disc} discarded / {n_crash} crash  |  RTX 5090 Laptop, 24GB VRAM',
        transform=ax.transAxes, fontsize=7, color='white', alpha=0.4, fontfamily='monospace')

plt.tight_layout()
plt.savefig('docs/experiment_trajectory.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/experiment_trajectory.png")

# ============================================================
# FIGURE 2: Category breakdown — expanded with run 2 findings
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10), gridspec_kw={'width_ratios': [1.4, 1]})
fig.patch.set_facecolor(BG_COLOR)

categories = {
    'Model width': [
        (1.139618, 'keep', 'Baseline (256d)'),
        (1.115022, 'keep', '384 dim'),
        (1.109353, 'keep', '512 dim'),
        (1.111612, 'discard', '640 dim'),
    ],
    'Model depth': [
        (1.109353, 'keep', '4 layers (ref)'),
        (1.112186, 'discard', '5 layers'),
        (1.122817, 'discard', '3 layers'),
    ],
    'Learning rates': [
        (1.103719, 'keep', 'Muon 0.06'),
        (1.104918, 'keep', 'Muon 0.07'),
        (1.109997, 'discard', 'Muon 0.08'),
        (1.102514, 'keep', 'Embed 1.0'),
        (1.100417, 'keep', 'Unembed 0.008'),
        (1.104532, 'keep', 'Final LR 10%'),
    ],
    'Attention windows': [
        (1.108989, 'discard', '3/4 context (1536)'),
        (1.112421, 'discard', '1/2 context (1024)'),
        (1.101540, 'keep', '1/4 context (512)'),
        (1.098471, 'keep', '1/8 context (256)'),
        (1.098907, 'discard', '1/16 context (128)'),
    ],
    'Architecture': [
        (1.110212, 'discard', 'SwiGLU'),
        (1.118093, 'discard', 'No value embeds'),
        (1.130339, 'discard', 'No QK-norm'),
        (1.134290, 'discard', 'Parallel attn+MLP'),
        (1.171915, 'discard', 'Post-norm'),
    ],
    'Regularization': [
        (1.108365, 'discard', 'WD=0.4'),
        (1.106205, 'keep', 'WD=0.05'),
        (1.105163, 'keep', 'WD=0.0'),
    ],
}

ax1.set_facecolor(BG_COLOR)
y_pos = 0
y_ticks = []
y_labels = []
for cat_name, exps in categories.items():
    for val, status, label in exps:
        color = KEEP_COLOR if status == 'keep' else DISCARD_COLOR
        ax1.barh(y_pos, val - 1.09, left=1.09, color=color, alpha=0.7, height=0.6, edgecolor='white', linewidth=0.3)
        ax1.text(val + 0.0005, y_pos, f'{val:.4f}', va='center', fontsize=8, color='white', alpha=0.8, fontfamily='monospace')
        y_ticks.append(y_pos)
        y_labels.append(label)
        y_pos += 1
    y_pos += 0.5

# Category labels on the right
y_pos = 0
for cat_name, exps in categories.items():
    mid = y_pos + (len(exps) - 1) / 2
    ax1.text(1.19, mid, cat_name, va='center', ha='left', fontsize=9, color='white',
             alpha=0.6, fontweight='bold', fontfamily='monospace')
    y_pos += len(exps) + 0.5

# Best line
ax1.axvline(x=1.098471, color=BEST_COLOR, linestyle='--', alpha=0.5, linewidth=1)
ax1.text(1.098471, -1.2, 'best: 1.0985', ha='center', fontsize=8, color=BEST_COLOR, alpha=0.7, fontfamily='monospace')

ax1.set_yticks(y_ticks)
ax1.set_yticklabels(y_labels, fontsize=9, fontfamily='monospace')
ax1.set_xlim(1.09, 1.20)
ax1.set_xlabel('val_bpb', fontsize=11, labelpad=8)
ax1.set_title('Experiments by Category', fontsize=13, pad=10, fontweight='bold')
ax1.grid(True, axis='x', alpha=0.15, color=GRID_COLOR)
ax1.tick_params(colors='white', labelsize=9)
ax1.invert_yaxis()

# Right: donut chart
ax2.set_facecolor(BG_COLOR)
sizes = [n_keep, n_disc, n_crash]
colors_pie = [KEEP_COLOR, DISCARD_COLOR, CRASH_COLOR]
labels_pie = [f'Kept ({sizes[0]})', f'Discarded ({sizes[1]})', f'Crash ({sizes[2]})']

wedges, texts, autotexts = ax2.pie(sizes, labels=labels_pie, colors=colors_pie, autopct='%1.0f%%',
                                     startangle=90, pctdistance=0.75, labeldistance=1.15,
                                     wedgeprops=dict(width=0.4, edgecolor=BG_COLOR, linewidth=2))
for t in texts:
    t.set_color('white')
    t.set_fontsize(11)
for t in autotexts:
    t.set_color('white')
    t.set_fontsize(11)
    t.set_fontweight('bold')

ax2.set_title('Experiment Outcomes', fontsize=13, pad=10, fontweight='bold', color='white')
ax2.text(0, 0, f'{n_total}\nexperiments', ha='center', va='center', fontsize=14, color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('docs/experiment_breakdown.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/experiment_breakdown.png")

# ============================================================
# FIGURE 3: The improvement journey — global keeps only
# ============================================================
fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

# Global improvement path: only experiments that set a new all-time best
global_keeps = []
best = float('inf')
for i, e in enumerate(all_experiments):
    if e[3] == 'keep' and e[1] < best:
        best = e[1]
        global_keeps.append((i, e[1], e[4]))

kept_x = [k[0] for k in global_keeps]
kept_v = [k[1] for k in global_keeps]
kept_labels = [k[2] for k in global_keeps]

# Plot the path
ax.plot(kept_x, kept_v, color=BEST_COLOR, linewidth=2.5, marker='o', markersize=10,
        markerfacecolor=KEEP_COLOR, markeredgecolor='white', markeredgewidth=1.5, zorder=3)

# Shade improvement
ax.fill_between(kept_x, kept_v, max(kept_v) + 0.005, alpha=0.08, color=BEST_COLOR)

# Run separator
ax.axvline(x=n_mar12 - 0.5, color='white', linestyle='--', alpha=0.15, linewidth=1)

# Annotate the gap
gap_start = kept_x[-3]  # x0 residual (last mar12 keep)
gap_end = kept_x[-2]    # window 1/4 (first mar12b global keep)
gap_mid = (gap_start + gap_end) / 2
ax.annotate(f'{gap_end - gap_start} experiments\nwith no global\nimprovement',
            (gap_mid, (kept_v[-3] + kept_v[-2]) / 2),
            fontsize=7, color='white', alpha=0.4, ha='center', va='center', fontfamily='monospace')

# Manual annotation positions
annot_offsets = {
    0: (0, 22),        # Baseline
    1: (-55, -25),     # 384 dim
    2: (50, 18),       # 512 dim
    3: (0, 22),        # Muon LR
    4: (50, -28),      # Embed LR
    5: (-10, 32),      # Unembed LR
    6: (-10, -32),     # x0 residual
    7: (-50, 22),      # Window 1/4
    8: (50, -28),      # Window 1/8
}
for i, (xi, vi, label) in enumerate(global_keeps):
    xoff, yoff = annot_offsets.get(i, (0, 20))
    ax.annotate(f'{label}\n{vi:.4f}', (xi, vi),
                xytext=(xoff, yoff), textcoords='offset points',
                fontsize=7.5, color='white', ha='center', fontfamily='monospace',
                arrowprops=dict(arrowstyle='->', color='white', alpha=0.4, lw=0.8))

# Improvement arrow
arrow_x = kept_x[-1] + 3
ax.annotate('', xy=(arrow_x, kept_v[-1]), xytext=(arrow_x, kept_v[0]),
            arrowprops=dict(arrowstyle='<->', color=KEEP_COLOR, lw=2))
mid_y = (kept_v[0] + kept_v[-1]) / 2
delta = kept_v[0] - kept_v[-1]
ax.text(arrow_x + 2, mid_y, f'−{delta:.4f}\n({delta / kept_v[0] * 100:.1f}%)',
        fontsize=10, color=KEEP_COLOR, ha='left', va='center', fontweight='bold', fontfamily='monospace')

ax.set_xlabel('Experiment #', fontsize=11, labelpad=10)
ax.set_ylabel('val_bpb', fontsize=11, labelpad=10)
ax.set_title(f'The Improvement Path: {len(global_keeps)} Wins from {n_total} Experiments', fontsize=13, pad=15, fontweight='bold')
ax.set_ylim(1.090, 1.155)
ax.set_xlim(-2, kept_x[-1] + 10)
ax.grid(True, alpha=0.15, color=GRID_COLOR)
ax.tick_params(colors='white', labelsize=9)

ax.text(0.02, 0.02, 'RTX 5090 Laptop  |  24GB VRAM  |  5-min training budget  |  FlexAttention  |  2 overnight runs',
        transform=ax.transAxes, fontsize=7.5, color='white', alpha=0.4, fontfamily='monospace')

plt.tight_layout()
plt.savefig('docs/improvement_path.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/improvement_path.png")

print("\nDone! All individual charts saved to docs/")

# ============================================================
# FIGURE 4: Combined image for LinkedIn / single-image sharing
# ============================================================
from matplotlib.image import imread

img1 = imread('docs/improvement_path.png')
img2 = imread('docs/experiment_trajectory.png')
img3 = imread('docs/experiment_breakdown.png')

fig = plt.figure(figsize=(20, 24))
fig.patch.set_facecolor(BG_COLOR)

fig.text(0.5, 0.975, 'Autonomous AI Research on a Laptop GPU', ha='center', va='top',
         fontsize=24, fontweight='bold', color='white', fontfamily='monospace')
fig.text(0.5, 0.96, f'RTX 5090 Laptop  |  24GB VRAM  |  {n_total} experiments  |  {delta / kept_v[0] * 100:.1f}% improvement  |  fully autonomous',
         ha='center', va='top', fontsize=12, color='white', alpha=0.5, fontfamily='monospace')

gs = fig.add_gridspec(3, 1, hspace=0.08, top=0.945, bottom=0.02, left=0.02, right=0.98)

ax1 = fig.add_subplot(gs[0])
ax1.imshow(img1)
ax1.axis('off')

ax2 = fig.add_subplot(gs[1])
ax2.imshow(img2)
ax2.axis('off')

ax3 = fig.add_subplot(gs[2])
ax3.imshow(img3)
ax3.axis('off')

plt.savefig('docs/combined_results.png', dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/combined_results.png")
