"""Generate experiment result visualizations for autoresearch."""
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Raw experiment data from results.tsv
experiments = [
    ("baseline", 1.139618, 7.1, "keep", "Baseline (D=4, B=64)"),
    ("exp1", 1.115022, 9.6, "keep", "Wider model (384 dim)"),
    ("exp2", 1.109353, 12.2, "keep", "Wider model (512 dim)"),
    ("exp3", 1.111612, 14.8, "discard", "Even wider (640 dim)"),
    ("exp4", 1.112186, 18.0, "discard", "Deeper (DEPTH=5)"),
    ("exp5", 1.111251, 12.2, "discard", "All full attention"),
    ("exp6", 1.103719, 12.2, "keep", "Higher Muon LR"),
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

# Style
plt.style.use('dark_background')
KEEP_COLOR = '#00ff88'
DISCARD_COLOR = '#ff4466'
CRASH_COLOR = '#ffaa00'
BEST_COLOR = '#00ccff'
BG_COLOR = '#0d1117'
GRID_COLOR = '#21262d'

# ============================================================
# FIGURE 1: Experiment trajectory — val_bpb over experiments
# ============================================================
fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

x = np.arange(len(experiments))
vals = [e[1] for e in experiments]
statuses = [e[3] for e in experiments]
labels = [e[4] for e in experiments]

# Track running best
running_best = []
best_so_far = float('inf')
for v, s in zip(vals, statuses):
    if s == 'keep':
        best_so_far = v
    running_best.append(best_so_far)

# Filter out the OOM outlier for y-axis sanity
plot_vals = [min(v, 1.20) for v in vals]

# Plot discards
disc_x = [i for i, s in enumerate(statuses) if s == 'discard']
disc_v = [plot_vals[i] for i in disc_x]
ax.scatter(disc_x, disc_v, c=DISCARD_COLOR, s=50, zorder=3, label='Discarded', alpha=0.7, edgecolors='white', linewidths=0.5)

# Plot keeps
keep_x = [i for i, s in enumerate(statuses) if s == 'keep']
keep_v = [plot_vals[i] for i in keep_x]
ax.scatter(keep_x, keep_v, c=KEEP_COLOR, s=80, zorder=4, label='Kept', edgecolors='white', linewidths=0.8)

# Running best line
ax.step(x, running_best, where='post', color=BEST_COLOR, linewidth=2, alpha=0.8, label='Best val_bpb', zorder=2)
ax.fill_between(x, running_best, max(running_best), step='post', alpha=0.05, color=BEST_COLOR)

# Annotate key kept experiments
annotations = {
    0: ("Baseline\n1.1396", -30, 25),
    2: ("512 dim\n1.1094", 20, 25),
    6: ("Muon LR↑\n1.1037", 20, 20),
    8: ("Embed LR↑\n1.1025", 20, -35),
    17: ("Unembed LR↑\n1.1004", -60, -35),
    19: ("x0 residual↑\n1.1001", 20, 20),
}
for idx, (text, xoff, yoff) in annotations.items():
    ax.annotate(text, (idx, plot_vals[idx]),
                xytext=(xoff, yoff), textcoords='offset points',
                fontsize=7.5, color='white', alpha=0.9,
                arrowprops=dict(arrowstyle='->', color='white', alpha=0.5, lw=0.8),
                ha='center', fontfamily='monospace')

# Mark the OOM experiment
oom_idx = 28
ax.annotate('OOM\n(1.69)', (oom_idx, 1.20),
            xytext=(0, 15), textcoords='offset points',
            fontsize=7, color=CRASH_COLOR, alpha=0.9,
            arrowprops=dict(arrowstyle='->', color=CRASH_COLOR, alpha=0.5),
            ha='center', fontfamily='monospace')

ax.set_xlabel('Experiment #', fontsize=11, labelpad=10)
ax.set_ylabel('val_bpb (lower is better)', fontsize=11, labelpad=10)
ax.set_title('Autoresearch: 33 Experiments on RTX 5090 Laptop (24GB)', fontsize=14, pad=15, fontweight='bold')
ax.legend(loc='upper right', framealpha=0.3, fontsize=9)
ax.set_xlim(-1, len(experiments))
ax.set_ylim(1.09, 1.21)
ax.grid(True, alpha=0.15, color=GRID_COLOR)
ax.tick_params(colors='white', labelsize=9)

# Improvement annotation
improvement = (1.139618 - 1.100068) / 1.139618 * 100
ax.text(0.02, 0.02, f'Total improvement: {improvement:.1f}%  |  6 kept / 27 discarded  |  RTX 5090 Laptop, 24GB VRAM',
        transform=ax.transAxes, fontsize=8, color='white', alpha=0.5, fontfamily='monospace')

plt.tight_layout()
plt.savefig('docs/experiment_trajectory.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/experiment_trajectory.png")

# ============================================================
# FIGURE 2: Category breakdown — what worked vs what didn't
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={'width_ratios': [1.4, 1]})
fig.patch.set_facecolor(BG_COLOR)

# Left: grouped bar showing categories of experiments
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
    ],
    'Learning rates': [
        (1.103719, 'keep', 'Muon 0.06'),
        (1.109997, 'discard', 'Muon 0.08'),
        (1.102514, 'keep', 'Embed 1.0'),
        (1.100417, 'keep', 'Unembed 0.008'),
    ],
    'Architecture': [
        (1.111251, 'discard', 'Full attention'),
        (1.109160, 'discard', '8 heads'),
        (1.110212, 'discard', 'SwiGLU'),
        (1.118093, 'discard', 'No value embeds'),
        (1.130339, 'discard', 'No QK-norm'),
        (1.110865, 'discard', 'GQA'),
    ],
    'Regularization': [
        (1.108365, 'discard', 'WD=0.4'),
        (1.104881, 'discard', 'WD=0.0'),
        (1.107977, 'discard', 'Softcap=30'),
    ],
}

ax1.set_facecolor(BG_COLOR)
y_pos = 0
y_ticks = []
y_labels = []
for cat_name, exps in categories.items():
    for val, status, label in exps:
        color = KEEP_COLOR if status == 'keep' else DISCARD_COLOR
        bar = ax1.barh(y_pos, val - 1.09, left=1.09, color=color, alpha=0.7, height=0.6, edgecolor='white', linewidth=0.3)
        ax1.text(val + 0.0005, y_pos, f'{val:.4f}', va='center', fontsize=9, color='white', alpha=0.8, fontfamily='monospace')
        y_ticks.append(y_pos)
        y_labels.append(label)
        y_pos += 1
    y_pos += 0.5  # gap between categories

# Category labels on the right
y_pos = 0
for cat_name, exps in categories.items():
    mid = y_pos + (len(exps) - 1) / 2
    ax1.text(1.145, mid, cat_name, va='center', ha='left', fontsize=10, color='white',
             alpha=0.6, fontweight='bold', fontfamily='monospace')
    y_pos += len(exps) + 0.5

# Best line
ax1.axvline(x=1.100068, color=BEST_COLOR, linestyle='--', alpha=0.5, linewidth=1)
ax1.text(1.100068, -1.2, 'best: 1.1001', ha='center', fontsize=9, color=BEST_COLOR, alpha=0.7, fontfamily='monospace')

ax1.set_yticks(y_ticks)
ax1.set_yticklabels(y_labels, fontsize=10, fontfamily='monospace')
ax1.set_xlim(1.09, 1.155)
ax1.set_xlabel('val_bpb', fontsize=12, labelpad=8)
ax1.set_title('Experiments by Category', fontsize=14, pad=10, fontweight='bold')
ax1.grid(True, axis='x', alpha=0.15, color=GRID_COLOR)
ax1.tick_params(colors='white', labelsize=10)
ax1.invert_yaxis()

# Right: donut chart showing keep/discard/crash ratio
ax2.set_facecolor(BG_COLOR)
sizes = [7, 26, 1]  # keep, discard, crash(OOM)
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

ax2.set_title('Experiment Outcomes', fontsize=14, pad=10, fontweight='bold', color='white')

# Center text
ax2.text(0, 0, '33\nexperiments', ha='center', va='center', fontsize=14, color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('docs/experiment_breakdown.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/experiment_breakdown.png")

# ============================================================
# FIGURE 3: The improvement journey (clean, tweetable)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 5.5))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

# Only the kept experiments — the advancement path
kept = [(i, e[1], e[4]) for i, e in enumerate(experiments) if e[3] == 'keep']
kept_x = [k[0] for k in kept]
kept_v = [k[1] for k in kept]
kept_labels = [k[2] for k in kept]

# Plot the path
ax.plot(kept_x, kept_v, color=BEST_COLOR, linewidth=2.5, marker='o', markersize=10,
        markerfacecolor=KEEP_COLOR, markeredgecolor='white', markeredgewidth=1.5, zorder=3)

# Shade improvement
ax.fill_between(kept_x, kept_v, max(kept_v) + 0.005, alpha=0.08, color=BEST_COLOR)

# Annotate each step — manual positions to avoid overlap
# (x_offset, y_offset) tuned per point
annot_offsets = {
    0: (0, 20),       # Baseline — above
    1: (-60, -25),    # 384 dim — below-left
    2: (55, 20),      # 512 dim — above-right
    3: (0, 20),       # Muon LR — above
    4: (55, -30),     # Embed LR — below-right
    5: (-10, 35),     # Unembed LR — well above
    6: (-10, -35),    # x0 residual — well below
}
for i, (xi, vi, label) in enumerate(kept):
    xoff, yoff = annot_offsets.get(i, (0, 20))
    ax.annotate(f'{label}\n{vi:.4f}', (xi, vi),
                xytext=(xoff, yoff), textcoords='offset points',
                fontsize=8, color='white', ha='center', fontfamily='monospace',
                arrowprops=dict(arrowstyle='->', color='white', alpha=0.4, lw=0.8))

# Improvement arrow
ax.annotate('', xy=(kept_x[-1] + 2, kept_v[-1]), xytext=(kept_x[-1] + 2, kept_v[0]),
            arrowprops=dict(arrowstyle='<->', color=KEEP_COLOR, lw=2))
mid_y = (kept_v[0] + kept_v[-1]) / 2
ax.text(kept_x[-1] + 3.5, mid_y, f'−{(kept_v[0] - kept_v[-1]):.4f}\n({(kept_v[0] - kept_v[-1]) / kept_v[0] * 100:.1f}%)',
        fontsize=10, color=KEEP_COLOR, ha='left', va='center', fontweight='bold', fontfamily='monospace')

ax.set_xlabel('Experiment #', fontsize=11, labelpad=10)
ax.set_ylabel('val_bpb', fontsize=11, labelpad=10)
ax.set_title('The Improvement Path: 7 Wins from 33 Experiments', fontsize=13, pad=15, fontweight='bold')
ax.set_ylim(1.095, 1.150)
ax.set_xlim(-2, kept_x[-1] + 8)
ax.grid(True, alpha=0.15, color=GRID_COLOR)
ax.tick_params(colors='white', labelsize=9)

ax.text(0.02, 0.02, 'RTX 5090 Laptop  |  24GB VRAM  |  5-min training budget  |  FlexAttention',
        transform=ax.transAxes, fontsize=8, color='white', alpha=0.4, fontfamily='monospace')

plt.tight_layout()
plt.savefig('docs/improvement_path.png', dpi=200, bbox_inches='tight', facecolor=BG_COLOR)
plt.close()
print("Saved: docs/improvement_path.png")

print("\nDone! All charts saved to docs/")

# ============================================================
# FIGURE 4: Combined image for LinkedIn / single-image sharing
# ============================================================
from matplotlib.image import imread

img1 = imread('docs/improvement_path.png')
img2 = imread('docs/experiment_trajectory.png')
img3 = imread('docs/experiment_breakdown.png')

fig = plt.figure(figsize=(20, 22))
fig.patch.set_facecolor(BG_COLOR)

# Layout: improvement path on top (full width), trajectory middle (full width), breakdown bottom (full width)
# Add a title banner at the very top
fig.text(0.5, 0.97, 'Autonomous AI Research on a Laptop GPU', ha='center', va='top',
         fontsize=24, fontweight='bold', color='white', fontfamily='monospace')
fig.text(0.5, 0.955, 'RTX 5090 Laptop  |  24GB VRAM  |  33 experiments  |  3.5% improvement  |  fully autonomous',
         ha='center', va='top', fontsize=12, color='white', alpha=0.5, fontfamily='monospace')

# Three rows with small gaps
gs = fig.add_gridspec(3, 1, hspace=0.08, top=0.94, bottom=0.02, left=0.02, right=0.98)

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
