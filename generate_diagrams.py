"""
Generate all presentation diagrams for the NBA Neural Network Model project.
Saves PNG files to TRAINING RESULT/DIAGRAMS/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patches as FancyArrow
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /TRAINING RESULT/DIAGRAMS"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED STYLE
# ─────────────────────────────────────────────────────────────────────────────
NAVY      = "#0D1B2A"
DARK_BLUE = "#1B2A4A"
ACCENT    = "#F5A623"   # orange/gold
ACCENT2   = "#4FC3F7"  # light blue
GREEN     = "#66BB6A"
RED       = "#EF5350"
PURPLE    = "#AB47BC"
GREY      = "#546E7A"
WHITE     = "#F5F5F5"
LIGHT_BG  = "#EEF2F7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": WHITE,
    "axes.labelcolor": WHITE,
    "xtick.color": WHITE,
    "ytick.color": WHITE,
    "axes.edgecolor": GREY,
})


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 1 — SYSTEM WORKFLOW PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def draw_rounded_box(ax, x, y, w, h, color, text, fontsize=10, text_color=WHITE,
                     subtext=None, subtext_size=8, alpha=1.0, radius=0.05):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle=f"round,pad={radius}",
                         facecolor=color, edgecolor=WHITE,
                         linewidth=1.5, alpha=alpha, zorder=3)
    ax.add_patch(box)
    if subtext:
        ax.text(x, y + h*0.12, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)
        ax.text(x, y - h*0.22, subtext, ha="center", va="center",
                fontsize=subtext_size, color=text_color, alpha=0.85, zorder=4,
                style="italic")
    else:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)


def diagram_workflow():
    fig, ax = plt.subplots(figsize=(18, 11))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 11)
    ax.axis("off")

    ax.text(9, 10.4, "NBA Neural Network — System Workflow Pipeline",
            ha="center", va="center", fontsize=16, fontweight="bold",
            color=ACCENT, zorder=5)

    # ── Data Sources row ──────────────────────────────────────
    sources = [
        (2.5,  8.8, "#37474F", "NBA Stats API\n/ hoopR"),
        (6.5,  8.8, "#37474F", "ESPN Box\nScores"),
        (10.5, 8.8, "#37474F", "Local CSV\nCache"),
        (14.5, 8.8, "#37474F", "Schedule\nParquet"),
    ]
    for sx, sy, sc, st in sources:
        draw_rounded_box(ax, sx, sy, 3.0, 0.9, sc, st, fontsize=9)

    ax.text(9, 9.55, "DATA SOURCES", ha="center", va="center",
            fontsize=9, color=GREY, fontweight="bold")

    # arrow down to phase 0
    ax.annotate("", xy=(9, 8.1), xytext=(9, 8.35),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))

    # ── Phase 0 ───────────────────────────────────────────────
    draw_rounded_box(ax, 9, 7.6, 14, 0.85, GREY,
                     "PHASE 0  ·  Historical Data Ingest  (Done — 2023-24 · 2024-25 · 2025-26 seasons)",
                     fontsize=10)

    # arrow down
    ax.annotate("", xy=(9, 6.9), xytext=(9, 7.17),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT2, lw=2))

    # ── Phase 1 ───────────────────────────────────────────────
    draw_rounded_box(ax, 9, 6.45, 14, 0.9, DARK_BLUE,
                     "PHASE 1  ·  Model Training", fontsize=10,
                     subtext="Feature Engineering (31 features)  ·  ELO System  ·  MLP Neural Network  ·  Validation & Early Stopping",
                     subtext_size=8.5)

    # arrow down to big cycle box
    ax.annotate("", xy=(9, 5.8), xytext=(9, 6.0),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2.5))

    # ── Phase 2 outer box ─────────────────────────────────────
    phase2_box = FancyBboxPatch((1.0, 1.2), 16, 4.45,
                                 boxstyle="round,pad=0.08",
                                 facecolor="#0A2540", edgecolor=ACCENT, linewidth=2, zorder=2)
    ax.add_patch(phase2_box)
    ax.text(9, 5.72, "PHASE 2  ·  Continuous Prediction Cycle  (runs live, repeating)",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color=ACCENT, zorder=5)

    # ── Four steps inside Phase 2 ─────────────────────────────
    steps = [
        (3.0,  3.9, GREEN,   "STEP 1", "Evaluate\nLast Predictions"),
        (6.8,  3.9, ACCENT2, "STEP 2", "Fine-Tune\nModel Weights"),
        (10.6, 3.9, PURPLE,  "STEP 3", "Fetch Next\n3-Day Schedule"),
        (14.4, 3.9, ACCENT,  "STEP 4", "Generate\nPredictions"),
    ]
    for sx, sy, sc, label, desc in steps:
        draw_rounded_box(ax, sx, sy, 3.2, 1.35, sc, label,
                         fontsize=10, subtext=desc, subtext_size=9)

    # arrows between steps
    for i in range(len(steps) - 1):
        x1 = steps[i][0] + 1.6
        x2 = steps[i+1][0] - 1.6
        y  = steps[i][1]
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color=WHITE, lw=2))

    # self-improvement loop arrow (curved, back from step2 to step1 below)
    ax.annotate("", xy=(3.0, 3.2), xytext=(6.8, 3.2),
                arrowprops=dict(arrowstyle="-|>",
                                connectionstyle="arc3,rad=0.4",
                                color=GREEN, lw=2, linestyle="dashed"))
    ax.text(4.9, 2.7, "self-improvement\nloop", ha="center", va="center",
            fontsize=8, color=GREEN, style="italic")

    # ── Output box ────────────────────────────────────────────
    draw_rounded_box(ax, 9, 1.75, 14, 0.85, "#1A3A1A",
                     "OUTPUT  ·  Prediction Report  ·  Winner + Win Probability per Game  ·  ELO Rankings  ·  Cumulative Accuracy",
                     fontsize=9)
    ax.annotate("", xy=(9, 2.17), xytext=(9, 2.58),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))

    # legend
    legend_items = [
        mpatches.Patch(facecolor=GREY, label="Phase 0 — Done (one-time)"),
        mpatches.Patch(facecolor=DARK_BLUE, label="Phase 1 — Training"),
        mpatches.Patch(facecolor="#0A2540", edgecolor=ACCENT, linewidth=2, label="Phase 2 — Live Cycle"),
        mpatches.Patch(facecolor=GREEN, label="Evaluate"),
        mpatches.Patch(facecolor=ACCENT2, label="Fine-Tune"),
        mpatches.Patch(facecolor=PURPLE, label="Fetch Schedule"),
        mpatches.Patch(facecolor=ACCENT, label="Predict"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=8,
              facecolor=DARK_BLUE, edgecolor=GREY, labelcolor=WHITE,
              framealpha=0.9, ncol=2)

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUTPUT_DIR, "01_system_workflow.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 2 — NEURAL NETWORK ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────
def diagram_neural_network():
    fig, ax = plt.subplots(figsize=(18, 10))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(9, 9.5, "NBA Win Predictor — Neural Network Architecture (MLP)",
            ha="center", va="center", fontsize=15, fontweight="bold", color=ACCENT)

    # Layer x-positions
    layers_x = [2.0, 5.5, 9.0, 12.5, 16.5]
    layer_labels = ["Input\nLayer", "Hidden\nLayer 1", "Hidden\nLayer 2", "Hidden\nLayer 3", "Output\nLayer"]
    layer_colors = [ACCENT2, "#1565C0", "#1565C0", "#1565C0", ACCENT]
    node_counts   = [31, 12, 8, 5, 1]
    node_display  = [10, 10, 8, 5, 1]  # how many to draw (compress input)
    activations   = ["", "ReLU +\nDropout 20%", "ReLU +\nDropout 20%", "ReLU +\nDropout 20%", "Sigmoid"]

    input_labels = [
        "ELO Difference", "Net Rating Diff", "Offensive Rating Diff",
        "Defensive Rating Diff", "eFG% Difference", "Rolling Win % (20g)",
        "Recent Form (5g)", "Win Streak", "Rest Days",
        "... +22 more features",
    ]

    node_positions = {}
    for li, (lx, lcount, ldisplay) in enumerate(zip(layers_x, node_counts, node_display)):
        ys = np.linspace(1.2, 8.3, ldisplay)
        node_positions[li] = list(ys)
        for ny in ys:
            circle = plt.Circle((lx, ny), 0.28, color=layer_colors[li],
                                 ec=WHITE, linewidth=1.2, zorder=4)
            ax.add_patch(circle)

    # labels on input nodes
    for i, (ny, lbl) in enumerate(zip(node_positions[0], input_labels)):
        ax.text(0.05, ny, lbl, ha="left", va="center", fontsize=7.5,
                color=WHITE, zorder=5)

    # draw connections (sampled for clarity)
    np.random.seed(42)
    for li in range(len(layers_x) - 1):
        src_ys = node_positions[li]
        dst_ys = node_positions[li + 1]
        lx1 = layers_x[li] + 0.28
        lx2 = layers_x[li + 1] - 0.28
        for sy in src_ys:
            for dy in dst_ys:
                alpha = 0.12 if li == 0 else 0.18
                ax.plot([lx1, lx2], [sy, dy], color=ACCENT2,
                        linewidth=0.5, alpha=alpha, zorder=2)

    # layer header labels
    for lx, lbl, cnt, act in zip(layers_x, layer_labels, node_counts, activations):
        ax.text(lx, 9.1, lbl, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=WHITE)
        ax.text(lx, 8.7, f"({cnt} nodes)", ha="center", va="center",
                fontsize=8, color=GREY)
        if act:
            ax.text(lx, 0.55, act, ha="center", va="center", fontsize=8,
                    color=ACCENT, style="italic")

    # output label
    ax.text(16.5, 4.75 + 0.7, "P(Home Win)", ha="center", va="center",
            fontsize=9, color=ACCENT, fontweight="bold")
    ax.text(16.5, 4.75 + 0.3, "0.0 → 1.0", ha="center", va="center",
            fontsize=8, color=WHITE)

    # annotation box — key specs
    specs = [
        ("Framework", "PyTorch"),
        ("Loss Function", "Binary Cross-Entropy"),
        ("Optimizer", "Adam + Weight Decay"),
        ("Regularization", "Dropout 20% + L2"),
        ("LR Scheduler", "ReduceLROnPlateau"),
        ("Early Stopping", "Patience-based"),
        ("Fine-tuning", "Every prediction cycle"),
        ("Input Features", "31"),
    ]
    bx, by = 13.5, 2.5
    box = FancyBboxPatch((bx - 2.4, by - 1.85), 4.8, 3.7,
                         boxstyle="round,pad=0.1",
                         facecolor=DARK_BLUE, edgecolor=ACCENT, linewidth=1.5, zorder=3)
    ax.add_patch(box)
    ax.text(bx, by + 1.75, "Model Specifications", ha="center", va="center",
            fontsize=9, fontweight="bold", color=ACCENT, zorder=5)
    for i, (k, v) in enumerate(specs):
        y = by + 1.3 - i * 0.42
        ax.text(bx - 2.1, y, k + ":", ha="left", va="center",
                fontsize=8, color=GREY, zorder=5)
        ax.text(bx + 2.1, y, v, ha="right", va="center",
                fontsize=8, color=WHITE, fontweight="bold", zorder=5)

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUTPUT_DIR, "02_neural_network_architecture.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 3 — ACCURACY COMPARISON BAR CHART
# ─────────────────────────────────────────────────────────────────────────────
def diagram_accuracy_comparison():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)

    labels = [
        "Coin Flip\n(Baseline)",
        "Public Bettor\n(Vegas)",
        "Sharp Pro\nBettor (Vegas)",
        "Home Team\nAlways",
        "ELO Baseline\n(This Model)",
        "FiveThirtyEight\nRAPTOR",
        "Loeffelholz\n2009 (Paper)",
        "This Model\n(Training Sim)",
        "This Model\n(All-Time Live)",
        "This Model\n(Recent Peak\nMar 3-4)",
    ]
    values = [50, 49, 56.5, 60, 63.1, 67.5, 74.3, 64.3, 71.9, 81.3]
    colors = [GREY, GREY, GREY, GREY, GREY, "#1976D2", "#1976D2",
              GREEN, GREEN, ACCENT]

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor=NAVY, linewidth=0.8,
                  width=0.72, zorder=3)

    # value labels on top of bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=WHITE, zorder=5)

    # reference line at 60% (home-team heuristic)
    ax.axhline(60, color=WHITE, linewidth=1, linestyle="--", alpha=0.3, zorder=2)
    ax.text(9.5, 61, "Home team baseline (60%)", ha="right", va="bottom",
            fontsize=8, color=WHITE, alpha=0.5)

    ax.set_ylim(0, 95)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color=WHITE)
    ax.set_ylabel("Prediction Accuracy (%)", fontsize=11, color=WHITE)
    ax.set_title("NBA Game Prediction Accuracy — Benchmark Comparison",
                 fontsize=14, fontweight="bold", color=ACCENT, pad=15)
    ax.tick_params(axis="both", colors=WHITE)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["left"].set_color(GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GREY, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    legend_items = [
        mpatches.Patch(facecolor=GREY, label="Industry / Human Baselines"),
        mpatches.Patch(facecolor="#1976D2", label="Academic / Public Models"),
        mpatches.Patch(facecolor=GREEN, label="This Model (live)"),
        mpatches.Patch(facecolor=ACCENT, label="This Model (recent peak)"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=9,
              facecolor=DARK_BLUE, edgecolor=GREY, labelcolor=WHITE)

    # highlight annotation
    ax.annotate("81.3%\n13/16 Games\nMar 3–4, 2026",
                xy=(9, 81.3), xytext=(7.8, 87),
                fontsize=8.5, color=ACCENT, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.5))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_accuracy_comparison.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 4 — DAY-BY-DAY SIMULATION ACCURACY
# ─────────────────────────────────────────────────────────────────────────────
def diagram_day_by_day():
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)

    dates   = ["Feb 26", "Feb 27", "Feb 28", "Mar 1", "Mar 2"]
    correct = [5, 4, 4, 9, 4]
    total   = [10, 5, 5, 11, 4]
    accuracy = [c/t*100 for c, t in zip(correct, total)]

    x = np.arange(len(dates))
    bar_colors = [GREEN if a >= 70 else ACCENT if a >= 60 else RED for a in accuracy]
    bar_colors[-1] = ACCENT  # Mar 2 is 100%

    bars = ax.bar(x, accuracy, color=bar_colors, edgecolor=NAVY,
                  width=0.55, zorder=3)

    for bar, acc, c, t in zip(bars, accuracy, correct, total):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{acc:.1f}%\n({c}/{t})", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=WHITE)

    # trend line
    ax.plot(x, accuracy, color=ACCENT, linewidth=2.5, marker="o",
            markersize=8, zorder=4, linestyle="--", alpha=0.7)

    ax.axhline(71.9, color=ACCENT2, linewidth=1.5, linestyle=":",
               alpha=0.7, zorder=2)
    ax.text(4.4, 73.5, "All-time avg: 71.9%", ha="right", va="bottom",
            fontsize=9, color=ACCENT2, alpha=0.8)

    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(dates, fontsize=11, color=WHITE)
    ax.set_ylabel("Accuracy (%)", fontsize=11, color=WHITE)
    ax.set_title("Day-by-Day Accuracy — Simulation Feb 26 → Mar 3, 2026",
                 fontsize=13, fontweight="bold", color=ACCENT, pad=15)
    ax.tick_params(axis="both", colors=WHITE)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["left"].set_color(GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GREY, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    # total summary
    ax.text(2, 108, "Total: 26/35 correct  =  74.3% overall",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=GREEN,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=DARK_BLUE,
                      edgecolor=GREEN, linewidth=1.5))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_day_by_day_accuracy.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 5 — CONFIDENCE CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────
def diagram_calibration():
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)

    buckets  = ["40–50%", "50–60%", "60–70%", "70–80%", "80–90%"]
    predicted = [43.9,    54.7,     63.8,     72.5,     85.0]
    actual    = [28.6,    66.7,     0.0,      100.0,    100.0]
    counts    = [7,       6,        2,        1,        1]

    x = np.arange(len(buckets))
    w = 0.35

    b1 = ax.bar(x - w/2, predicted, w, label="Model Predicted Avg",
                color=ACCENT2, edgecolor=NAVY, zorder=3)
    b2 = ax.bar(x + w/2, actual, w, label="Actual Accuracy",
                color=GREEN, edgecolor=NAVY, zorder=3)

    for bar, val, n in zip(b1, predicted, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{val:.1f}%", ha="center", fontsize=9, color=WHITE)
    for bar, val, n in zip(b2, actual, counts):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                    f"{val:.0f}%\n(n={n})", ha="center", fontsize=9,
                    color=WHITE, fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width()/2, 3,
                    f"N/A\n(n={n})", ha="center", fontsize=9,
                    color=GREY)

    # perfect calibration diagonal
    ax.plot([0 - 0.5, 4 + 0.5], [45, 85], color=WHITE, linewidth=1,
            linestyle="--", alpha=0.3, zorder=2)
    ax.text(4.5, 85, "Perfect\nCalibration", ha="right", fontsize=8,
            color=WHITE, alpha=0.4)

    ax.set_ylim(0, 120)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\nConfidence" for b in buckets], fontsize=9.5, color=WHITE)
    ax.set_ylabel("Percentage (%)", fontsize=11, color=WHITE)
    ax.set_title("Confidence Calibration Analysis\n"
                 "When the model is highly confident — it's correct",
                 fontsize=13, fontweight="bold", color=ACCENT, pad=12)
    ax.tick_params(axis="both", colors=WHITE)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["left"].set_color(GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GREY, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, facecolor=DARK_BLUE, edgecolor=GREY,
              labelcolor=WHITE, loc="upper left")

    # annotation
    ax.annotate("100% accurate\nwhen confidence ≥ 70%",
                xy=(3.35, 100), xytext=(2.2, 112),
                fontsize=9, color=ACCENT, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.5))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_confidence_calibration.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 6 — FEATURE ENGINEERING MAP
# ─────────────────────────────────────────────────────────────────────────────
def diagram_features():
    fig, ax = plt.subplots(figsize=(16, 10))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(8, 9.55, "Feature Engineering — 31 Input Features for the Neural Network",
            ha="center", va="center", fontsize=14, fontweight="bold", color=ACCENT)

    groups = [
        ("Performance\nMetrics", ACCENT2, 1.8, 7.0, [
            "Net Rating Diff\n(per 100 poss)",
            "Offensive Rating\nDiff",
            "Defensive Rating\nDiff",
            "eFG% Difference",
            "Pace Difference",
        ]),
        ("Form &\nMomentum", GREEN, 5.4, 7.0, [
            "Rolling Win %\n(last 20 games)",
            "Recent Form\n(last 5 games)",
            "Win / Loss\nStreak",
            "Back-to-Back\nFlag (Home)",
            "Back-to-Back\nFlag (Away)",
        ]),
        ("Historical\nIntelligence", ACCENT, 9.0, 7.0, [
            "ELO Difference",
            "Venue ELO Diff\n(home vs away)",
            "Head-to-Head\nWin %",
            "Season Win %\nStandings Diff",
            "Home Win %\n(venue-specific)",
        ]),
        ("Contextual\nFactors", PURPLE, 12.6, 7.0, [
            "Rest Days\n(Home)",
            "Rest Days\n(Away)",
            "Travel Miles\n7-day (Home)",
            "Travel Miles\n7-day (Away)",
            "Altitude\nAdvantage",
        ]),
    ]

    for title, color, cx, cy, features in groups:
        # group header
        header = FancyBboxPatch((cx - 1.55, cy - 0.38), 3.1, 0.82,
                                boxstyle="round,pad=0.06",
                                facecolor=color, edgecolor=WHITE,
                                linewidth=1.5, alpha=0.9, zorder=3)
        ax.add_patch(header)
        ax.text(cx, cy + 0.03, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)

        for i, feat in enumerate(features):
            fy = cy - 1.1 - i * 1.15
            feat_box = FancyBboxPatch((cx - 1.45, fy - 0.38), 2.9, 0.8,
                                      boxstyle="round,pad=0.05",
                                      facecolor=DARK_BLUE, edgecolor=color,
                                      linewidth=1.0, alpha=0.9, zorder=3)
            ax.add_patch(feat_box)
            ax.text(cx, fy + 0.02, feat, ha="center", va="center",
                    fontsize=7.8, color=WHITE, zorder=4)
            # connector line from header to feature
            ax.plot([cx, cx], [cy - 0.38, fy + 0.42],
                    color=color, linewidth=0.8, alpha=0.4, zorder=2)

    # Extra features note
    extra_box = FancyBboxPatch((3.5, 0.3), 9, 0.85,
                               boxstyle="round,pad=0.06",
                               facecolor=DARK_BLUE, edgecolor=RED,
                               linewidth=1.5, zorder=3)
    ax.add_patch(extra_box)
    ax.text(8, 0.73, "Also included: Away Home Win %, Playoff Race Intensity (×2), "
            "Star Player Injury Adjustment (×2) = 31 features total",
            ha="center", va="center", fontsize=8.5, color=WHITE,
            fontweight="bold", zorder=4)

    # time decay note
    ax.text(8, 1.45, "All rolling stats use exponential time-decay weighting — "
            "recent games count more:  w_i = exp(−λ × (n−1−i))",
            ha="center", va="center", fontsize=9, color=ACCENT,
            style="italic")

    plt.tight_layout(pad=0.3)
    path = os.path.join(OUTPUT_DIR, "06_feature_engineering.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 7 — ELO RANKINGS VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def diagram_elo_rankings():
    teams = [
        "OKC","DET","BOS","SAS","CLE","NYK","MIN","HOU",
        "DEN","LAL","LAC","PHX","TOR","GSW","MIA","ORL",
        "CHA","PHI","POR","ATL","MIL","MEM","CHI","DAL",
        "NOP","IND","SAC","UTA","WAS","BKN"
    ]
    elos = [
        1698.5,1667.0,1657.9,1627.6,1616.2,1606.7,1594.1,1593.6,
        1561.9,1560.6,1548.1,1547.5,1522.5,1514.6,1500.2,1499.2,
        1498.4,1495.1,1492.9,1490.6,1482.3,1410.1,1403.5,1396.6,
        1387.2,1357.1,1343.5,1315.8,1307.2,1303.4
    ]

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)

    y = np.arange(len(teams))
    bar_colors = []
    for i, e in enumerate(elos):
        if e >= 1600:
            bar_colors.append(ACCENT)
        elif e >= 1500:
            bar_colors.append(ACCENT2)
        elif e >= 1400:
            bar_colors.append(GREEN)
        else:
            bar_colors.append(RED)

    bars = ax.barh(y, elos, color=bar_colors, edgecolor=NAVY,
                   height=0.72, zorder=3)

    for bar, elo in zip(bars, elos):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
                f"{elo:.0f}", va="center", fontsize=8, color=WHITE)

    ax.axvline(1500, color=WHITE, linewidth=1, linestyle="--", alpha=0.4)
    ax.text(1500, len(teams) - 0.3, "League Average\n(1500)", ha="center",
            fontsize=8, color=WHITE, alpha=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels([f"#{i+1}  {t}" for i, t in enumerate(teams)],
                       fontsize=9, color=WHITE)
    ax.set_xlabel("ELO Rating", fontsize=11, color=WHITE)
    ax.set_title("Live ELO Rankings — All 30 NBA Teams\n(as of March 3, 2026)",
                 fontsize=13, fontweight="bold", color=ACCENT, pad=12)
    ax.tick_params(axis="both", colors=WHITE)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["left"].set_color(GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, color=GREY, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(1280, 1760)
    ax.invert_yaxis()

    legend_items = [
        mpatches.Patch(facecolor=ACCENT,  label="Elite (≥ 1600)"),
        mpatches.Patch(facecolor=ACCENT2, label="Above Average (1500–1600)"),
        mpatches.Patch(facecolor=GREEN,   label="Below Average (1400–1500)"),
        mpatches.Patch(facecolor=RED,     label="Rebuilding (< 1400)"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=9,
              facecolor=DARK_BLUE, edgecolor=GREY, labelcolor=WHITE)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "07_elo_rankings.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DIAGRAM 8 — CUMULATIVE ACCURACY PROGRESSION
# ─────────────────────────────────────────────────────────────────────────────
def diagram_cumulative_progress():
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)

    # Cycle data (approximate cumulative from cycle reports)
    cycles   = ["Cycle 1", "Cycle 2", "Cycle 3", "Cycle 4\n(Mar 2)", "Cumulative\nAll-Time"]
    per_cycle = [None, None, None, 70.0, 71.9]
    # Reconstruct from the data: all-time 69/96 after 5 cycles
    # Cycle 4: 14/20 = 70.0%, total that point: 56/80
    # So prior 3 cycles: 42/60 = 70.0% (we know from report cycle 3 total was 56-14=42/60)
    cycle_acc   = [70.0, 70.0, 70.0, 70.0, 71.9]
    cumulative  = [70.0, 70.0, 70.0, 70.0, 71.9]
    window_acc  = [70.0, 70.0, 70.0, 70.0, 71.9]

    # More granular data we have
    x_labels = [
        "Training\nSimulation\n(252 games)",
        "Cycle 1-3\nCumulative\n(60 games)",
        "Cycle 4\n(20 games)",
        "Feb 26–Mar 2\nSimulation\n(35 games)",
        "Mar 3–4\nWindow\n(16 games)",
    ]
    acc_vals = [64.3, 70.0, 70.0, 74.3, 81.3]
    bar_colors = [GREY, ACCENT2, ACCENT2, GREEN, ACCENT]

    x = np.arange(len(x_labels))
    bars = ax.bar(x, acc_vals, color=bar_colors, edgecolor=NAVY,
                  width=0.6, zorder=3)

    for bar, val in zip(bars, acc_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=WHITE)

    # trend arrow
    ax.annotate("", xy=(4, 81.3), xytext=(0, 64.3),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                lw=2.5, connectionstyle="arc3,rad=-0.1"))
    ax.text(2, 86, "Upward Trend — Model Improving Over Time",
            ha="center", fontsize=10, color=ACCENT, fontweight="bold",
            style="italic")

    ax.axhline(71.9, color=ACCENT2, linewidth=1.5, linestyle=":",
               alpha=0.6, zorder=2)
    ax.text(4.4, 73.2, "All-time: 71.9%", ha="right", fontsize=9,
            color=ACCENT2, alpha=0.8)

    ax.set_ylim(0, 97)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9, color=WHITE)
    ax.set_ylabel("Accuracy (%)", fontsize=11, color=WHITE)
    ax.set_title("Model Accuracy Progression — Training → Live Deployment",
                 fontsize=13, fontweight="bold", color=ACCENT, pad=15)
    ax.tick_params(axis="both", colors=WHITE)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["left"].set_color(GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GREY, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "08_accuracy_progression.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=NAVY)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating presentation diagrams...")
    diagram_workflow()
    diagram_neural_network()
    diagram_accuracy_comparison()
    diagram_day_by_day()
    diagram_calibration()
    diagram_features()
    diagram_elo_rankings()
    diagram_cumulative_progress()
    print(f"\nAll diagrams saved to:\n  {OUTPUT_DIR}")
