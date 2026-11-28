"""Overview figures for the README, drawn from the saved tables (no training).

    python scripts/make_readme_figures.py      # writes figures/readme/*.png

research_summary.png  architecture + key result comparison (the landing-page figure)
headline_ranking.png  ranking accuracy of the four BERT models (results section)
data_overview.png     dataset sizes after preprocessing
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.patches import FancyBboxPatch   # noqa: E402
import pandas as pd               # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TAB = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures", "readme")
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#a3a3a3"
BLUE, ORANGE, TEAL = "#257de0", "#eb6834", "#2a9d8f"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def mean_sd(cell):
    m, s = str(cell).split("±")
    return float(m), float(s)


def _box(ax, x, y, w, h, text, fc="#ffffff", ec=BASE, fs=9.5, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3,
                                                                    shrinkA=0, shrinkB=0))


def research_summary():
    t = pd.read_csv(os.path.join(TAB, "tables", "main_comparison.csv"), index_col=0)
    fig = plt.figure(figsize=(13.5, 5.2))
    # ---- left: architecture -------------------------------------------------------------
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.02, 0.95, "Architecture", fontsize=13, fontweight="bold", color=INK)
    _box(ax, 0.02, 0.70, 0.30, 0.13, "[CLS] sentence [SEP] aspect [SEP]\n\"…the keyboard is terrible\" · keyboard", fs=8.8)
    _box(ax, 0.02, 0.49, 0.30, 0.12, "BERT-base encoder", fc="#e8f1fc", ec=BLUE, bold=True)
    _box(ax, 0.02, 0.24, 0.30, 0.16, "Aspect-aware attention pooling\naspect tokens = query · sentence only\n+ distance prior  →  z", fs=8.8)
    _arrow(ax, 0.17, 0.70, 0.17, 0.61); _arrow(ax, 0.17, 0.49, 0.17, 0.40)
    heads = [("Positivity  r_P = w_P · z", 0.68, True), ("Opinion strength  r_S = w_S · z", 0.47, True),
             ("Polarity class  softmax(Wz + b)", 0.26, False)]
    for txt, y, ours in heads:
        _box(ax, 0.42, y, 0.26, 0.12, txt, fc="#fdebe3" if ours else "#ffffff", ec=ORANGE if ours else BASE, fs=9.2,
             bold=ours)
        _arrow(ax, 0.32, 0.32, 0.42, y + 0.06)
    _box(ax, 0.75, 0.57, 0.23, 0.23, "Pairwise hinge loss\nordered pairs (gap > 0.5)\nsame dataset only:\nSemEval labels +\nDimABSA valence", fs=8.6)
    _box(ax, 0.75, 0.26, 0.23, 0.12, "Cross-entropy\n(SemEval labels)", fs=8.6)
    _arrow(ax, 0.68, 0.74, 0.75, 0.70); _arrow(ax, 0.68, 0.53, 0.75, 0.64); _arrow(ax, 0.68, 0.32, 0.75, 0.32)
    ax.text(0.02, 0.10, "Scores are relative: they rank aspects within a sentence, across reviews (brands),\n"
            "and resolve comparative sentences zero-shot.", fontsize=9, color=INK2, va="center")
    # ---- right: key result ----------------------------------------------------------------
    models = [("BERT-CLS (classifier scores)", "BERT-CLS (scores from classifier)"),
              ("Classifier, aspect pooling", "Aspect pooling, classification only"),
              ("Pointwise regression, same data", "Pointwise regression"),
              ("Relative attributes (ours)", "RA (final, tuned)")]
    panels = [("dimRest_positivity_rank_acc", "Positivity", (80, 90)),
              ("dimRest_opinion_strength_rank_acc", "Opinion strength", (62, 81))]
    for k, (col, title, xl) in enumerate(panels):
        ax2 = fig.add_axes([0.715 + k * 0.148, 0.22, 0.125, 0.58])
        for y, (label, key) in enumerate(models[::-1]):
            m, sd = mean_sd(t.loc[key, col])
            ours = "ours" in label
            c = ORANGE if ours else BLUE
            ax2.errorbar(m, y, xerr=sd, fmt="o", ms=8 if ours else 6.5, color=c, ecolor=c, elinewidth=2,
                         markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax2.text(m, y + 0.28, f"{m:.1f}", ha="center", fontsize=8.5, color=INK,
                     fontweight="bold" if ours else "normal")
        ax2.set_xlim(*xl); ax2.set_ylim(-0.6, 3.7)
        ax2.set_yticks(range(4))
        ax2.set_yticklabels([l for l, _ in models[::-1]] if k == 0 else [], fontsize=9)
        ax2.tick_params(axis="y", length=0); ax2.tick_params(axis="x", labelsize=8)
        ax2.grid(axis="x", color=GRID); ax2.set_axisbelow(True)
        ax2.set_title(title, fontsize=10.5, fontweight="bold", color=INK, loc="left")
    fig.text(0.57, 0.95, "Key result: closer to human ratings", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.57, 0.885, "pairwise accuracy vs. DimABSA human valence, restaurants, BERT-base, mean ± sd over 3 seeds (%)",
             fontsize=8.5, color=INK2)
    fig.text(0.57, 0.08, "Same data and encoder: pairs beat pointwise regression by +1.1 / +1.8 points (3/3 seeds),\n"
             "+2.9 on close pairs; restaurant Macro-F1 77.4%, the highest of the four BERT models.", fontsize=9, color=INK)
    fig.savefig(os.path.join(OUT, "research_summary.png"), facecolor="white")
    plt.close(fig)


def headline():
    t = pd.read_csv(os.path.join(TAB, "tables", "main_comparison.csv"), index_col=0)
    models = [("BERT-CLS (scores from classifier)", "BERT-CLS classifier scores"),
              ("Aspect pooling, classification only", "Aspect pooling, CE only"),
              ("Pointwise regression", "Pointwise regression (same data)"),
              ("RA (final, tuned)", "Relative attributes (ours)")]
    panels = [("dimRest_positivity_rank_acc", "Positivity"), ("dimRest_opinion_strength_rank_acc", "Opinion strength")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        for y, (key, label) in enumerate(models[::-1]):
            m, s = mean_sd(t.loc[key, col])
            ours = "ours" in label
            c = ORANGE if ours else BLUE
            ax.errorbar(m, y, xerr=s, fmt="o", ms=8 if ours else 7, color=c, ecolor=c, elinewidth=2, capsize=0,
                        markeredgecolor="white", markeredgewidth=2, zorder=3)
            ax.text(m + s + 0.5, y, f"{m:.1f}", va="center", color=INK, fontsize=9,
                    fontweight="bold" if ours else "normal")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([l for _, l in models[::-1]])
        ax.set_title(f"{title} ranking, restaurants", loc="left", color=INK, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("pairwise ranking accuracy vs. human ratings (%)")
    axes[0].set_xlim(80, 90.5); axes[1].set_xlim(62, 81)
    fig.suptitle("Learning from pairs ranks aspects closer to human ratings  (mean ± sd, 3 seeds, BERT-base)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "headline_ranking.png"))
    plt.close(fig)


def data_overview():
    t = pd.read_csv(os.path.join(TAB, "eda", "overview.csv"))
    color = {"SemEval-2014": BLUE, "DimABSA": ORANGE, "CompSent-19": TEAL}
    names = {"rest_train": "restaurants train", "rest_test": "restaurants test", "lap_train": "laptops train",
             "lap_test": "laptops test", "rest_dev": "restaurants dev", "BETTER/WORSE kept": "BETTER/WORSE sentences"}
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    for i, r in t.iterrows():
        n = r.aspects if r.dataset != "CompSent-19" else r.sentences
        ax.barh(i, n, height=0.72, color=color[r.dataset], edgecolor="white", linewidth=2)
        ax.text(n + 40, i, f"{int(n):,}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{d} · {names.get(s, s)}" for d, s in zip(t.dataset, t.split)])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel("aspects (CompSent-19: sentences, each with two objects)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color.values()]
    ax.legend(handles, ["SemEval-2014 (class labels)", "DimABSA (human valence 1–9)", "CompSent-19 (test only)"],
              frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.17), ncol=3, fontsize=9)
    ax.set_title("Datasets after preprocessing", loc="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "data_overview.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    research_summary()
    headline()
    data_overview()
    print("figures in", OUT)
