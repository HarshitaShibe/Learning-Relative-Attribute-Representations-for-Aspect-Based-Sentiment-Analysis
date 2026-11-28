"""Overview charts for the README, drawn from the saved tables (no training).

    python scripts/make_readme_figures.py      # writes figures/readme/*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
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
    headline()
    data_overview()
    print("figures in", OUT)
