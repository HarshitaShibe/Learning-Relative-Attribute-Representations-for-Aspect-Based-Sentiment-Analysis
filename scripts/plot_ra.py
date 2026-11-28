"""Figures for the main experiments.  python scripts/plot_ra.py --res results/main_experiments --out figures/main_experiments"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#52514e"})
C = {"negative": "#eb6834", "neutral": "#2a78d6", "positive": "#1baf7a", "conflict": "#3a3936"}


def attribute_space(res, out):
    df = pd.read_csv(os.path.join(res, "scatter__main.csv"))
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for lab, m in [("negative", "o"), ("neutral", "o"), ("positive", "o"), ("conflict", "x")]:
        d = df[df.label == lab]
        ax.scatter(d.positivity, d.opinion_strength, s=10 if lab != "conflict" else 22, marker=m,
                   alpha=0.45 if lab != "conflict" else 0.9, color=C[lab], label=f"{lab} (n={len(d)})", lw=1)
    means = df[df.label != "conflict"].groupby("label")[["positivity", "opinion_strength"]].mean()
    for lab, r in means.iterrows():
        ax.scatter(r.positivity, r.opinion_strength, s=120, color=C[lab], edgecolor="white", lw=2, zorder=5)
    rel = (means.loc["negative"] + means.loc["positive"]) / 2
    ax.scatter(rel.positivity, rel.opinion_strength, s=150, marker="*", color=C["conflict"], zorder=6,
               label="conflict, described relatively")
    ax.set_xlabel("positivity score"); ax.set_ylabel("opinion strength score")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(out, "attribute_space.png"), dpi=200); plt.close(fig)


def ablation(res, out):
    s = pd.read_csv(os.path.join(res, "results_summary.csv"), index_col=0)
    s = s[~s.index.str.contains("trained on laptops")]
    names = [n.replace("Ablation: ", "").replace("Baseline: ", "") for n in s.index]
    y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(s) + 1.2))
    for k, (col, lab, off, c) in enumerate([("rest_macro_f1", "Restaurants", 0.15, "#2a78d6"),
                                            ("lap_macro_f1", "Laptops", -0.15, "#eb6834")]):
        m = 100 * s[col].values
        e = 100 * s[col + "_std"].values if col + "_std" in s else None
        ax.errorbar(m, y + off, xerr=e, fmt="o", color=c, capsize=3, label=lab)
        for mi, yi in zip(m, y + off):
            ax.text(mi + 0.6, yi, f"{mi:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Macro-F1 (%), trained on restaurants"); ax.grid(axis="x", color="#e4e3df")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0), fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ablation_macro_f1.png"), dpi=200); plt.close(fig)


def ranking(res, out):
    s = pd.read_csv(os.path.join(res, "results_summary.csv"), index_col=0)
    row = s.iloc[0]
    attrs = ["positivity", "opinion_strength"]
    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.arange(len(attrs))
    for k, (p, lab, c) in enumerate([("dimRest_", "Restaurants (in-domain)", "#2a78d6"),
                                      ("dimLap_", "Laptops (cross-domain)", "#eb6834")]):
        v = [100 * row.get(f"{p}{a}_rank_acc", np.nan) for a in attrs]
        b = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=lab, zorder=3)
        for r_, vv in zip(b, v):
            ax.text(r_.get_x() + r_.get_width() / 2, vv + 0.8, f"{vv:.1f}", ha="center", fontsize=8)
    ax.axhline(50, color="#52514e", lw=0.8, ls="--"); ax.text(len(attrs) - 0.55, 51, "chance", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(attrs); ax.set_ylim(40, 100)
    ax.set_ylabel("pairwise ranking accuracy (%)"); ax.grid(axis="y", color="#e4e3df", zorder=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ranking_accuracy.png"), dpi=200); plt.close(fig)


def relative_vs_absolute(res, out):
    """Main model vs baselines on the relative evaluation (mean over seeds, 95% bootstrap interval
    averaged over seeds as error bar)."""
    s = pd.read_csv(os.path.join(res, "results_summary.csv"), index_col=0)
    s = s[(s.index.str.startswith("RA:") | s.index.str.startswith("Baseline:")) & ~s.index.str.contains("laptops")]
    metrics = [("dimRest_positivity_rank_acc", "positivity\nrestaurants"), ("dimLap_positivity_rank_acc", "positivity\nlaptops"),
               ("dimRest_opinion_strength_rank_acc", "opinion strength\nrestaurants"),
               ("dimLap_opinion_strength_rank_acc", "opinion strength\nlaptops")]
    cols = ["#2a78d6", "#8a8984", "#c9c8c3", "#eb6834"]
    w = 0.8 / len(s)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (name, row) in enumerate(s.iterrows()):
        x = np.arange(len(metrics)) + (i - (len(s) - 1) / 2) * w
        v = np.array([100 * row.get(m, np.nan) for m, _ in metrics])
        lo = np.array([100 * row.get(m + "_lo", np.nan) for m, _ in metrics])
        hi = np.array([100 * row.get(m + "_hi", np.nan) for m, _ in metrics])
        ax.bar(x, v, w * 0.95, color=cols[i % len(cols)], zorder=3,
               label=name.split(":", 1)[1].split("(")[0].strip())
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#3a3936", capsize=2, lw=0.8, zorder=4)
    ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels([l for _, l in metrics], fontsize=8)
    ax.set_ylim(40, 95); ax.set_ylabel("pairwise accuracy vs human scores (%)")
    ax.grid(axis="y", color="#e4e3df", zorder=0); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "relative_vs_absolute.png"), dpi=200); plt.close(fig)


def entities(res, out, name="lap_brands", title="Laptop brands"):
    f = os.path.join(res, f"entities_{name}__main.csv")
    if not os.path.exists(f):
        return
    t = pd.read_csv(f, index_col=0)
    if len(t) < 2:
        return
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    t = t.assign(gold_z=z(t.gold_V), pred_z=z(t.pred)).sort_values("gold_z")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(t) + 1.3))
    ax.hlines(y, t[["gold_z", "pred_z"]].min(1), t[["gold_z", "pred_z"]].max(1), color="#c9c8c3")
    ax.scatter(t.gold_z, y, color="#1baf7a", label="human valence (mean)", zorder=3)
    ax.scatter(t.pred_z, y, color="#2a78d6", marker="D", s=22, label="model positivity (mean)", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([f"{k} (n={n})" for k, n in zip(t.index, t.n)], fontsize=8)
    ax.set_xlabel("standardised score"); ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"entities_{name}.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/main_experiments")
    ap.add_argument("--out", default="figures/main_experiments")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    attribute_space(a.res, a.out)
    ablation(a.res, a.out)
    ranking(a.res, a.out)
    relative_vs_absolute(a.res, a.out)
    entities(a.res, a.out, "lap_brands", "Laptop brands")
    entities(a.res, a.out, "rest_aspects", "Restaurant aspects")
    entities(a.res, a.out, "lap_aspects", "Laptop aspects")
    print("figures in", a.out)
