"""Robustness: is the pairwise advantage robust?

Stage A  tune the pairwise loss on the DimABSA restaurant dev set (never on test):
         lambda_sim in {0, 0.1, 0.5} x margin in {0.5, 1.0}, BERT, seed 42. The default
         (0.1, 1.0) is kept unless another setting is at least 0.5 point better on dev.
Stage B  with the chosen setting, compare on 3 seeds:
         RA vs pointwise with BERT, RA with a pair memory bank (more pairs per step, same data),
         and RA vs pointwise with RoBERTa-base (a second encoder).

    python scripts/run_robust.py --data data --dim DimABSA2026/task-dataset/track_a/subtask_1/eng \
        --comp comparative/Classification/all_data_files --out results/robustness --seeds 42 43 44
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from ra_data import load_all, make_ra_collate, compsent_as_aspects
from ra_engine import train_ra, predict
from run_ra import CFG, VARIANTS, MAIN, evaluate_run, summarise, PAIRED_METRICS
import ra_eval as E

ENCODERS = {"BERT": "bert-base-uncased", "RoBERTa": "roberta-base"}
TUNE_GRID = [(ls, m) for ls in (0.0, 0.1, 0.5) for m in (0.5, 1.0)]
BANK_SIZE = 512
MIN_GAIN = 0.005

_ra = VARIANTS[MAIN]
_pw = VARIANTS["Baseline: pointwise (P+S, absolute regression, DimABSA)"]
ROBUST = {
    "RA [BERT]": dict(_ra, model_name=ENCODERS["BERT"]),
    "Pointwise [BERT]": dict(_pw, model_name=ENCODERS["BERT"]),
    "RA + pair bank [BERT]": dict(_ra, model_name=ENCODERS["BERT"], bank=BANK_SIZE),
    "RA [RoBERTa]": dict(_ra, model_name=ENCODERS["RoBERTa"]),
    "Pointwise [RoBERTa]": dict(_pw, model_name=ENCODERS["RoBERTa"]),
}
COMPARISONS = [("RA [BERT]", "Pointwise [BERT]"),
               ("RA + pair bank [BERT]", "Pointwise [BERT]"),
               ("RA + pair bank [BERT]", "RA [BERT]"),
               ("RA [RoBERTa]", "Pointwise [RoBERTa]")]


class Tokenizers:
    """One tokenizer, collate function and separator id per encoder."""
    def __init__(self, max_len):
        self.max_len, self.cache = max_len, {}

    def get(self, name):
        if name not in self.cache:
            tok = AutoTokenizer.from_pretrained(name)
            self.cache[name] = (make_ra_collate(tok, self.max_len), tok.sep_token_id)
        return self.cache[name]


def dev_ranking(model, data, collate, device):
    """Mean pairwise accuracy of P and S on the DimABSA restaurant dev set (selection score)."""
    _, R = predict(model, data["dim_dev"], collate, device)
    accs = []
    for c, name in enumerate(["positivity", "opinion_strength"]):
        acc, _ = E.pair_rank_acc(R[:, c], data["dim_dev"][f"t_{name}"].to_numpy(float), 0.5)
        accs.append(acc)
    return float(np.mean(accs)), accs


def tune(cfg, data, toks, device, seed=42, verbose=True):
    rows = []
    collate, sep = toks.get(ENCODERS["BERT"])
    for ls, m in TUNE_GRID:
        c = dict(cfg, lam_sim=ls, margin=m, sep_token_id=sep)
        v = dict(_ra, model_name=ENCODERS["BERT"], use_sim=ls > 0)
        if verbose:
            print(f"\n--- tune: lambda_sim={ls}  margin={m}")
        model, hist = train_ra(c, v, seed, data, collate, device, verbose=verbose)
        score, (p, s) = dev_ranking(model, data, collate, device)
        rows.append(dict(lam_sim=ls, margin=m, dev_rank_mean=score, dev_P_rank=p, dev_S_rank=s,
                         val_macro_f1=max(h["val_macro_f1"] for h in hist)))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    tab = pd.DataFrame(rows)
    best = tab.sort_values(["dev_rank_mean", "val_macro_f1"], ascending=False).iloc[0]
    # one seed and 340 dev items: keep the default unless another setting is clearly better (>= 0.5 point)
    default = tab[(tab.lam_sim == cfg["lam_sim"]) & (tab.margin == cfg["margin"])]
    if len(default) and best.dev_rank_mean - default.dev_rank_mean.iloc[0] < MIN_GAIN:
        best = default.iloc[0]
    tab["chosen"] = (tab.lam_sim == best.lam_sim) & (tab.margin == best.margin)
    return tab, dict(lam_sim=float(best.lam_sim), margin=float(best.margin))


def save_scores(kept, data, path):
    """Per-item scores for the DimABSA tests, so later analysis can use every seed."""
    out = []
    for k in ["dim_rest_test", "dim_lap_test"]:
        d = data[k][["sid", "sentence", "aspect", "V", "A"]].copy()
        d["test"] = k
        d["item"] = np.arange(len(d))
        for name in ["positivity", "opinion_strength"]:
            d[name] = kept[(k, name)]
        out.append(d)
    pd.concat(out, ignore_index=True).to_csv(path, index=False)


def paired_general(kept, data, comparisons, seeds, n_boot=1000):
    rows = []
    for a_name, b_name in comparisons:
        for seed in seeds:
            if (a_name, seed) not in kept or (b_name, seed) not in kept:
                continue
            ka, kb = kept[(a_name, seed)], kept[(b_name, seed)]
            for k, kind, attr in PAIRED_METRICS:
                if kind == "macro_f1":
                    a, b, g = ka[k], kb[k], data[k].y.values
                else:
                    a, b, g = ka[(k, attr)], kb[(k, attr)], data[k][f"t_{attr}"].to_numpy(float)
                d, lo, hi, p = E.paired_bootstrap(kind, a, b, g, n_boot)
                rows.append(dict(a=a_name, b=b_name, seed=seed, test=k, metric=kind, attribute=attr or "",
                                 diff=d, ci_lo=lo, ci_hi=hi, p_one_sided=p))
    return pd.DataFrame(rows)


def plot_paired(pt, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = pt[pt.metric == "rank_acc"].groupby(["a", "b", "test", "attribute"], sort=False)[["diff", "ci_lo", "ci_hi"]].mean().reset_index()
    q["label"] = q.attribute.str.replace("opinion_strength", "S").str.replace("positivity", "P") + ", " + \
        q.test.str.replace("dim_rest_test", "rest").str.replace("dim_lap_test", "laptop")
    comps = list(dict.fromkeys(zip(q.a, q.b)))
    fig, axes = plt.subplots(1, len(comps), figsize=(3.2 * len(comps), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, comps):
        s = q[(q.a == a) & (q.b == b)]
        y = np.arange(len(s))[::-1]
        d, lo, hi = 100 * s["diff"].values, 100 * s.ci_lo.values, 100 * s.ci_hi.values
        ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", color="#2a78d6", capsize=3)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(s.label, fontsize=8)
        ax.set_title(f"{a}\nminus {b}", fontsize=8.5)
        ax.set_xlabel("pairwise accuracy difference (points)", fontsize=8)
        ax.grid(axis="x", color="#e4e3df")
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dim", required=True)
    ap.add_argument("--comp", default="")
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--skip_tune", action="store_true", help="use CFG's lambda_sim and margin")
    ap.add_argument("--bert", default=ENCODERS["BERT"])
    ap.add_argument("--roberta", default=ENCODERS["RoBERTa"])
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ENCODERS.update(BERT=args.bert, RoBERTa=args.roberta)
    run(args.data, args.dim, args.comp or None, args.out, args.seeds, not args.skip_tune, args.epochs, args.limit)


def run(data_dir, dim_dir, comp_dir, out_dir, seeds, do_tune=True, epochs=CFG["epochs"], limit=0):
    for name, v in ROBUST.items():                    # encoders may have been changed (smoke tests)
        v["model_name"] = ENCODERS["RoBERTa"] if "[RoBERTa]" in name else ENCODERS["BERT"]
    os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    data, info = load_all(data_dir, dim_dir, comp_dir, train_domain="rest")
    if limit:
        data["train"] = data["train"].sample(min(len(data["train"]), limit), random_state=0)
        data["val"] = data["val"].sample(min(len(data["val"]), max(50, limit // 4)), random_state=0)
        data["dim_train"] = data["dim_train"].sample(min(len(data["dim_train"]), limit), random_state=0)
    data["train_domain"] = "rest"
    json.dump(info, open(os.path.join(out_dir, "data_info.json"), "w"), indent=2)
    cfg = dict(CFG, epochs=epochs)
    toks = Tokenizers(cfg["max_len"])
    cs_rows = compsent_as_aspects(data["compsent"]) if "compsent" in data else None
    t0 = time.time()

    if do_tune:
        tab, best = tune(cfg, data, toks, device)
        tab.to_csv(os.path.join(out_dir, "tuning_dev.csv"), index=False)
        print(tab.round(4).to_string(), "\nchosen:", best)
    else:
        best = dict(lam_sim=cfg["lam_sim"], margin=cfg["margin"])
    cfg.update(best)
    json.dump(dict(cfg, encoders=ENCODERS, bank=BANK_SIZE), open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    rows, kept, hist_all = [], {}, {}
    plan = [(name, seed) for seed in seeds for name in ROBUST]
    for i, (name, seed) in enumerate(plan, 1):
        v = dict(ROBUST[name])
        if v.get("loss") == "pairwise":
            v["use_sim"] = cfg["lam_sim"] > 0
        collate, sep = toks.get(v["model_name"])
        c = dict(cfg, sep_token_id=sep)
        print(f"\n=== [{i}/{len(plan)}] {name} | seed {seed} | {(time.time() - t0) / 60:.0f} min so far ===")
        model, hist = train_ra(c, v, seed, data, collate, device)
        hist_all[f"{name} | seed {seed}"] = hist
        res, _, kp = evaluate_run(model, v, data, cs_rows, collate, device, False)
        kept[(name, seed)] = kp
        slug = "".join(ch for ch in name.lower() if ch.isalnum())
        save_scores(kp, data, os.path.join(out_dir, "scores", f"{slug}__seed{seed}.csv"))
        rows.append(dict(model=name, train_domain="rest", seed=seed, **res))
        print("  rest F1 %.4f | P rank rest %.4f lap %.4f | S rank rest %.4f" % (
            res["rest_macro_f1"], res["dimRest_positivity_rank_acc"], res["dimLap_positivity_rank_acc"],
            res["dimRest_opinion_strength_rank_acc"]))
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "results_raw.csv"), index=False)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    summary = summarise(pd.DataFrame(rows))
    summary.to_csv(os.path.join(out_dir, "results_summary.csv"))
    pt = paired_general(kept, data, COMPARISONS, seeds)
    pt.to_csv(os.path.join(out_dir, "paired_tests.csv"), index=False)
    json.dump(hist_all, open(os.path.join(out_dir, "history.json"), "w"), indent=2)
    plot_paired(pt, os.path.join(out_dir, "paired_differences.png"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return summary, pt


if __name__ == "__main__":
    main()
