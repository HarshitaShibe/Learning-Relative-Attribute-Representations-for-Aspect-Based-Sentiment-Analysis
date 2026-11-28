"""Paired significance tests between two models from the saved prediction files.

McNemar's exact test on which aspects each model gets right, and a paired bootstrap
95% confidence interval for the Macro-F1 difference (B - A).

    python scripts/preliminary/compare.py --out results --a "BERT-CLS (baseline)" --b "Aspect-pool + ranking (ours)"
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "src"))

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from run_experiments import slug


def load(out, name, test, seed):
    f = os.path.join(out, f"preds__{slug(name)}__{test}__seed{seed}.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    return pd.read_csv(f)


def compare(a, b, n_boot=2000, rng=0):
    y = a.label.values
    ca, cb = a.pred.values == y, b.pred.values == y
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())          # b right only, a right only
    p_mc = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    r = np.random.default_rng(rng)
    diffs = []
    for _ in range(n_boot):
        idx = r.integers(0, len(y), len(y))
        diffs.append(f1_score(y[idx], b.pred.values[idx], average="macro") -
                     f1_score(y[idx], a.pred.values[idx], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    d = f1_score(y, b.pred, average="macro") - f1_score(y, a.pred, average="macro")
    return dict(b_only_right=n01, a_only_right=n10, mcnemar_p=round(p_mc, 4),
                macro_f1_diff=round(100 * d, 2), ci95_low=round(100 * lo, 2), ci95_high=round(100 * hi, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = []
    for test, tname in [("rest", "Restaurants (in-domain)"), ("lap", "Laptops (cross-domain)")]:
        rows.append(dict(test=tname, **compare(load(args.out, args.a, test, args.seed),
                                              load(args.out, args.b, test, args.seed))))
    df = pd.DataFrame(rows)
    print(f"A = {args.a}\nB = {args.b}  (seed {args.seed}; diff = B - A, Macro-F1 points)")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(args.out, f"compare__{slug(args.a)}__vs__{slug(args.b)}.csv"), index=False)
