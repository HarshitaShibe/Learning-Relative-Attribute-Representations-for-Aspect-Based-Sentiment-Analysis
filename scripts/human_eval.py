"""Small human evaluation of relative positivity (as in Parikh & Grauman's human study).

1) make: sample aspect pairs from the DimABSA restaurant test set and write a form sheet
       python scripts/human_eval.py make --scores results/main_experiments/dim_rest_scores__main.csv --out human_eval
   -> human_eval/form.csv      (give to raters: Google Form or printed sheet)
      human_eval/key.csv       (hidden: model and DimABSA gold order)
      human_eval/responses_template.csv

2) score: after collecting answers in responses.csv (columns: rater, pair_id, answer in A/B/same)
       python scripts/human_eval.py score --dir human_eval
"""
import argparse
import os

import numpy as np
import pandas as pd


def make(scores, out, n_pairs=30, seed=0):
    df = pd.read_csv(scores)
    rng = np.random.default_rng(seed)
    pairs, used = [], set()
    # spread pairs over gold valence gaps: small, medium, large
    bins = [(0.0, 0.75), (0.75, 2.0), (2.0, 9.0)]
    per_bin = n_pairs // len(bins)
    for lo, hi in bins:
        tries = 0
        got = 0
        while got < per_bin and tries < 20000:
            tries += 1
            i, j = rng.integers(0, len(df), 2)
            if i == j or df.sid[i] == df.sid[j] or (i, j) in used or (j, i) in used:
                continue
            gap = abs(df.V[i] - df.V[j])
            if lo <= gap < hi:
                used.add((i, j))
                pairs.append((i, j))
                got += 1
    form, key = [], []
    for pid, (i, j) in enumerate(pairs, 1):
        form.append(dict(pair_id=pid,
                         A_sentence=df.sentence[i], A_aspect=df.aspect[i],
                         B_sentence=df.sentence[j], B_aspect=df.aspect[j],
                         question="Which aspect is talked about MORE POSITIVELY? (A / B / same)"))
        key.append(dict(pair_id=pid, model=("A" if df.positivity[i] > df.positivity[j] else "B"),
                        model_gap=abs(df.positivity[i] - df.positivity[j]),
                        gold=("same" if abs(df.V[i] - df.V[j]) < 0.25 else ("A" if df.V[i] > df.V[j] else "B")),
                        gold_gap=abs(df.V[i] - df.V[j])))
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(form).to_csv(os.path.join(out, "form.csv"), index=False)
    pd.DataFrame(key).to_csv(os.path.join(out, "key.csv"), index=False)
    pd.DataFrame(columns=["rater", "pair_id", "answer"]).to_csv(os.path.join(out, "responses_template.csv"), index=False)
    print(f"wrote {len(form)} pairs to {out}/form.csv")


def fleiss_kappa(table):
    """table: items x categories counts."""
    n = table.sum(1)
    table, n = table[n > 1], n[n > 1]
    p_j = table.sum(0) / table.sum()
    P_i = ((table * (table - 1)).sum(1)) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else np.nan


def score(d):
    key = pd.read_csv(os.path.join(d, "key.csv"))
    resp = pd.read_csv(os.path.join(d, "responses.csv"))
    resp["answer"] = resp.answer.str.strip().str.upper().replace({"SAME": "same"})
    cats = ["A", "B", "same"]
    counts = resp.pivot_table(index="pair_id", columns="answer", values="rater", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=cats, fill_value=0)
    maj = counts.idxmax(axis=1).rename("human")
    m = key.set_index("pair_id").join(maj, how="inner")
    decided = m[m.human != "same"]
    out = dict(
        n_pairs=len(m), n_raters=resp.rater.nunique(),
        fleiss_kappa=fleiss_kappa(counts.values.astype(float)),
        model_vs_human=float((decided.model == decided.human).mean()),
        gold_vs_human=float((decided.gold == decided.human).mean()),
        model_vs_gold=float((m[m.gold != "same"].model == m[m.gold != "same"].gold).mean()),
        human_said_same=int((m.human == "same").sum()),
    )
    pd.Series(out).to_csv(os.path.join(d, "human_eval_summary.csv"))
    m.to_csv(os.path.join(d, "human_eval_pairs.csv"))
    print(pd.Series(out).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--scores", default="results/main_experiments/dim_rest_scores__main.csv")
    ap.add_argument("--out", default="human_eval")
    ap.add_argument("--dir", default="human_eval")
    ap.add_argument("--n_pairs", type=int, default=30)
    a = ap.parse_args()
    make(a.scores, a.out, a.n_pairs) if a.cmd == "make" else score(a.dir)
