"""Train models on Restaurants and test in-domain (Restaurants) and cross-domain (Laptops).

    python scripts/preliminary/run_experiments.py --data data --out results/preliminary_label_ranking   # original 3 models
    python scripts/preliminary/run_experiments.py --data data --out results/preliminary_label_ranking --suite improved --seeds 42 43 44
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "src"))

import argparse
import json
import os
import re
import time

import pandas as pd
import torch
from transformers import AutoTokenizer

from data import load_all, split_train_val, make_collate, LABELS
from engine import train_run, evaluate

CFG = dict(model_name="bert-base-uncased", max_len=128, batch_size=16, lr=2e-5, epochs=3,
           weight_decay=0.01, warmup_frac=0.1, margin=1.0, lam=0.5, val_frac=0.15)

LAM = "lam"   # placeholder: use the --lam value

# name, pooling, lambda, options
SUITES = {
    "base": [
        ("BERT-CLS (baseline)", "cls", 0.0, {}),
        ("Aspect-pool, CE only", "aspect", 0.0, {}),
        ("Aspect-pool + ranking (ours)", "aspect", LAM, {}),
    ],
    "improved": [
        ("BERT-CLS (baseline)", "cls", 0.0, {}),
        ("Aspect-pool, CE only", "aspect", 0.0, {}),
        ("Aspect-pool + ranking (ours)", "aspect", LAM, {}),
        # v2 pooling: no middle [SEP], aspect taken from inside the sentence, distance prior
        ("v2 pool, CE only", "aspect", 0.0, dict(fix_sep=True, offset_pool=True, dist_decay=0.1)),
        ("v2 pool + ranking", "aspect", LAM, dict(fix_sep=True, offset_pool=True, dist_decay=0.1)),
        ("v2 pool + ranking + balanced", "aspect", LAM, dict(fix_sep=True, offset_pool=True, dist_decay=0.1,
                                                             balanced=True)),
        ("v2 pool + ordinal head + ranking", "aspect", LAM, dict(fix_sep=True, offset_pool=True, dist_decay=0.1,
                                                                 ordinal=True)),
    ],
    "lambda": [(f"Aspect-pool + ranking, lambda={l}", "aspect", l, {}) for l in (0.0, 0.1, 0.25, 0.5, 1.0)],
}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--suite", default="base", choices=list(SUITES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--model_name", default=CFG["model_name"])
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--lam", type=float, default=CFG["lam"])
    ap.add_argument("--margin", type=float, default=CFG["margin"])
    ap.add_argument("--only", nargs="*", default=None, help="run only models whose name contains one of these strings")
    ap.add_argument("--limit", type=int, default=0, help="use only N training rows (smoke test)")
    args = ap.parse_args()
    cfg = dict(CFG, model_name=args.model_name, epochs=args.epochs, lam=args.lam, margin=args.margin)
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    if device == "cpu":
        print("warning: no GPU found, training will be slow")

    dfs, stats = load_all(args.data)
    print(stats.astype(int))
    stats.astype(int).to_csv(os.path.join(args.out, "dataset_stats.csv"))
    train_df, val_df = split_train_val(dfs["rest_train"], cfg["val_frac"], seed=42)
    if args.limit:
        train_df = train_df.sample(args.limit, random_state=0)
        val_df = val_df.sample(min(len(val_df), max(50, args.limit // 4)), random_state=0)
    print(f"train {len(train_df)} | val {len(val_df)} | rest test {len(dfs['rest_test'])} | laptop test {len(dfs['lap_test'])}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    collate = make_collate(tok, cfg["max_len"])
    tests = {"Restaurants test (in-domain)": dfs["rest_test"], "Laptops test (cross-domain)": dfs["lap_test"]}

    runs = [(n, p, cfg["lam"] if l == LAM else l, o) for n, p, l, o in SUITES[args.suite]]
    if args.only:
        runs = [r for r in runs if any(k in r[0] for k in args.only)]

    rows, history, details = [], {}, {}
    t0 = time.time()
    for seed in args.seeds:
        for name, pooling, lam, opts in runs:
            print(f"\n=== {name} | seed {seed} ===")
            opts = dict(opts, sep_token_id=tok.sep_token_id)
            model, hist = train_run(cfg, pooling, lam, seed, train_df, val_df, collate, device, opts=opts)
            history[f"{name} | seed {seed}"] = hist
            for tname, tdf in tests.items():
                m, extra = evaluate(model, tdf, collate, device, device == "cuda")
                rows.append(dict(model=name, test=tname, seed=seed, **m))
                details[f"{name} | {tname} | seed {seed}"] = dict(confusion=extra["confusion"],
                                                                  per_class=extra["per_class"])
                pred_df = tdf.copy()
                pred_df["pred"] = [LABELS[i] for i in extra["preds"]]
                pred_df["score_s"] = extra["scores"]
                for i, l in enumerate(LABELS):
                    pred_df[f"p_{l[:3]}"] = extra["probs"][:, i]
                fn = f"preds__{slug(name)}__{'rest' if 'Rest' in tname else 'lap'}__seed{seed}.csv"
                pred_df.to_csv(os.path.join(args.out, fn), index=False)
                print(f"  {tname}: acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
                      f"spearman(p) {m['spearman_prob']:.4f}  spearman(s) {m['spearman_s']:.4f}")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "results_raw.csv"), index=False)
    cols = ["acc", "macro_p", "macro_r", "macro_f1", "spearman_prob", "spearman_s"]
    summary = res.groupby(["test", "model"], sort=False)[cols].mean().round(4)
    if len(args.seeds) > 1:
        std = res.groupby(["test", "model"], sort=False)[["acc", "macro_f1", "spearman_s"]].std().round(4)
        summary = summary.join(std, rsuffix="_std")
    summary.to_csv(os.path.join(args.out, "results_summary.csv"))
    pd.set_option("display.width", 200)
    print(summary.to_string())
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(args.out, "per_class_and_confusion.json"), "w") as f:
        json.dump(details, f, indent=2)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(cfg, seeds=args.seeds, suite=args.suite), f, indent=2)


if __name__ == "__main__":
    main()
