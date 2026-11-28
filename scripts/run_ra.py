"""Main experiments: learning relative attribute representations for ABSA.

    python scripts/run_ra.py --data data --dim DimABSA2026/task-dataset/track_a/subtask_1/eng \
        --comp comparative/Classification/all_data_files --out results/main_experiments --suite all \
        --seeds 42 43 44 --abl_seeds 42 43 44 --cross_seeds 42 43 44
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

from ra_data import load_all, make_ra_collate, compsent_as_aspects, plain_aspects, ATTRS
from ra_engine import train_ra, predict
import ra_eval as E

CFG = dict(model_name="bert-base-uncased", max_len=128, batch_size=16, lr=2e-5, epochs=3,
           weight_decay=0.01, warmup_frac=0.1, margin=1.0, delta_order=0.5, delta_sim=0.25,
           lam_order=1.0, lam_sim=0.1, head_lr=1e-3)

# attrs: 0 positivity, 1 opinion strength |V-5|, 2 arousal
# loss: "pairwise" = relative attributes (ordered + similar pairs), "pointwise" = absolute regression,
#       "none" = cross-entropy only (attribute scores are then read off the classifier)
MAIN = "RA: relative attributes (P+S, pairwise, DimABSA)"
_main = dict(attrs=(0, 1), use_dim=True, use_sim=True, bottleneck=False, loss="pairwise")
VARIANTS = {
    MAIN: _main,
    "Baseline: BERT-CLS (classifier scores)": dict(_main, use_dim=False, loss="none", pooling="cls"),
    "Baseline: aspect pooling, CE only (classifier scores)": dict(_main, use_dim=False, loss="none"),
    "Baseline: pointwise (P+S, absolute regression, DimABSA)": dict(_main, loss="pointwise"),
    "Ablation: no similar pairs": dict(_main, use_sim=False),
    "Ablation: labels only (no DimABSA pairs)": dict(_main, use_dim=False),
    "Ablation: + arousal (P+S+A)": dict(_main, attrs=(0, 1, 2)),
    "Ablation: bottleneck (classifier sees only r)": dict(_main, bottleneck=True),
    "Ablation: no positivity ranking loss": dict(_main, rank_attrs=(1,)),
    "Ablation: no opinion-strength ranking loss": dict(_main, rank_attrs=(0,)),
    "Ablation: no classification objective": dict(_main, use_ce=False),
}
CORE = list(VARIANTS)[:4]                     # main model and baselines: always all seeds
ABLATIONS = list(VARIANTS)[4:]
CROSS = [MAIN, "Baseline: pointwise (P+S, absolute regression, DimABSA)"]   # also trained on laptops
EXTRA = list(VARIANTS)[-3:]                   # component ablations (separate run)
SUITES = {"main": [MAIN], "core": CORE, "all": list(VARIANTS), "extra": [MAIN] + EXTRA}
PAIRED_METRICS = [("rest_test", "macro_f1", None), ("lap_test", "macro_f1", None),
                  ("dim_rest_test", "rank_acc", "positivity"), ("dim_lap_test", "rank_acc", "positivity"),
                  ("dim_rest_test", "spearman", "positivity"), ("dim_lap_test", "spearman", "positivity"),
                  ("dim_rest_test", "rank_acc", "opinion_strength"), ("dim_lap_test", "rank_acc", "opinion_strength")]


def evaluate_run(model, variant, data, cs_rows, collate, device, keep_artifacts, n_boot=1000):
    """Returns (metrics, artifacts, kept predictions for paired tests)."""
    from_probs = variant.get("loss", "pairwise") == "none"
    attrs = [0, 1] if from_probs else list(variant["attrs"])
    out, art = {}, {}
    pr = {}
    use_ce = variant.get("use_ce", True)
    keys = ["train", "rest_test", "lap_test", "dim_rest_test", "dim_lap_test", "dim_dev"]
    for k in keys:
        pr[k] = predict(model, data[k], collate, device)
    pr["conflict"] = predict(model, plain_aspects(data["conflict"]), collate, device)
    if from_probs:                                   # no trained heads: scores from the classifier
        pr = {k: (p, E.classifier_scores(p)) for k, (p, _) in pr.items()}

    # classification (from z; from r in the bottleneck ablation)
    for k, tag in [("rest_test", "rest"), ("lap_test", "lap")]:
        y = data[k].y.values
        cls = E.classification(pr[k][0], y)
        cls["macro_f1_lo"], cls["macro_f1_hi"] = E.bootstrap_ci("macro_f1", pr[k][0].argmax(1), y, n_boot)
        for m, v in cls.items():
            out[f"{tag}_{m}"] = v if use_ce else np.nan   # no classifier trained: no classification result
    # Objective 1: relative attribute ranking against human scores (DimABSA) and labels (SemEval)
    out.update(E.attribute_ranking(pr["dim_rest_test"][1], attrs, data["dim_rest_test"], 0.5, "dimRest_", True))
    out.update(E.attribute_ranking(pr["dim_lap_test"][1], attrs, data["dim_lap_test"], 0.5, "dimLap_", True))
    out.update(E.attribute_ranking(pr["rest_test"][1], attrs, data["rest_test"], 0.5, "semRest_"))
    out.update(E.attribute_ranking(pr["lap_test"][1], attrs, data["lap_test"], 0.5, "semLap_"))
    for k, tag in [("dim_rest_test", "dimRest"), ("dim_lap_test", "dimLap")]:
        for name in ["positivity", "opinion_strength"]:
            c = E.col(attrs, name)
            g = data[k][f"t_{name}"].to_numpy(float)
            for kind in ["rank_acc", "spearman"]:
                lo, hi = E.bootstrap_ci(kind, pr[k][1][:, c], g, n_boot)
                out[f"{tag}_{name}_{kind}_lo"], out[f"{tag}_{name}_{kind}_hi"] = lo, hi
            # absolute accuracy after a linear map fitted on the DimABSA restaurant dev set
            # (only when training on restaurants, so the dev set is not from the test domain)
            if data.get("train_domain", "rest") == "rest":
                gd = data["dim_dev"][f"t_{name}"].to_numpy(float)
                out[f"{tag}_{name}_rmse_cal"] = E.calibrated_rmse(pr["dim_dev"][1][:, c], gd, pr[k][1][:, c], g)
    # Objective 1: zero-shot conflict (never seen in training)
    Rtr, ytr = pr["train"][1], data["train"].y.values
    for tag, k in [("rest", "rest_test"), ("lap", "lap_test")]:
        cm = (data["conflict"].part == tag).values
        Rt = np.vstack([pr[k][1], pr["conflict"][1][cm]])
        yt = np.concatenate([data[k].y.values, np.full(cm.sum(), 3)])
        for m, v in E.zero_shot_conflict(Rtr, ytr, Rt, yt, attrs).items():
            out[f"{tag}_{m}"] = v
    # Objective 2a: within-sentence ordering
    for k, tag in [("dim_rest_test", "dimRest"), ("dim_lap_test", "dimLap"), ("rest_test", "semRest"), ("lap_test", "semLap")]:
        acc, n = E.within_sentence(pr[k][1], attrs, data[k])
        out[f"{tag}_within_sent_acc"], out[f"{tag}_within_sent_pairs"] = acc, n
    # Objective 2b: across entities (aspects and brands) vs human valence
    tabs = {"rest_aspects": E.entity_table(pr["dim_rest_test"][1], attrs, data["dim_rest_test"]),
            "lap_aspects": E.entity_table(pr["dim_lap_test"][1], attrs, data["dim_lap_test"]),
            "lap_brands": E.entity_table(pr["dim_lap_test"][1], attrs, data["dim_lap_test"], kind="brand")}
    for name, tab in tabs.items():
        for m, v in E.entity_agreement(tab).items():
            out[f"{name}_{m}"] = v
    # Objective 2c: CompSent-19 (never trained on) and transitivity of aggregated preferences
    if cs_rows is not None:
        Rc = predict(model, cs_rows, collate, device)
        Rc = E.classifier_scores(Rc[0]) if from_probs else Rc[1]
        out.update(E.compsent_metrics(Rc, attrs, cs_rows, data["compsent"]))
        out.update(E.compsent_cycles(Rc, attrs, cs_rows, data["compsent"]))

    kept = {"rest_test": pr["rest_test"][0].argmax(1) if use_ce else None,
            "lap_test": pr["lap_test"][0].argmax(1) if use_ce else None}
    for k in ["dim_rest_test", "dim_lap_test"]:
        for name in ["positivity", "opinion_strength"]:
            kept[(k, name)] = pr[k][1][:, E.col(attrs, name)]

    if keep_artifacts:
        art["tabs"] = tabs
        art["descriptions"] = {k: E.relative_descriptions(t) for k, t in tabs.items()}
        names = [ATTRS[a] for a in attrs]
        sc = data["rest_test"][["sentence", "aspect", "label"]].copy()
        sc[names] = pr["rest_test"][1]
        cf = data["conflict"][data["conflict"].part == "rest"][["sentence", "aspect", "label"]].copy()
        cf[names] = pr["conflict"][1][(data["conflict"].part == "rest").values]
        art["scatter"] = pd.concat([sc, cf], ignore_index=True)
        dr = data["dim_rest_test"][["sid", "sentence", "aspect", "V", "A"]].copy()
        dr[names] = pr["dim_rest_test"][1]
        art["dim_rest_scores"] = dr
    return out, art, kept


def paired_tests(kept, data, main=MAIN, n_boot=1000):
    """Main model minus every other model, same seed, same resampled test items."""
    rows = []
    for (name, seed, dom), kp in kept.items():
        if name == main or dom != "rest" or (main, seed, dom) not in kept:
            continue
        km = kept[(main, seed, dom)]
        for k, kind, attr in PAIRED_METRICS:
            if kind == "macro_f1":
                if km[k] is None or kp[k] is None:
                    continue
                a, b, g = km[k], kp[k], data[k].y.values
            else:
                a, b, g = km[(k, attr)], kp[(k, attr)], data[k][f"t_{attr}"].to_numpy(float)
            d, lo, hi, p = E.paired_bootstrap(kind, a, b, g, n_boot)
            rows.append(dict(seed=seed, vs=name, test=k, metric=kind, attribute=attr or "",
                             diff=d, ci_lo=lo, ci_hi=hi, p_one_sided=p))
    return pd.DataFrame(rows)


def run_plan(seeds, abl_seeds, cross_seeds, suite="all"):
    """(train_domain, variant name, seed) in run order: core models, ablations, laptop-trained."""
    plan = []
    for seed in seeds:
        plan += [("rest", n, seed) for n in CORE if n in SUITES[suite]]
    for seed in abl_seeds:
        plan += [("rest", n, seed) for n in ABLATIONS if n in SUITES[suite]]
    for seed in cross_seeds:
        plan += [("lap", n, seed) for n in CROSS if n in SUITES[suite]]
    return plan


def run_name(name, dom):
    return name if dom == "rest" else f"{name} [trained on laptops]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dim", required=True, help=".../DimABSA2026/task-dataset/track_a/subtask_1/eng")
    ap.add_argument("--comp", default="", help=".../comparative/Classification/all_data_files")
    ap.add_argument("--out", default="results/main_experiments")
    ap.add_argument("--suite", default="all", choices=list(SUITES), help="extra = main + the 3 component ablations")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--abl_seeds", type=int, nargs="*", default=[42, 43, 44])
    ap.add_argument("--cross_seeds", type=int, nargs="*", default=[42, 43, 44])
    ap.add_argument("--model_name", default=CFG["model_name"])
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use N training rows")
    args = ap.parse_args()
    cfg = dict(CFG, model_name=args.model_name, epochs=args.epochs)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    datas, infos = {}, {}
    for dom in ["rest", "lap"]:
        d, info = load_all(args.data, args.dim, args.comp or None, train_domain=dom)
        if args.limit:
            d["train"] = d["train"].sample(min(len(d["train"]), args.limit), random_state=0)
            d["val"] = d["val"].sample(min(len(d["val"]), max(50, args.limit // 4)), random_state=0)
            d["dim_train"] = d["dim_train"].sample(min(len(d["dim_train"]), args.limit), random_state=0)
        d["train_domain"] = dom
        datas[dom], infos[dom] = d, dict(info, sizes={k: len(v) for k, v in d.items() if hasattr(v, "__len__") and not isinstance(v, str)})
    print(json.dumps(infos, indent=1))
    json.dump(infos, open(os.path.join(args.out, "data_info.json"), "w"), indent=2)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    cfg["sep_token_id"] = tok.sep_token_id
    collate = make_ra_collate(tok, cfg["max_len"])
    cs_rows = compsent_as_aspects(datas["rest"]["compsent"]) if "compsent" in datas["rest"] else None

    rows, hist_all, kept = [], {}, {}
    t0 = time.time()
    plan = run_plan(args.seeds, args.abl_seeds, args.cross_seeds, args.suite)
    for i, (dom, name, seed) in enumerate(plan, 1):
        v, data, label = VARIANTS[name], datas[dom], run_name(name, dom)
        print(f"\n=== [{i}/{len(plan)}] {label} | seed {seed} ===")
        model, hist = train_ra(cfg, v, seed, data, collate, device)
        hist_all[f"{label} | seed {seed}"] = hist
        keep = seed == args.seeds[0] and dom == "rest"
        res, art, kp = evaluate_run(model, v, data, cs_rows, collate, device, keep)
        kept[(name, seed, dom)] = kp
        rows.append(dict(model=label, train_domain=dom, seed=seed, **res))
        print("  " + "  ".join(f"{k} {res[k]:.4f}" for k in
                               ["rest_macro_f1", "lap_macro_f1", "dimRest_positivity_rank_acc",
                                "dimLap_positivity_rank_acc", "rest_aspects_kendall_tau"] if k in res))
        if keep:
            tag = "main" if name == MAIN else "".join(ch for ch in name.lower() if ch.isalnum())[:40]
            art["scatter"].to_csv(os.path.join(args.out, f"scatter__{tag}.csv"), index=False)
            art["dim_rest_scores"].to_csv(os.path.join(args.out, f"dim_rest_scores__{tag}.csv"), index=False)
            for k, t in art["tabs"].items():
                t.to_csv(os.path.join(args.out, f"entities_{k}__{tag}.csv"))
                art["descriptions"][k].to_csv(os.path.join(args.out, f"descriptions_{k}__{tag}.csv"), index=False)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "results_raw.csv"), index=False)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    summary = summarise(pd.DataFrame(rows))
    summary.to_csv(os.path.join(args.out, "results_summary.csv"))
    pt = paired_tests(kept, datas["rest"])
    pt.to_csv(os.path.join(args.out, "paired_tests.csv"), index=False)
    json.dump(hist_all, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    print(summary[[k for k in KEY_COLS if k in summary]].to_string())
    if len(pt):  # empty when only the main model was run
        print(pt.groupby(["vs", "test", "metric", "attribute"])[["diff", "ci_lo", "ci_hi"]].mean().round(4).to_string())


KEY_COLS = ["n_seeds", "rest_macro_f1", "lap_macro_f1", "dimRest_positivity_rank_acc", "dimLap_positivity_rank_acc",
            "dimRest_opinion_strength_rank_acc", "dimRest_positivity_kendall", "dimRest_positivity_sim_ratio",
            "dimRest_positivity_rmse_cal", "dimRest_within_sent_acc", "rest_aspects_kendall_tau",
            "lap_brands_kendall_tau", "compsent_macro_f1", "compsent_model_cycle_rate"]


def summarise(res):
    g = res.drop(columns=["seed", "train_domain"]).groupby("model", sort=False)
    summary = g.mean(numeric_only=True).round(4)
    summary = summary.join(g.std(numeric_only=True).round(4), rsuffix="_std")
    summary.insert(0, "n_seeds", g.size())
    return summary


if __name__ == "__main__":
    main()
