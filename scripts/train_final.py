"""Train the final model once and save it as a reusable checkpoint.

The final model is the robustness experiment's "RA [BERT]": relative attributes (positivity and
opinion strength) learned from ordered pairs, with lambda_sim = 0 and margin 1 as chosen on the
DimABSA dev set. The settings are identical to scripts/run_robust.py; this script only trains one
seed and saves the weights instead of discarding them. On a Colab T4 it takes about 15-20 minutes.

    python scripts/train_final.py --data data --dim external/DimABSA2026/task-dataset/track_a/subtask_1/eng \
        --out checkpoints/ra_bert_seed42

The folder written to --out contains the encoder (Hugging Face format), the tokenizer, the heads
(heads.pt) and meta.json with the configuration and the test metrics of this checkpoint.
Use it with scripts/predict.py. Checkpoints are large and are ignored by Git.
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))

import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer

from ra_data import load_all, make_ra_collate, ATTRS
from ra_engine import train_ra
from run_ra import CFG, VARIANTS, MAIN, evaluate_run

REPORTED = {"rest_macro_f1": "77.4 ± 1.7", "dimRest_positivity_rank_acc": "87.2 ± 0.2",
            "dimRest_opinion_strength_rank_acc": "77.3 ± 0.5"}   # README / report, mean ± sd over seeds 42-44


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dim", required=True, help=".../DimABSA2026/task-dataset/track_a/subtask_1/eng")
    ap.add_argument("--out", default="checkpoints/ra_bert_seed42")
    ap.add_argument("--model_name", default="bert-base-uncased")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam_sim", type=float, default=0.0, help="0 = final model (chosen on the dev set)")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use N training rows")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    data, _ = load_all(a.data, a.dim, None, train_domain="rest")
    if a.limit:
        data["train"] = data["train"].sample(min(len(data["train"]), a.limit), random_state=0)
        data["val"] = data["val"].sample(min(len(data["val"]), max(50, a.limit // 4)), random_state=0)
        data["dim_train"] = data["dim_train"].sample(min(len(data["dim_train"]), a.limit), random_state=0)
    data["train_domain"] = "rest"

    tok = AutoTokenizer.from_pretrained(a.model_name)
    collate = make_ra_collate(tok, CFG["max_len"])
    cfg = dict(CFG, epochs=a.epochs, lam_sim=a.lam_sim, margin=a.margin, sep_token_id=tok.sep_token_id)
    variant = dict(VARIANTS[MAIN], model_name=a.model_name, use_sim=a.lam_sim > 0)

    t0 = time.time()
    model, hist = train_ra(cfg, variant, a.seed, data, collate, device)
    res, _, _ = evaluate_run(model, variant, data, None, collate, device, False)
    keys = ["rest_macro_f1", "lap_macro_f1", "dimRest_positivity_rank_acc", "dimLap_positivity_rank_acc",
            "dimRest_opinion_strength_rank_acc", "dimLap_opinion_strength_rank_acc"]
    metrics = {k: round(float(res[k]) * 100, 2) for k in keys if k in res}
    print(f"\ntrained in {(time.time() - t0) / 60:.1f} min; test metrics of this checkpoint (%):")
    for k, v in metrics.items():
        print(f"  {k:<36}{v:>7.2f}" + (f"   (reported over 3 seeds: {REPORTED[k]})" if k in REPORTED else ""))

    os.makedirs(a.out, exist_ok=True)
    model.enc.save_pretrained(os.path.join(a.out, "encoder"))
    tok.save_pretrained(os.path.join(a.out, "encoder"))
    heads = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("enc.")}
    torch.save(heads, os.path.join(a.out, "heads.pt"))
    meta = dict(base_model=a.model_name, seed=a.seed, attrs=[ATTRS[i] for i in model.attrs],
                attr_index=list(model.attrs), bottleneck=model.bottleneck, pooling=model.pooling,
                sep_token_id=tok.sep_token_id, max_len=CFG["max_len"], config=cfg, history=hist,
                test_metrics_percent=metrics, limit=a.limit)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)
    print("checkpoint saved to", a.out)


if __name__ == "__main__":
    main()
