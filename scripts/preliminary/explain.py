"""Train the proposed model once and print per-aspect predictions and scores
for a few hand-written sentences.

    python scripts/preliminary/explain.py --data data
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "src"))

import argparse

import pandas as pd
import torch
from transformers import AutoTokenizer

from data import load_all, split_train_val, make_collate, LABELS
from engine import train_run
from run_experiments import CFG

EXAMPLES = [
    ("The food was amazing, but the service was slow and the staff was rude.", ["food", "service", "staff"]),
    ("The battery life is great but the screen is dim.", ["battery life", "screen"]),
]


@torch.no_grad()
def explain(model, tok, sentence, aspects, device, max_len=128):
    model.eval(); out = []
    for a in aspects:
        enc = tok(sentence, a, truncation="only_first", max_length=max_len, return_tensors="pt").to(device)
        logits, s, _ = model(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
        p = logits.float().softmax(-1)[0].cpu().numpy()
        out.append(dict(aspect=a, prediction=LABELS[int(p.argmax())], p_neg=round(float(p[0]), 3),
                        p_neu=round(float(p[1]), 3), p_pos=round(float(p[2]), 3), score_s=round(float(s), 3)))
    return pd.DataFrame(out).sort_values("score_s", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model_name", default=CFG["model_name"])
    ap.add_argument("--save", default="", help="optional path to save the trained weights")
    args = ap.parse_args()
    cfg = dict(CFG, model_name=args.model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dfs, _ = load_all(args.data)
    train_df, val_df = split_train_val(dfs["rest_train"], cfg["val_frac"], seed=42)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model, _ = train_run(cfg, "aspect", cfg["lam"], 42, train_df, val_df, make_collate(tok, cfg["max_len"]), device,
                         opts=dict(sep_token_id=tok.sep_token_id))
    if args.save:
        torch.save(model.state_dict(), args.save)
    for sent, asp in EXAMPLES:
        print("\n" + sent)
        print(explain(model, tok, sent, asp, device).to_string())
