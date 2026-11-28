"""Score new sentences with a trained checkpoint (from scripts/train_final.py).

For every aspect the model returns the sentiment class probabilities and the two relative
attributes. The attribute scores are relative: compare them between aspects; their absolute
value has no fixed meaning.

    python scripts/predict.py --model checkpoints/ra_bert_seed42 \
        --sentence "The food was amazing but the service was painfully slow" --aspects food service
    python scripts/predict.py --model checkpoints/ra_bert_seed42 --csv my_aspects.csv --out scored.csv
        (the CSV needs the columns: sentence, aspect)
"""

import os as _os
import sys as _sys

# make the library modules in src/ importable when this script is run from the repository root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))

import argparse
import json
import os

import pandas as pd
import torch
from transformers import AutoTokenizer

from ra_data import find_span, plain_aspects, make_ra_collate
from ra_engine import predict
from ra_model import RAModel

LABELS = ["negative", "neutral", "positive"]


def load_checkpoint(path, device):
    meta = json.load(open(os.path.join(path, "meta.json")))
    enc_dir = os.path.join(path, "encoder")
    model = RAModel(enc_dir, attrs=meta["attr_index"], bottleneck=meta["bottleneck"],
                    sep_token_id=meta["sep_token_id"], pooling=meta["pooling"])
    missing, unexpected = model.load_state_dict(torch.load(os.path.join(path, "heads.pt"), map_location="cpu"),
                                                strict=False)
    assert not unexpected and all(k.startswith("enc.") for k in missing), (missing, unexpected)
    tok = AutoTokenizer.from_pretrained(enc_dir)
    return model.to(device).eval(), make_ra_collate(tok, meta["max_len"]), meta


def score(model, collate, meta, rows, device):
    df = pd.DataFrame(rows, columns=["sentence", "aspect"])
    spans = [find_span(s, a) for s, a in zip(df.sentence, df.aspect)]
    df["from"], df["to"] = [f for f, _ in spans], [t for _, t in spans]
    probs, R = predict(model, plain_aspects(df), collate, device)
    out = df[["sentence", "aspect"]].copy()
    out["predicted"] = [LABELS[i] for i in probs.argmax(1)]
    for j, lab in enumerate(LABELS):
        out[f"p_{lab}"] = probs[:, j].round(3)
    for j, name in enumerate(meta["attrs"]):
        out[name] = R[:, j].round(3)
    out["aspect_found_in_sentence"] = df["from"] >= 0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint folder written by scripts/train_final.py")
    ap.add_argument("--sentence")
    ap.add_argument("--aspects", nargs="+")
    ap.add_argument("--csv", help="CSV with columns sentence, aspect")
    ap.add_argument("--out", help="write the scores to this CSV")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, collate, meta = load_checkpoint(a.model, device)
    if a.csv:
        rows = pd.read_csv(a.csv)[["sentence", "aspect"]].values.tolist()
    elif a.sentence and a.aspects:
        rows = [(a.sentence, asp) for asp in a.aspects]
    else:
        ap.error("give --sentence with --aspects, or --csv")
    out = score(model, collate, meta, rows, device)
    if a.out:
        out.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns=["sentence"]).to_string(index=False))
    if not a.csv and len(rows) > 1:
        order = out.sort_values("positivity", ascending=False).aspect.tolist()
        print("\nmost to least positively described:", " > ".join(order))
