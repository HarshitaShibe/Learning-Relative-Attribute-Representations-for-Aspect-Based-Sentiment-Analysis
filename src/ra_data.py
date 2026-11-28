"""Data: SemEval-2014 (labels), DimABSA English (human valence/arousal) and CompSent-19.

Every row is one (sentence, aspect) with up to three relative-attribute targets:
    positivity        SemEval: label 0/1/2           DimABSA: valence V (1-9)
    opinion_strength  SemEval: 0 neutral, 1 pos/neg  DimABSA: |V - 5|
    arousal           SemEval: unknown (NaN)         DimABSA: arousal A (1-9)
Arousal is reported under its own name: it is activation, not sentiment intensity,
and it correlates strongly with |V - 5| on DimABSA. The main model uses P and S only.
Targets are only compared inside one source, so the two scales never mix.
"""
import os
import re
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data import fix_names, FILES, L2I, split_train_val

ATTRS = ["positivity", "opinion_strength", "arousal"]
SRC_SEMEVAL, SRC_DIM, SRC_OTHER = 0, 1, 2
NAN = float("nan")


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_span(text, aspect):
    """Character span of the first case-insensitive match of the aspect, or (-1, -1)."""
    i = text.lower().find(aspect.lower())
    return (i, i + len(aspect)) if i >= 0 else (-1, -1)


# ---------------------------------------------------------------- SemEval-2014
def parse_semeval(path):
    """Returns (df without conflict, df of conflict aspects)."""
    rows, conf = [], []
    for s in ET.parse(path).getroot().findall("sentence"):
        text = s.find("text").text
        terms = s.find("aspectTerms")
        if terms is None:
            continue
        for t in terms.findall("aspectTerm"):
            r = dict(sentence=text, aspect=t.get("term"), label=t.get("polarity"),
                     sid=s.get("id"), **{"from": int(t.get("from")), "to": int(t.get("to"))})
            (conf if r["label"] == "conflict" else rows).append(r)
    return pd.DataFrame(rows), pd.DataFrame(conf)


def semeval_targets(df):
    df = df.copy()
    y = df.label.map(L2I)
    df["y"] = y.astype(int)
    df["src"] = SRC_SEMEVAL
    df["t_positivity"] = y.astype(float)
    df["t_opinion_strength"] = (y != 1).astype(float)
    df["t_arousal"] = NAN
    return df


def load_semeval(data_dir):
    fix_names(data_dir)
    out, conflicts = {}, {}
    for key, fname in FILES.items():
        df, cf = parse_semeval(os.path.join(data_dir, fname))
        out[key] = semeval_targets(df)
        conflicts[key] = cf
    return out, conflicts


# ---------------------------------------------------------------- DimABSA
DIM_FILES = {
    "rest_train": "eng_restaurant_train_alltasks.jsonl",
    "rest_dev": "eng_restaurant_dev_task1.jsonl",
    "rest_test": "eng_restaurant_test_task1.jsonl",
    "lap_train": "eng_laptop_train_alltasks.jsonl",
    "lap_test": "eng_laptop_test_task1.jsonl",
}


def parse_dimabsa(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        items = d.get("Aspect_VA") or d.get("Quadruplet") or d.get("Triplet") or []
        seen = set()
        for q in items:
            a = q.get("Aspect", "NULL")
            if a == "NULL" or "VA" not in q or a.lower() in seen:
                continue
            seen.add(a.lower())
            v, ar = (float(x) for x in q["VA"].split("#"))
            f, t = find_span(d["Text"], a)
            rows.append(dict(sentence=d["Text"], aspect=a, sid=d["ID"], V=v, A=ar,
                             **{"from": f, "to": t}))
    df = pd.DataFrame(rows)
    df["y"] = -1
    df["src"] = SRC_DIM
    df["t_positivity"] = df.V
    df["t_opinion_strength"] = (df.V - 5.0).abs()
    df["t_arousal"] = df.A
    return df


def load_dimabsa(dim_dir, exclude_sentences=()):
    """dim_dir = .../DimABSA2026/task-dataset/track_a/subtask_1/eng
    Training rows whose sentence also appears in any test set (SemEval or DimABSA) are dropped."""
    out = {k: parse_dimabsa(os.path.join(dim_dir, f)) for k, f in DIM_FILES.items()}
    bad = {_norm(s) for s in exclude_sentences}
    bad |= {_norm(s) for k in ("rest_test", "lap_test") for s in out[k].sentence}
    dropped = {}
    for k in ("rest_train", "lap_train"):
        keep = ~out[k].sentence.map(_norm).isin(bad)
        dropped[k] = int((~keep).sum())
        out[k] = out[k][keep].reset_index(drop=True)
    return out, dropped


# ---------------------------------------------------------------- CompSent-19
def load_compsent(comp_dir, min_agreement=0.6):
    """comp_dir = .../comparative/Classification/all_data_files
    Keeps BETTER / WORSE sentences where both objects can be located."""
    df = pd.concat([pd.read_csv(os.path.join(comp_dir, "experiments", "data.csv")),
                    pd.read_csv(os.path.join(comp_dir, "held-out", "held-out-data.csv"))])
    df = df[df.most_frequent_label.isin(["BETTER", "WORSE"]) &
            (df.most_frequent_percentage >= min_agreement)].copy()
    rows = []
    for _, r in df.iterrows():
        fa, ta = find_span(r.sentence, str(r.object_a))
        fb, tb = find_span(r.sentence, str(r.object_b))
        if fa < 0 or fb < 0:
            continue
        rows.append(dict(cid=r.id, domain=r.domain, sentence=r.sentence, label=r.most_frequent_label,
                         a=str(r.object_a), b=str(r.object_b), fa=fa, ta=ta, fb=fb, tb=tb))
    return pd.DataFrame(rows)


def compsent_as_aspects(cs):
    """Two aspect rows per comparative sentence (object a, object b)."""
    rows = []
    for _, r in cs.iterrows():
        for side, (asp, f, t) in (("a", (r.a, r.fa, r.ta)), ("b", (r.b, r.fb, r.tb))):
            rows.append(dict(sentence=r.sentence, aspect=asp, cid=r.cid, side=side,
                             **{"from": f, "to": t}))
    df = pd.DataFrame(rows)
    df["y"] = -1
    df["src"] = SRC_OTHER
    for a in ATTRS:
        df[f"t_{a}"] = NAN
    return df


def plain_aspects(df):
    """Any (sentence, aspect, from, to) frame with empty targets, for inference only."""
    df = df.copy()
    df["y"] = -1
    df["src"] = SRC_OTHER
    for a in ATTRS:
        df[f"t_{a}"] = NAN
    return df


# ---------------------------------------------------------------- torch
class RADataset(Dataset):
    def __init__(self, df):
        self.s = df.sentence.tolist()
        self.a = df.aspect.tolist()
        self.f = df["from"].astype(int).tolist()
        self.t = df["to"].astype(int).tolist()
        self.y = df.y.astype(int).tolist()
        self.src = df.src.astype(int).tolist()
        self.tg = df[[f"t_{a}" for a in ATTRS]].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.s[i], self.a[i], self.f[i], self.t[i], self.y[i], self.src[i], self.tg[i]


def make_ra_collate(tokenizer, max_len):
    def collate(batch):
        s, a, f, t, y, src, tg = zip(*batch)
        enc = tokenizer(list(s), list(a), truncation="only_first", max_length=max_len,
                        padding=True, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        mask = torch.zeros(enc["input_ids"].shape, dtype=torch.bool)
        # segment ids: 0 = special start token + sentence (+ its separator), 1 = from the first aspect token on.
        # For BERT this equals token_type_ids; RoBERTa returns none, so they are built here for every model.
        seg = torch.zeros(enc["input_ids"].shape, dtype=torch.long)
        for i in range(len(s)):
            sids = enc.sequence_ids(i)
            first_b = next((j for j, sid in enumerate(sids) if sid == 1), None)
            if first_b is not None:
                seg[i, first_b:] = enc["attention_mask"][i, first_b:]        # padding stays 0
            if f[i] < 0:
                continue
            for j, sid in enumerate(sids):
                if sid == 0:
                    st, en = offsets[i, j].tolist()
                    if en > f[i] and st < t[i]:
                        mask[i, j] = True
        enc["token_type_ids"] = seg
        enc["asp_pos_mask"] = mask
        enc["labels"] = torch.tensor(y)
        enc["src"] = torch.tensor(src)
        enc["targets"] = torch.tensor(np.stack(tg))
        return enc
    return collate


def leakage_report(data):
    """Exact (normalised) sentence overlap between every training split and every test split."""
    norm = {k: set(v.sentence.map(_norm)) for k, v in data.items() if isinstance(v, pd.DataFrame) and "sentence" in v}
    train_keys = ["train", "val", "dim_train"]
    test_keys = [k for k in ["rest_test", "lap_test", "dim_rest_test", "dim_lap_test", "compsent"] if k in norm]
    return {f"{a}__{b}": len(norm[a] & norm[b]) for a in train_keys for b in test_keys}


def load_all(data_dir, dim_dir, comp_dir=None, val_frac=0.15, seed=42, train_domain="rest"):
    """train_domain='rest' (default) trains on restaurants; 'lap' trains on laptops
    (SemEval laptop train + DimABSA laptop train) for the reverse cross-domain test."""
    sem, conf = load_semeval(data_dir)
    test_sents = list(sem["rest_test"].sentence) + list(sem["lap_test"].sentence)
    dim, dropped = load_dimabsa(dim_dir, exclude_sentences=test_sents)
    train, val = split_train_val(sem[f"{train_domain}_train"], val_frac, seed=seed)
    conflict = pd.concat([conf["rest_train"].assign(part="rest"), conf["rest_test"].assign(part="rest"),
                          conf["lap_train"].assign(part="lap"), conf["lap_test"].assign(part="lap")],
                         ignore_index=True)
    data = dict(train=train, val=val, rest_test=sem["rest_test"], lap_test=sem["lap_test"],
                dim_train=dim[f"{train_domain}_train"], dim_dev=dim["rest_dev"],
                dim_rest_test=dim["rest_test"], dim_lap_test=dim["lap_test"],
                conflict=conflict)
    if comp_dir:
        data["compsent"] = load_compsent(comp_dir)
    info = dict(train_domain=train_domain, dim_dropped_for_overlap=dropped, sentence_overlap=leakage_report(data))
    return data, info
