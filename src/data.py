"""SemEval-2014 Task 4 loading: one row per (sentence, aspect term, polarity).

Aspect terms labelled "conflict" are dropped, because they have no place on a
single negative < neutral < positive scale.
"""
import os
import re
import glob
import shutil
import xml.etree.ElementTree as ET

import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]          # ordinal order
L2I = {l: i for i, l in enumerate(LABELS)}

FILES = {
    "rest_train": "Restaurants_Train_v2.xml",
    "rest_test": "Restaurants_Test_Gold.xml",
    "lap_train": "Laptop_Train_v2.xml",
    "lap_test": "Laptops_Test_Gold.xml",
}
EXPECTED_PAIRS = {"rest_train": 3602, "rest_test": 1120, "lap_train": 2313, "lap_test": 638}


def fix_names(data_dir):
    """Rename browser duplicates such as 'Restaurants_Train_v2 (1).xml' or '..._v2__1_.xml'."""
    for f in glob.glob(os.path.join(data_dir, "*.xml")):
        base = os.path.basename(f)
        clean = re.sub(r"( \(\d+\)|__\d+_)(?=\.xml$)", "", base)
        if clean != base and not os.path.exists(os.path.join(data_dir, clean)):
            shutil.move(f, os.path.join(data_dir, clean))


def parse(path):
    root = ET.parse(path).getroot()
    rows, n_sent, n_terms, n_conflict = [], 0, 0, 0
    for s in root.findall("sentence"):
        n_sent += 1
        text = s.find("text").text
        terms = s.find("aspectTerms")
        if terms is None:
            continue
        for t in terms.findall("aspectTerm"):
            n_terms += 1
            pol = t.get("polarity")
            if pol == "conflict":
                n_conflict += 1
                continue
            rows.append((text, t.get("term"), pol, int(t.get("from", -1)), int(t.get("to", -1))))
    df = pd.DataFrame(rows, columns=["sentence", "aspect", "label", "from", "to"])
    stats = dict(sentences=n_sent, aspect_terms=n_terms, conflict_removed=n_conflict, pairs_used=len(df))
    for l in LABELS:
        stats[l] = int((df.label == l).sum())
    return df, stats


def load_all(data_dir):
    fix_names(data_dir)
    missing = [f for f in FILES.values() if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        raise FileNotFoundError(f"Missing in {data_dir}: {missing}. See data/README.md.")
    dfs, stats = {}, {}
    for key, fname in FILES.items():
        dfs[key], stats[key] = parse(os.path.join(data_dir, fname))
        if stats[key]["pairs_used"] != EXPECTED_PAIRS[key]:
            print(f"warning: {key} has {stats[key]['pairs_used']} pairs, expected {EXPECTED_PAIRS[key]} "
                  f"(check you are using the v2 / Gold files)")
    return dfs, pd.DataFrame(stats).T


def split_train_val(df, val_frac=0.15, seed=42):
    """Stratified split; fixed seed so every model sees the same split."""
    return train_test_split(df, test_size=val_frac, stratify=df.label, random_state=seed)


class ABSADataset(Dataset):
    def __init__(self, df):
        self.s = df.sentence.tolist()
        self.a = df.aspect.tolist()
        self.y = [L2I[x] for x in df.label]
        self.f = df["from"].tolist() if "from" in df else [-1] * len(df)
        self.t = df["to"].tolist() if "to" in df else [-1] * len(df)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.s[i], self.a[i], self.y[i], self.f[i], self.t[i]


def make_collate(tokenizer, max_len):
    """Builds [CLS] sentence [SEP] aspect [SEP]; only the sentence is truncated.

    Also returns `asp_pos_mask`: the tokens of the aspect where it occurs inside
    the sentence (found from the dataset's character offsets). The model only
    uses it when offset pooling is switched on.
    """
    def collate(batch):
        s, a, y, f, t = zip(*batch)
        enc = tokenizer(list(s), list(a), truncation="only_first", max_length=max_len,
                        padding=True, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        mask = torch.zeros(enc["input_ids"].shape, dtype=torch.bool)
        for i in range(len(s)):
            if f[i] < 0:
                continue
            seq = enc.sequence_ids(i)
            for j, sid in enumerate(seq):
                if sid == 0:
                    st, en = offsets[i, j].tolist()
                    if en > f[i] and st < t[i]:
                        mask[i, j] = True
        enc["asp_pos_mask"] = mask
        enc["labels"] = torch.tensor(y)
        return enc
    return collate
