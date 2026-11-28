"""Demo: compare aspects with the learned relative attributes, using the saved test-set scores.

No GPU, no training and no dataset download are needed: the script reads the per-aspect scores
that the final model (RA, BERT-base) wrote for the DimABSA test sets during the robustness
experiment (results/robustness/scores/). Every number it prints is a real model output next to
the human DimABSA rating.

    python demo/compare_aspects.py                          # default example sentence
    python demo/compare_aspects.py --find "battery"         # sentences containing a word
    python demo/compare_aspects.py --sid rest26_aspect_va_test_688 --seed 43
    python demo/compare_aspects.py --brands                 # laptop brands ranked across reviews
"""
import argparse
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCORES = os.path.join(ROOT, "results", "robustness", "scores", "rabert__seed{seed}.csv")
BRANDS = os.path.join(ROOT, "results", "main_experiments", "entities_lap_brands__main.csv")
DEFAULT_SID = "rest26_aspect_va_test_688"


def load(seed):
    return pd.read_csv(SCORES.format(seed=seed))


def show_sentence(df, sid):
    s = df[df.sid == sid].sort_values("positivity", ascending=False)
    if s.empty:
        raise SystemExit(f"sentence id {sid} not found")
    print(f'\nSentence ({sid}, {s.test.iloc[0]}):\n  "{s.sentence.iloc[0]}"\n')
    print(f"  {'aspect':<28}{'human valence (1-9)':>20}{'model positivity':>18}{'model opinion strength':>24}")
    for _, r in s.iterrows():
        print(f"  {r.aspect:<28}{r.V:>20.2f}{r.positivity:>18.2f}{r.opinion_strength:>24.2f}")
    human = list(s.sort_values("V", ascending=False).aspect)
    model = list(s.aspect)
    print("\n  order by human rating :", " > ".join(human))
    print("  order by model score  :", " > ".join(model))
    print("  same order            :", human == model)
    print("  (model scores are relative: only their order is meaningful, not their scale)")


def show_brands():
    t = pd.read_csv(BRANDS).sort_values("pred", ascending=False)
    print("\nLaptop brands ranked by mean model positivity over all their test mentions")
    print("(main-experiment model with the similar-pair term, seed 42; brands with at least 8 mentions)\n")
    print(f"  {'brand':<12}{'mentions':>9}{'mean model positivity':>24}{'mean human valence':>21}")
    for _, r in t.iterrows():
        print(f"  {r.key:<12}{int(r.n):>9}{r.pred:>24.3f}{r.gold_V:>21.2f}")
    print("\n  human order:", " > ".join(t.sort_values("gold_V", ascending=False).key))
    print("  model order:", " > ".join(t.key))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42, choices=[42, 43, 44])
    ap.add_argument("--sid", default=None, help="DimABSA sentence id")
    ap.add_argument("--find", default=None, help="list multi-aspect test sentences containing this text")
    ap.add_argument("--brands", action="store_true", help="rank laptop brands across reviews")
    a = ap.parse_args()
    if a.brands:
        show_brands()
    elif a.find:
        df = load(a.seed)
        n = df.groupby("sid").aspect.transform("size")
        hits = df[(n > 1) & df.sentence.str.contains(a.find, case=False, na=False)].drop_duplicates("sid")
        for _, r in hits.head(15).iterrows():
            print(f"{r.sid}: {r.sentence}")
        print(f"\n{len(hits)} multi-aspect sentences found; show one with --sid <id>")
    else:
        show_sentence(load(a.seed), a.sid or DEFAULT_SID)
