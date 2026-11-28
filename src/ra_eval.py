"""Evaluation: Objective 1 (representation) and Objective 2 (comparison)."""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, multivariate_normal
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score

from ra_data import ATTRS

BRANDS = ["asus", "acer", "hp", "dell", "lenovo", "macbook", "microsoft", "samsung", "toshiba", "apple"]


def col(model_attrs, name):
    k = ATTRS.index(name)
    return model_attrs.index(k) if k in model_attrs else None


# ------------------------------------------------------------ classification
CLASSES = ["neg", "neu", "pos"]


def classification(probs, y):
    """Accuracy, Macro-F1, per-class precision/recall/F1, and the confusion matrix as
    cm_<gold>_<pred> counts (rows = gold class), so they average over seeds like any metric."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    pred = probs.argmax(1)
    out = dict(acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
               neu_f1=f1_score(y, pred, labels=[1], average="macro"))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    for i, c in enumerate(CLASSES):
        out[f"prec_{c}"], out[f"rec_{c}"], out[f"f1_{c}"] = p[i], r[i], f[i]
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    for i, g in enumerate(CLASSES):
        for j, q in enumerate(CLASSES):
            out[f"cm_{g}_{q}"] = int(cm[i, j])
    return out


# ------------------------------------------------------------ ranking
def pair_rank_acc(score, gold, delta=0.5, groups=None):
    """Fraction of pairs with gold_i - gold_j > delta where score_i > score_j.
    If groups is given, only pairs inside the same group count. Returns (acc, n_pairs)."""
    score, gold = np.asarray(score, float), np.asarray(gold, float)
    if groups is None:
        dg = gold[:, None] - gold[None, :]
        ds = score[:, None] - score[None, :]
        m = dg > delta
        n = int(m.sum())
        return (float((ds[m] > 0).mean()) if n else np.nan), n
    hit = n = 0
    for _, idx in pd.Series(range(len(gold))).groupby(np.asarray(groups)):
        idx = idx.values
        if len(idx) < 2:
            continue
        for i, j in itertools.permutations(idx, 2):
            if gold[i] - gold[j] > delta:
                n += 1
                hit += score[i] > score[j]
    return (hit / n if n else np.nan), n


def similar_pair_ratio(score, gold, delta_sim=0.25, delta_order=0.5):
    """Mean |score gap| over near-equal gold pairs (|gap| <= delta_sim) divided by the mean
    |score gap| over clearly ordered pairs (|gap| > delta_order). Below 1 = similar aspects get
    similar scores; this checks the similar-pair constraint, which ranking accuracy ignores."""
    score, gold = np.asarray(score, float), np.asarray(gold, float)
    dg = np.abs(gold[:, None] - gold[None, :])
    ds = np.abs(score[:, None] - score[None, :])
    off = ~np.eye(len(gold), dtype=bool)
    sim, ordd = (dg <= delta_sim) & off, dg > delta_order
    if not sim.any() or not ordd.any():
        return np.nan
    return float(ds[sim].mean() / ds[ordd].mean())


def attribute_ranking(R, attrs, df, delta=0.5, prefix="", continuous=False):
    """Ranking accuracy, Spearman and Kendall of every attribute against its target column.
    continuous=True (DimABSA) also gives the similar-pair ratio."""
    out = {}
    for name in ATTRS:
        c = col(attrs, name)
        t = df[f"t_{name}"].to_numpy(float)
        if c is None or np.isnan(t).all():
            continue
        acc, n = pair_rank_acc(R[:, c], t, delta)
        out[f"{prefix}{name}_rank_acc"] = acc
        out[f"{prefix}{name}_spearman"] = spearmanr(R[:, c], t).correlation
        out[f"{prefix}{name}_kendall"] = kendalltau(R[:, c], t).correlation
        if continuous:
            out[f"{prefix}{name}_sim_ratio"] = similar_pair_ratio(R[:, c], t)
    return out


def classifier_scores(probs):
    """Attribute scores read off a classifier, for models without trained attribute heads:
    positivity = p(pos) - p(neg), opinion strength = 1 - p(neutral). Columns = attrs (0, 1)."""
    return np.c_[probs[:, 2] - probs[:, 0], 1.0 - probs[:, 1]]


def calibrated_rmse(s_dev, g_dev, s_test, g_test):
    """Scores are only defined up to scale, so map them to the gold scale with a linear fit on
    the DimABSA dev set, then report RMSE on test (absolute accuracy of the representation)."""
    a, b = np.polyfit(np.asarray(s_dev, float), np.asarray(g_dev, float), 1)
    return float(np.sqrt(np.mean((a * np.asarray(s_test, float) + b - np.asarray(g_test, float)) ** 2)))


# ------------------------------------------------------------ bootstrap
class PairAcc:
    """Pairwise ranking accuracy under resampling: a resample with item counts w gives
    acc = w'Aw / w'Mw, so each bootstrap draw costs two matrix-vector products."""
    def __init__(self, score, gold, delta=0.5):
        score, gold = np.asarray(score, float), np.asarray(gold, float)
        self.M = (gold[:, None] - gold[None, :] > delta).astype(np.float32)
        self.A = self.M * (score[:, None] > score[None, :])

    def __call__(self, w):
        return float(w @ self.A @ w / max(w @ self.M @ w, 1e-9))


def _metric_fn(kind, score, gold):
    if kind == "rank_acc":
        pa = PairAcc(score, gold)
        return lambda idx, w: pa(w)
    if kind == "spearman":
        return lambda idx, w: spearmanr(score[idx], gold[idx]).correlation
    if kind == "macro_f1":
        return lambda idx, w: f1_score(gold[idx], score[idx], average="macro")
    raise ValueError(kind)


def bootstrap_ci(kind, score, gold, B=1000, seed=0):
    """95% percentile interval over test items."""
    score, gold = np.asarray(score), np.asarray(gold)
    f = _metric_fn(kind, score, gold)
    rng = np.random.default_rng(seed)
    n = len(gold)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        vals.append(f(idx, np.bincount(idx, minlength=n).astype(np.float32)))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def paired_bootstrap(kind, score_a, score_b, gold, B=1000, seed=0):
    """Difference a - b on the same resampled items: (diff, ci_lo, ci_hi, one-sided p for a <= b)."""
    score_a, score_b, gold = np.asarray(score_a), np.asarray(score_b), np.asarray(gold)
    fa, fb = _metric_fn(kind, score_a, gold), _metric_fn(kind, score_b, gold)
    n = len(gold)
    full = np.ones(n, np.float32)
    diff = fa(np.arange(n), full) - fb(np.arange(n), full)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        w = np.bincount(idx, minlength=n).astype(np.float32)
        d.append(fa(idx, w) - fb(idx, w))
    d = np.asarray(d)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(diff), float(lo), float(hi), float((d <= 0).mean())


# ------------------------------------------------------------ Objective 2a: within a sentence
def within_sentence(R, attrs, df, delta=0.5):
    c = col(attrs, "positivity")
    acc, n = pair_rank_acc(R[:, c], df.t_positivity.to_numpy(float), delta, groups=df.sid.values)
    return acc, n


# ------------------------------------------------------------ Objective 2b: across entities / aspects
def entity_table(R, attrs, df, min_count=8, kind="aspect"):
    c = col(attrs, "positivity")
    d = df.assign(pred=R[:, c], key=df.aspect.str.lower().str.strip())
    if kind == "brand":
        def brand(a):
            toks = a.replace("-", " ").split()
            hits = [b for b in BRANDS if b in toks]
            return hits[0] if hits else None
        d["key"] = d.key.map(brand)
        d = d[d.key.notna()]
    g = d.groupby("key").agg(n=("pred", "size"), pred=("pred", "mean"), gold_V=("V", "mean"))
    return g[g.n >= min_count].sort_values("gold_V", ascending=False)


def entity_agreement(tab, delta=0.25):
    if len(tab) < 3:
        return dict(kendall_tau=np.nan, pair_agree=np.nan, n_entities=len(tab))
    acc, _ = pair_rank_acc(tab.pred.values, tab.gold_V.values, delta)
    return dict(kendall_tau=kendalltau(tab.pred, tab.gold_V).correlation, pair_agree=acc,
                n_entities=len(tab))


def relative_descriptions(tab, max_pairs=8):
    """'X is reviewed more positively than Y' statements, checked against gold valence."""
    rows = []
    keys = list(tab.index)
    for a, b in itertools.combinations(keys, 2):
        pa, pb = tab.loc[a, "pred"], tab.loc[b, "pred"]
        hi, lo = (a, b) if pa > pb else (b, a)
        gold_ok = tab.loc[hi, "gold_V"] >= tab.loc[lo, "gold_V"]
        rows.append(dict(statement=f"'{hi}' is reviewed more positively than '{lo}'",
                         model_gap=abs(pa - pb), gold_agrees=bool(gold_ok)))
    out = pd.DataFrame(rows).sort_values("model_gap", ascending=False)
    return out.head(max_pairs)


# ------------------------------------------------------------ Objective 2c: CompSent-19
def compsent_metrics(R, attrs, cs_rows, cs):
    c = col(attrs, "positivity")
    d = cs_rows.assign(pred=R[:, c])
    piv = d.pivot_table(index="cid", columns="side", values="pred")
    m = cs.drop(columns=["a", "b"]).set_index("cid").join(piv, how="inner")
    m["model"] = np.where(m["a"] > m["b"], "BETTER", "WORSE")
    out = dict(compsent_acc=float((m.model == m.label).mean()), compsent_n=len(m),
               compsent_majority=float(max((m.label == "BETTER").mean(), (m.label == "WORSE").mean())),
               compsent_macro_f1=f1_score(m.label, m.model, average="macro"))
    for dom, g in m.groupby("domain"):
        out[f"compsent_acc_{dom}"] = float((g.model == g.label).mean())
    return out


def compsent_cycles(R, attrs, cs_rows, cs):
    """Transitivity check. A score model always gives a transitive order over the items it scores,
    so the check is run where it can fail: object-level preferences aggregated from separate
    CompSent-19 sentences (majority of sentences per object pair). A triad x>y, y>z, z>x is a cycle.
    Returns the number of triads and the cycle rate for the gold labels and for the model."""
    import collections
    c = col(attrs, "positivity")
    d = cs_rows.assign(pred=R[:, c])
    piv = d.pivot_table(index="cid", columns="side", values="pred")
    m = cs.set_index("cid").join(piv.rename(columns={"a": "sa", "b": "sb"}), how="inner")

    def directed(winner_is_a):
        votes = collections.Counter()
        for (a, b), wa in zip(zip(m["a"].str.lower().str.strip(), m["b"].str.lower().str.strip()), winner_is_a):
            if a == b:
                continue
            k = tuple(sorted((a, b)))
            votes[k] += 1 if (wa == (k[0] == a)) else -1     # +1 = k[0] preferred
        return {k: v > 0 for k, v in votes.items() if v != 0}

    def cycles(dirs, triads):
        def beats(u, v):
            k = tuple(sorted((u, v)))
            return dirs[k] == (k[0] == u)
        n = 0
        for x, y, z in triads:
            if (beats(x, y) and beats(y, z) and beats(z, x)) or (beats(y, x) and beats(z, y) and beats(x, z)):
                n += 1
        return n

    gold = directed((m.label == "BETTER").values)
    model = directed((m.sa > m.sb).values)
    out = {}
    for tag, dirs in [("gold", gold), ("model", model)]:
        nbr = collections.defaultdict(set)
        for x, y in dirs:
            nbr[x].add(y); nbr[y].add(x)
        tri = {tuple(sorted((x, y, z))) for x, y in dirs for z in nbr[x] & nbr[y]}
        out[f"compsent_{tag}_triads"] = len(tri)
        out[f"compsent_{tag}_cycle_rate"] = cycles(dirs, tri) / len(tri) if tri else np.nan
    return out


# ------------------------------------------------------------ Objective 1: zero-shot conflict
def fit_gaussians(R, y, reg=1e-3):
    K = R.shape[1]
    params = {}
    for c in range(3):
        X = R[y == c]
        mu = X.mean(0)
        cov = np.cov(X.T).reshape(K, K) + reg * np.eye(K)
        params[c] = (mu, cov)
    return params


def conflict_gaussian(params, attrs):
    """Conflict described only relatively: positivity between Negative and Positive,
    opinion strength (and arousal) like Positive and Negative."""
    (mn, cn), (mp, cp) = params[0], params[2]
    mu = (mn + mp) / 2.0           # midpoint for every attribute: between them on positivity,
    cov = (cn + cp) / 2.0          # the average of Pos and Neg on opinion strength / arousal
    return mu, cov


def zero_shot_conflict(R_train, y_train, R_test, y_test, attrs):
    """y_test uses 3 for conflict. Uniform class priors, as in Parikh & Grauman."""
    params = fit_gaussians(R_train, y_train)
    params[3] = conflict_gaussian(params, attrs)
    ll = np.stack([multivariate_normal(mean=params[c][0], cov=params[c][1], allow_singular=True).logpdf(R_test)
                   .reshape(len(R_test)) for c in range(4)], 1)
    pred = ll.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y_test == 3, pred == 3, average="binary", zero_division=0)
    score = ll[:, 3] - np.logaddexp.reduce(ll[:, :3], axis=1)
    seen = y_test < 3
    pred3 = ll[seen, :3].argmax(1)
    base = (y_test == 3).mean()
    return dict(conflict_precision=p, conflict_recall=r, conflict_f1=f,
                conflict_auroc=roc_auc_score(y_test == 3, score),
                conflict_chance_f1=2 * base / (1 + base),
                gauss_seen_macro_f1=f1_score(y_test[seen], pred3, average="macro"))
