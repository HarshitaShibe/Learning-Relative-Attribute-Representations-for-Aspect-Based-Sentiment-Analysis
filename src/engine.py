"""Training loop and evaluation."""
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, classification_report)
from scipy.stats import spearmanr

from data import ABSADataset, LABELS
from model import RelativeABSA, rank_loss, ordinal_loss


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _inputs(b, device):
    return {k: b[k].to(device) for k in ["input_ids", "attention_mask", "token_type_ids", "asp_pos_mask"]}


@torch.no_grad()
def evaluate(model, df, collate, device, use_amp, batch_size=64):
    model.eval()
    dl = DataLoader(ABSADataset(df), batch_size=batch_size, shuffle=False, collate_fn=collate)
    preds, ys, S, PR = [], [], [], []
    for b in dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, s, _ = model(**_inputs(b, device))
        prob = logits.float().softmax(-1).cpu()
        preds += prob.argmax(-1).tolist(); ys += b["labels"].tolist()
        S += s.float().cpu().tolist(); PR.append(prob)
    PR = torch.cat(PR).numpy()
    preds, ys, S = np.array(preds), np.array(ys), np.array(S)
    sent_score = PR[:, 2] - PR[:, 0]          # p(pos) - p(neg): ordinal score from the classifier
    metrics = dict(
        acc=accuracy_score(ys, preds),
        macro_f1=f1_score(ys, preds, average="macro"),
        macro_p=precision_score(ys, preds, average="macro", zero_division=0),
        macro_r=recall_score(ys, preds, average="macro", zero_division=0),
        spearman_prob=spearmanr(sent_score, ys).correlation,
        spearman_s=spearmanr(S, ys).correlation,
    )
    extra = dict(
        confusion=confusion_matrix(ys, preds, labels=[0, 1, 2]).tolist(),
        per_class=classification_report(ys, preds, labels=[0, 1, 2], target_names=LABELS,
                                        output_dict=True, zero_division=0),
        preds=preds, ys=ys, scores=S, probs=PR,
    )
    return metrics, extra


def train_run(cfg, pooling, lam, seed, train_df, val_df, collate, device, verbose=True, opts=None):
    """opts (all optional): fix_sep, offset_pool, dist_decay, ordinal, balanced, class_weights, sep_token_id"""
    opts = opts or {}
    use_amp = device == "cuda"
    set_seed(seed)
    model = RelativeABSA(cfg["model_name"], pooling=pooling,
                         fix_sep=opts.get("fix_sep", False), offset_pool=opts.get("offset_pool", False),
                         dist_decay=opts.get("dist_decay", 0.0), ordinal=opts.get("ordinal", False),
                         sep_token_id=opts.get("sep_token_id", 102)).to(device)
    ds = ABSADataset(train_df)
    counts = np.bincount(ds.y, minlength=3).astype(float)
    if opts.get("balanced"):
        # each class drawn equally often, so every batch has Neutral-Negative pairs for the ranking loss
        w = (1.0 / counts)[ds.y]
        g = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(ds), replacement=True, generator=g)
        dl = DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=collate)
    else:
        dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate)
    ce_w = None
    if opts.get("class_weights"):
        ce_w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = len(dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_frac"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1, best_state, hist = -1.0, None, []
    for ep in range(cfg["epochs"]):
        model.train(); ce_sum = rk_sum = 0.0; n = 0
        for b in dl:
            y = b["labels"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, s, _ = model(**_inputs(b, device))
            if opts.get("ordinal"):
                ce = ordinal_loss(model, s, y)          # classification through the score line
            else:
                ce = F.cross_entropy(logits.float(), y, weight=ce_w)
            rk = rank_loss(s, y, cfg["margin"]) if lam > 0 else torch.zeros((), device=device)
            loss = ce + lam * rk
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ce_sum += ce.item(); rk_sum += float(rk.detach()); n += 1
        val, _ = evaluate(model, val_df, collate, device, use_amp)
        hist.append(dict(epoch=ep + 1, train_ce=ce_sum / n, train_rank=rk_sum / n,
                         val_acc=val["acc"], val_macro_f1=val["macro_f1"]))
        if verbose:
            print(f"  epoch {ep+1}/{cfg['epochs']}  CE {ce_sum/n:.4f}  rank {rk_sum/n:.4f}  "
                  f"val acc {val['acc']:.4f}  val macro-F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)      # best epoch on validation, never on test
    return model, hist
