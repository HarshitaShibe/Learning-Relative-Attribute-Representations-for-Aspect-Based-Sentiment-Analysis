"""Training and inference for the relative attribute model."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

from engine import set_seed
from ra_data import RADataset
from ra_model import RAModel, relative_losses, relative_losses_bank, pointwise_loss
from ra_data import ATTRS

KEYS = ["input_ids", "attention_mask", "token_type_ids", "asp_pos_mask"]


def _inp(b, device):
    return {k: b[k].to(device) for k in KEYS}


@torch.no_grad()
def predict(model, df, collate, device, batch_size=64):
    """Returns class probabilities (N x 3) and attribute scores (N x K)."""
    model.eval()
    use_amp = device == "cuda"
    dl = DataLoader(RADataset(df), batch_size=batch_size, shuffle=False, collate_fn=collate)
    P, R = [], []
    for b in dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, r, _ = model(**_inp(b, device))
        P.append(logits.float().softmax(-1).cpu())
        R.append(r.float().cpu())
    return torch.cat(P).numpy(), torch.cat(R).numpy()


def _cycle(dl):
    while True:
        for b in dl:
            yield b


def target_stats(dfs, attrs):
    """Mean/std of every target per (source, attribute), for the pointwise baseline."""
    import pandas as pd
    d = pd.concat(dfs, ignore_index=True)
    out = {}
    for k in attrs:
        col = f"t_{ATTRS[k]}"
        for s_id, g in d.groupby("src"):
            t = g[col].dropna()
            if len(t) > 1 and t.std() > 0:
                out[(int(s_id), k)] = (float(t.mean()), float(t.std()))
    return out


def train_ra(cfg, variant, seed, data, collate, device, verbose=True):
    """variant keys: attrs, use_dim, use_sim, bottleneck, balanced,
    loss ('pairwise' = relative attributes, 'pointwise' = absolute regression, 'none' = CE only),
    pooling ('aspect' or 'cls')."""
    use_amp = device == "cuda"
    set_seed(seed)
    loss_kind = variant.get("loss", "pairwise")
    model = RAModel(variant.get("model_name", cfg["model_name"]), attrs=variant["attrs"],
                    bottleneck=variant["bottleneck"], sep_token_id=cfg["sep_token_id"],
                    pooling=variant.get("pooling", "aspect")).to(device)
    bank_size = variant.get("bank", 0)              # >0: pair each batch with this many earlier items
    bank = None
    use_ce = variant.get("use_ce", True)
    # ranking loss only on these attributes (ablations); the other heads still exist but are untrained
    rank_attrs = variant.get("rank_attrs", tuple(variant["attrs"]))
    rank_cols = [j for j, k in enumerate(variant["attrs"]) if k in rank_attrs]
    stats = None
    if loss_kind == "pointwise":
        stats = target_stats([data["train"]] + ([data["dim_train"]] if variant["use_dim"] else []), model.attrs)

    sem = RADataset(data["train"])
    if variant.get("balanced", True):
        counts = np.bincount(sem.y, minlength=3).astype(float)
        w = (1.0 / counts)[sem.y]
        g = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(sem), replacement=True, generator=g)
        dl = DataLoader(sem, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=collate)
    else:
        dl = DataLoader(sem, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate)
    dim_iter = None
    if variant["use_dim"]:
        dim_dl = DataLoader(RADataset(data["dim_train"]), batch_size=cfg["batch_size"], shuffle=True,
                            collate_fn=collate, generator=torch.Generator().manual_seed(seed))
        dim_iter = _cycle(dim_dl)

    # The bottleneck classifier is a tiny K->3 layer on top of r; with the encoder learning rate it
    # barely moves in 3 epochs (first bottleneck attempt), so it gets its own rate. Other variants: one rate.
    head = list(model.cls.parameters()) if variant["bottleneck"] else []
    head_ids = {id(p) for p in head}
    groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg["lr"]}]
    if head:
        groups.append({"params": head, "lr": cfg.get("head_lr", 1e-3)})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    total = len(dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_frac"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, hist = -1.0, None, []
    for ep in range(cfg["epochs"]):
        model.train()
        sums = dict(ce=0.0, order=0.0, sim=0.0)   # "order" holds the pointwise MSE for that baseline
        n = 0
        for b in dl:
            batches = [b] + ([next(dim_iter)] if dim_iter is not None else [])
            ce = order = sim = 0.0
            opt.zero_grad()
            for bb in batches:
                y = bb["labels"].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits, r, _ = model(**_inp(bb, device))
                lab = y >= 0
                ce_b = F.cross_entropy(logits.float()[lab], y[lab]) if lab.any() else logits.new_zeros(()).float()
                tg, sr = bb["targets"].to(device), bb["src"].to(device)
                if loss_kind == "pairwise":
                    ra = [model.attrs[j] for j in rank_cols]
                    if bank_size:
                        o_b, s_b = relative_losses_bank(r[:, rank_cols], tg, sr, ra, bank,
                                                        cfg["delta_order"], cfg["delta_sim"], cfg["margin"])
                    else:
                        o_b, s_b = relative_losses(r[:, rank_cols], tg, sr, ra,
                                                   cfg["delta_order"], cfg["delta_sim"], cfg["margin"])
                    loss = (ce_b if use_ce else 0.0) + cfg["lam_order"] * o_b + \
                        (cfg["lam_sim"] * s_b if variant["use_sim"] else 0.0)
                elif loss_kind == "pointwise":
                    o_b = pointwise_loss(r, tg, sr, model.attrs, stats)
                    s_b = r.new_zeros(()).float()
                    loss = ce_b + cfg["lam_order"] * o_b
                else:
                    o_b = s_b = r.new_zeros(()).float()
                    loss = ce_b
                if torch.is_tensor(loss) and loss.requires_grad:   # a batch can have no usable pair
                    scaler.scale(loss).backward()
                if bank_size and loss_kind == "pairwise":
                    new = (r[:, rank_cols].detach().float(), tg, sr)
                    bank = new if bank is None else tuple(torch.cat([n, o])[:bank_size] for n, o in zip(new, bank))
                ce += float(ce_b); order += float(o_b); sim += float(s_b)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            sums["ce"] += ce; sums["order"] += order; sums["sim"] += sim; n += 1
        probs, _ = predict(model, data["val"], collate, device)
        f1 = f1_score(data["val"].y, probs.argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, ce=sums["ce"] / n, order=sums["order"] / n, sim=sums["sim"] / n,
                         val_macro_f1=f1))
        if verbose:
            print(f"  epoch {ep+1}/{cfg['epochs']}  CE {sums['ce']/n:.4f}  order {sums['order']/n:.4f}  "
                  f"sim {sums['sim']/n:.4f}  val macro-F1 {f1:.4f}")
        if f1 > best or not use_ce:     # without the classification loss val F1 means nothing: keep the last epoch
            best = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist
