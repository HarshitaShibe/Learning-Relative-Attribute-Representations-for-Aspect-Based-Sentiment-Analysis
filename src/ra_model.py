"""Relative attribute representation model.

    [CLS] sentence [SEP] aspect [SEP] -> BERT -> H
    z = aspect-aware attention pooling (v2: no middle [SEP], in-sentence aspect, distance prior)
        (pooling="cls" uses the [CLS] vector instead: the BERT-CLS baseline)
    r = W_r z,  r in R^K           one linear ranking function per attribute (rows of W_r)
    p(y | z) = softmax(W_c z + b)  main model: attribute heads and classifier share z
    p(y | r) = softmax(W_c r + b)  bottleneck ablation: the classifier sees only r

Losses per attribute k (pairs taken inside one source only):
    ordered pairs  t_i - t_j > delta_order :  max(0, m - (r_ik - r_jk))
    similar pairs |t_i - t_j| <= delta_sim  : (r_ik - r_jk)^2
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class RAModel(nn.Module):
    def __init__(self, model_name, attrs=(0, 1, 2), bottleneck=True, n_cls=3, dropout=0.1,
                 fix_sep=True, offset_pool=True, dist_decay=0.1, sep_token_id=102, pooling="aspect"):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        d = self.enc.config.hidden_size
        self.d = d
        self.attrs = list(attrs)                     # indices into ATTRS
        self.bottleneck = bottleneck
        self.drop = nn.Dropout(dropout)
        self.attr_head = nn.Linear(d, len(self.attrs))
        self.cls = nn.Linear(len(self.attrs), n_cls) if bottleneck else nn.Linear(d, n_cls)
        self.fix_sep, self.offset_pool, self.dist_decay = fix_sep, offset_pool, dist_decay
        self.sep_token_id = sep_token_id
        self.pooling = pooling

    def pool(self, H, input_ids, attention_mask, token_type_ids, asp_pos_mask):
        B, T = input_ids.shape
        dev = input_ids.device
        asp_mask = (token_type_ids == 1) & (attention_mask == 1)
        last = attention_mask.sum(1) - 1
        asp_mask[torch.arange(B, device=dev), last] = False
        ctx_mask = (token_type_ids == 0) & (attention_mask == 1)
        ctx_mask[:, 0] = False
        if self.fix_sep:
            ctx_mask = ctx_mask & (input_ids != self.sep_token_id)
        in_sent = None
        if self.offset_pool and asp_pos_mask is not None:
            in_sent = asp_pos_mask & ctx_mask
            found = in_sent.any(1, keepdim=True)
            asp_mask = torch.where(found, in_sent, asp_mask)
        cnt = asp_mask.sum(1, keepdim=True).clamp(min=1)
        h_a = (H * asp_mask.unsqueeze(-1)).sum(1) / cnt
        att = torch.einsum("btd,bd->bt", H, h_a).float() / math.sqrt(self.d)
        if self.dist_decay > 0 and in_sent is not None:
            pos = torch.arange(T, device=dev).float()
            dist = (pos.view(1, T, 1) - pos.view(1, 1, T)).abs().expand(B, T, T)
            dist = torch.where(in_sent.unsqueeze(1).expand(B, T, T), dist, torch.full_like(dist, 1e4))
            d_t = dist.min(-1).values
            d_t = torch.where(in_sent.any(1, keepdim=True), d_t, torch.zeros_like(d_t))
            att = att - self.dist_decay * d_t
        att = att.masked_fill(~ctx_mask, -1e9)
        alpha = torch.softmax(att, dim=1)
        return torch.einsum("bt,btd->bd", alpha.to(H.dtype), H), alpha

    def forward(self, input_ids, attention_mask, token_type_ids, asp_pos_mask=None):
        tt = token_type_ids if getattr(self.enc.config, "type_vocab_size", 1) > 1 else None
        H = self.enc(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tt).last_hidden_state
        if self.pooling == "cls":
            z, alpha = H[:, 0], None
        else:
            z, alpha = self.pool(H, input_ids, attention_mask, token_type_ids, asp_pos_mask)
        z = self.drop(z)
        r = self.attr_head(z)
        logits = self.cls(r) if self.bottleneck else self.cls(z)
        return logits, r, alpha


def relative_losses(r, targets, src, attrs, delta_order=0.5, delta_sim=0.25, margin=1.0):
    """r: B x K (column j = attribute attrs[j]); targets: B x 3 (NaN = unknown); src: B."""
    r = r.float()
    B = r.size(0)
    same_src = src.unsqueeze(1) == src.unsqueeze(0)
    not_self = ~torch.eye(B, dtype=torch.bool, device=r.device)
    ord_l, sim_l = [], []
    for j, k in enumerate(attrs):
        t = targets[:, k]
        ok = ~torch.isnan(t)
        valid = same_src & ok.unsqueeze(1) & ok.unsqueeze(0) & not_self
        if valid.sum() == 0:
            continue
        t0 = torch.nan_to_num(t)
        dt = t0.unsqueeze(1) - t0.unsqueeze(0)            # dt[i, j] = t_i - t_j
        dr = r[:, j].unsqueeze(1) - r[:, j].unsqueeze(0)   # dr[i, j] = r_i - r_j
        ordered = valid & (dt > delta_order)
        similar = valid & (dt.abs() <= delta_sim)
        if ordered.any():
            ord_l.append(F.relu(margin - dr[ordered]).mean())
        if similar.any():
            sim_l.append((dr[similar] ** 2).mean())
    zero = r.new_zeros(())
    return (torch.stack(ord_l).mean() if ord_l else zero,
            torch.stack(sim_l).mean() if sim_l else zero)


def relative_losses_bank(r, targets, src, attrs, bank, delta_order=0.5, delta_sim=0.25, margin=1.0):
    """Same losses as relative_losses, but each item in the batch is also paired with up to Q earlier
    items kept in a memory bank (their scores detached). bank = (R_b, T_b, S_b) or None.
    This multiplies the number of pairs per step without changing which data the model sees."""
    if bank is None or bank[0].size(0) == 0:
        return relative_losses(r, targets, src, attrs, delta_order, delta_sim, margin)
    r = r.float()
    Rb, Tb, Sb = bank
    B, Q = r.size(0), Rb.size(0)
    src_all = torch.cat([src, Sb])
    same_src = src.unsqueeze(1) == src_all.unsqueeze(0)                     # B x (B+Q)
    in_batch = torch.zeros(B, B + Q, dtype=torch.bool, device=r.device)
    in_batch[:, :B] = True
    not_self = torch.ones(B, B + Q, dtype=torch.bool, device=r.device)
    not_self[:, :B] = ~torch.eye(B, dtype=torch.bool, device=r.device)
    ord_l, sim_l = [], []
    for j, k in enumerate(attrs):
        t_all = torch.cat([targets[:, k], Tb[:, k]])
        r_all = torch.cat([r[:, j], Rb[:, j].float()])
        ok_i, ok_all = ~torch.isnan(targets[:, k]), ~torch.isnan(t_all)
        valid = same_src & ok_i.unsqueeze(1) & ok_all.unsqueeze(0) & not_self
        if valid.sum() == 0:
            continue
        dt = torch.nan_to_num(targets[:, k]).unsqueeze(1) - torch.nan_to_num(t_all).unsqueeze(0)
        dr = r[:, j].unsqueeze(1) - r_all.unsqueeze(0)
        up = valid & (dt > delta_order)                        # item i should score higher
        down = valid & ~in_batch & (dt < -delta_order)         # bank item higher (in-batch pairs counted once)
        terms = []
        if up.any():
            terms.append(F.relu(margin - dr[up]))
        if down.any():
            terms.append(F.relu(margin + dr[down]))
        if terms:
            ord_l.append(torch.cat(terms).mean())
        similar = valid & (dt.abs() <= delta_sim)
        if similar.any():
            sim_l.append((dr[similar] ** 2).mean())
    zero = r.new_zeros(())
    return (torch.stack(ord_l).mean() if ord_l else zero,
            torch.stack(sim_l).mean() if sim_l else zero)


def pointwise_loss(r, targets, src, attrs, stats):
    """Absolute (pointwise) counterpart of relative_losses: MSE between r_k and the target,
    standardised per (source, attribute) with training-set mean/std in stats[(src, k)]."""
    r = r.float()
    losses = []
    for j, k in enumerate(attrs):
        t = targets[:, k]
        for s_id in src.unique().tolist():
            if (s_id, k) not in stats:
                continue
            m = (src == s_id) & ~torch.isnan(t)
            if m.any():
                mu, sd = stats[(s_id, k)]
                losses.append(F.mse_loss(r[m, j], (t[m] - mu) / sd))
    return torch.stack(losses).mean() if losses else r.new_zeros(())
