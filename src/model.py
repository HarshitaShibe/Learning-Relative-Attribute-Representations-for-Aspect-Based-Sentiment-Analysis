"""BERT encoder + aspect-aware pooling + classification head + relative score head.

Default arguments reproduce the original first-evaluation model exactly.
Optional improvements (all off by default):
  fix_sep       exclude the middle [SEP] from the sentence-side attention
  offset_pool   build h_a from the aspect tokens inside the sentence (character offsets)
                instead of the copy of the aspect after [SEP]
  dist_decay    subtract gamma * (token distance to the aspect) from the attention logits
  ordinal       predict the class from the relative score s with two learned
                cut-points (CORAL-style), so classification and ranking share one head
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class RelativeABSA(nn.Module):
    def __init__(self, model_name, n_cls=3, pooling="aspect", dropout=0.1,
                 fix_sep=False, offset_pool=False, dist_decay=0.0, ordinal=False, sep_token_id=102):
        super().__init__()
        assert pooling in ("cls", "aspect")
        self.enc = AutoModel.from_pretrained(model_name)
        d = self.enc.config.hidden_size
        self.d, self.pooling = d, pooling
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(d, n_cls)      # W, b
        self.score_head = nn.Linear(d, 1)        # w (relative sentiment score)
        self.fix_sep, self.offset_pool, self.dist_decay = fix_sep, offset_pool, dist_decay
        self.ordinal, self.sep_token_id = ordinal, sep_token_id
        if ordinal:
            # cut-points b1 < b2 on the score line: b2 = b1 + softplus(delta)
            self.b1 = nn.Parameter(torch.tensor(-1.0))
            self.delta = nn.Parameter(torch.tensor(math.log(math.e ** 2 - 1)))   # softplus = 2

    def thresholds(self):
        return self.b1, self.b1 + F.softplus(self.delta)

    def forward(self, input_ids, attention_mask, token_type_ids, asp_pos_mask=None):
        H = self.enc(input_ids=input_ids, attention_mask=attention_mask,
                     token_type_ids=token_type_ids).last_hidden_state        # B x T x d
        alpha = None
        if self.pooling == "cls":
            z = H[:, 0]
        else:
            B, T = input_ids.shape
            asp_mask = (token_type_ids == 1) & (attention_mask == 1)          # aspect tokens + final [SEP]
            last = attention_mask.sum(1) - 1
            asp_mask[torch.arange(B, device=input_ids.device), last] = False  # drop the final [SEP]
            ctx_mask = (token_type_ids == 0) & (attention_mask == 1)          # sentence side
            ctx_mask[:, 0] = False                                            # drop [CLS]
            if self.fix_sep:
                ctx_mask = ctx_mask & (input_ids != self.sep_token_id)        # drop the middle [SEP]
            in_sent = None
            if self.offset_pool and asp_pos_mask is not None:
                in_sent = asp_pos_mask & ctx_mask
                found = in_sent.any(1, keepdim=True)                          # fall back if truncated / not found
                asp_mask = torch.where(found, in_sent, asp_mask)
            cnt = asp_mask.sum(1, keepdim=True).clamp(min=1)
            h_a = (H * asp_mask.unsqueeze(-1)).sum(1) / cnt                   # B x d
            att = torch.einsum("btd,bd->bt", H, h_a).float() / math.sqrt(self.d)
            if self.dist_decay > 0 and in_sent is not None:
                pos = torch.arange(T, device=input_ids.device).float()
                big = torch.full_like(att, 1e4)
                d_t = torch.where(in_sent.unsqueeze(1).expand(B, T, T),
                                  (pos.view(1, T, 1) - pos.view(1, 1, T)).abs().expand(B, T, T),
                                  big.unsqueeze(-1).expand(B, T, T)).min(-1).values
                d_t = torch.where(in_sent.any(1, keepdim=True), d_t, torch.zeros_like(d_t))
                att = att - self.dist_decay * d_t
            att = att.masked_fill(~ctx_mask, -1e9)
            alpha = torch.softmax(att, dim=1)                                 # B x T
            z = torch.einsum("bt,btd->bd", alpha.to(H.dtype), H)              # B x d
        z = self.drop(z)
        s = self.score_head(z).squeeze(-1)
        if self.ordinal:
            b1, b2 = self.thresholds()
            g1, g2 = torch.sigmoid(s.float() - b1), torch.sigmoid(s.float() - b2)   # P(y>neg), P(y>neu)
            p = torch.stack([1 - g1, (g1 - g2).clamp(min=0), g2], -1).clamp(min=1e-6)
            logits = (p / p.sum(-1, keepdim=True)).log()                      # softmax(logits) = p
        else:
            logits = self.cls_head(z)
        return logits, s, alpha


def rank_loss(s, y, margin):
    """Pairwise margin ranking loss over all in-batch pairs with y_i > y_j:
    mean of max(0, m - (s_i - s_j)). Returns 0 if the batch has a single class."""
    s = s.float()
    diff = s.unsqueeze(1) - s.unsqueeze(0)       # diff[i, j] = s_i - s_j
    valid = y.unsqueeze(1) > y.unsqueeze(0)
    if valid.sum() == 0:
        return s.new_zeros(())
    return F.relu(margin - diff[valid]).mean()


def ordinal_loss(model, s, y):
    """CORAL-style loss: two binary tasks y > negative, y > neutral on the score s."""
    b1, b2 = model.thresholds()
    s = s.float()
    l1 = F.binary_cross_entropy_with_logits(s - b1, (y > 0).float())
    l2 = F.binary_cross_entropy_with_logits(s - b2, (y > 1).float())
    return (l1 + l2) / 2
