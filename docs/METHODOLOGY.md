# Methodology

This page describes the method exactly as it is implemented in `src/`. The README gives the short version.

## Notation

| Symbol | Meaning | Code |
| --- | --- | --- |
| `x`, `a` | review sentence, aspect term | `RADataset` rows |
| `s_i` | source of item *i*: SemEval (labels) or DimABSA (ratings) | `src` tensor |
| `y_i ∈ {0,1,2}` | SemEval class (negative, neutral, positive) | `y` |
| `v_i ∈ [1,9]` | DimABSA human valence | column `V` |
| `H ∈ R^{T×d}` | BERT token states, `d = 768` | `RAModel.encoder` |
| `z ∈ R^d` | aspect representation after pooling | `RAModel.forward` |
| `r_k = w_k·z` | score of attribute `k ∈ {P, S}` | `RAModel.attr_head` (one linear layer, one output per attribute) |
| `t_k(i)` | gold target of attribute *k* for item *i* | `t_positivity`, `t_opinion_strength` |

## 1. Encoder and pooling (`src/ra_model.py`)

1. **Input.** The input is `[CLS] x [SEP] a [SEP]`, with a maximum length of 128 tokens: `H = BERT(x, a)`.
2. **Aspect query (offset pooling).** The aspect is located **inside the sentence** from the dataset's character offsets, falling back to a case-insensitive string match (`find_span`). The query is the mean of these token states, `h_a = mean_{t∈A} H_t`.
3. **Attention over the sentence.**
   - Attention runs over the sentence tokens `S` only; `[CLS]` and the separators are excluded (`fix_sep`).
   - A distance prior favours nearby words: `e_t = H_t·h_a/√d − γ·dist(t, A)` with `γ = 0.1`.
   - The weights are `α_t = exp(e_t) / Σ_u exp(e_u)`, and the aspect representation is `z = Σ_t α_t H_t`.

## 2. Attribute targets (`src/ra_data.py`)

| Attribute | SemEval item | DimABSA item |
| --- | --- | --- |
| positivity | `y` (0 < 1 < 2) | `V` |
| opinion strength | `1[y ≠ neutral]` | `abs(V − 5)` |
| arousal (ablation only) | — | `A` |

Targets from different sources are **never compared**, because they use different scales.

## 3. Losses

For each attribute *k* and each mini-batch (`relative_losses`):

- **Ordered pairs.** `O_k = {(i, j): s_i = s_j, t_k(i) − t_k(j) > δ}`, with δ = 0.5.
  The loss is `L_pair = Σ_k mean_{(i,j)∈O_k} max(0, m − (r_k(i) − r_k(j)))`, with margin m = 1.
- **Similar pairs.** `Q_k = {(i, j): s_i = s_j, |t_k(i) − t_k(j)| ≤ 0.25}`.
  The loss is `L_sim = Σ_k mean_{(i,j)∈Q_k} (r_k(i) − r_k(j))²`.
- **Classification.** `L_CE`, cross-entropy on SemEval items only.
- **Total.** `L = L_CE + λ_o·L_pair + λ_s·L_sim`, with λ_o = 1. λ_s = 0.1 was used in the main experiments; λ_s = 0 in the final model, chosen on the dev set.

Variants:
- `relative_losses_bank` additionally pairs every batch item with the last 512 items. Their scores are stored detached, which gives about 70× more pairs per step.
- `pointwise_loss` is the baseline. It is the MSE between `r_k` and the target, standardised per (source, attribute) with training mean and standard deviation.

## 4. Training (`src/ra_engine.py`)

1. **Batches.** Each step draws 16 class-balanced SemEval items (a `WeightedRandomSampler`) and 16 DimABSA items (cycled).
2. **Optimisation.**
   - AdamW: lr 2e-5 for the encoder and 1e-3 for the heads, weight decay 0.01.
   - Schedule: 10% linear warm-up, then linear decay.
   - Gradient clipping at 1.0, fp16 on GPU.
3. **Model selection.** Training runs for 3 epochs, and the model is evaluated after each epoch. The epoch with the best validation Macro-F1 is kept; the validation set is a 15% stratified split of SemEval restaurant train.

## 5. Evaluation (`src/ra_eval.py`)

| Function | Measures |
| --- | --- |
| `classification` | accuracy, Macro-F1, per-class precision/recall/F1, confusion counts |
| `pair_rank_acc` | pairwise ranking accuracy for gold gap > 0.5 (optionally within groups = sentences) |
| `attribute_ranking` | pairwise accuracy, Spearman, Kendall, similar-pair ratio per attribute |
| `calibrated_rmse` | RMSE after a linear map to the gold scale, fitted on DimABSA dev |
| `within_sentence` | pairwise accuracy restricted to the same sentence |
| `entity_table`, `entity_agreement` | mean score per aspect term or brand (≥ 8 mentions); Kendall τ against the human order |
| `compsent_metrics`, `compsent_cycles` | zero-shot BETTER/WORSE Macro-F1; share of cyclic triads after aggregating preferences |
| `zero_shot_conflict` | Gaussian per class in `(r_P, r_S)` space; conflict scored as lying between negative and positive; AUROC |
| `bootstrap_ci`, `paired_bootstrap` | 95% intervals (1,000 resamples) and paired tests on identical resampled items |

## 6. Experimental plan

| Experiment | Code | Models | Seeds |
| --- | --- | --- | --- |
| Main | `scripts/run_ra.py --suite all` | ours (λ_s = 0.1); BERT-CLS; CE only; pointwise; 4 ablations; ours and pointwise trained on laptops | 42, 43, 44 |
| Component ablations | `scripts/run_ra.py --suite extra --cross_seeds` | ours; no positivity loss; no opinion-strength loss; no classification loss | 42, 43, 44 |
| Robustness | `scripts/run_robust.py` | dev tuning (6 settings, seed 42); then ours vs. pointwise with BERT and RoBERTa, and ours + pair bank | 42, 43, 44 |

The architecture was fixed before the robustness experiment. Its rules were also fixed in advance:
- keep the default loss setting unless another is ≥ 0.5 point better on the dev set;
- report RoBERTa and the pair bank whatever their results;
- keep BERT-base as the main model.
