# Result files reference

Every file under `results/` and `figures/` is **frozen**: its SHA-256 is listed in `results/MANIFEST.sha256`, and `python scripts/verify_results.py` checks it. Values are fractions (0–1) in the raw files and percentages in `results/tables/`.

## Which folder answers which question

| Folder | Produced by | Content |
| --- | --- | --- |
| `results/tables/` | `notebooks/05_Results_Analysis.ipynb` | final tables quoted in the README and the report |
| `results/eda/` | `notebooks/01_EDA.ipynb` | dataset statistics, pair statistics, arousal redundancy, leakage report |
| `results/main_experiments/` | `scripts/run_ra.py --suite all` / notebook 02 | ours (λ_s = 0.1), 3 baselines, 4 ablations, cross-domain; seeds 42–44 |
| `results/component_ablations/` | `scripts/run_ra.py --suite extra` / notebook 03 | ours + 3 single-loss ablations; seeds 42–44 |
| `results/robustness/` | `scripts/run_robust.py` / notebook 04 | dev tuning; final model (λ_s = 0) vs. pointwise with BERT and RoBERTa; pair bank; seeds 42–44 |
| `results/bottleneck_attempt/` | an earlier version of the code (historical) | first design: classifier on three attribute scores |
| `results/preliminary_label_ranking/` | `scripts/preliminary/run_experiments.py` / preliminary notebook | earlier model trained with label pairs only |

## Files inside an experiment folder

| File | Content |
| --- | --- |
| `config.json` | hyperparameters of the run |
| `data_info.json` | dataset sizes and the leakage report for that run |
| `history.json` | per-epoch training losses and validation scores |
| `results_raw.csv` | one row per (model, training domain, seed) with every metric (classification, ranking, comparison, conflict, CompSent-19) |
| `results_summary.csv` | mean and standard deviation over seeds, one row per model |
| `paired_tests.csv` | paired bootstrap tests: difference, 95% CI, one-sided p, per seed |
| `dim_rest_scores__<model>.csv` | seed 42: per-aspect scores on the DimABSA restaurant test set, next to the human V and A |
| `scatter__<model>.csv` | seed 42: per-aspect scores on the SemEval restaurant test set, with the gold label |
| `entities_<set>__<model>.csv` | seed 42: mean model score and mean human valence per aspect term or brand |
| `descriptions_<set>__<model>.csv` | seed 42: generated relative statements ("X is reviewed more positively than Y") and whether the gold data agree |
| `robustness/scores/<model>__seed<N>.csv` | every seed: per-aspect scores on both DimABSA test sets (used by the gap analysis and the demo) |
| `robustness/tuning_dev.csv` | the six dev-set settings and the chosen one |

## Duplicate files: why both copies are kept

`results/component_ablations/*__main.csv`, its `config.json` and its `data_info.json` are byte-identical to the corresponding files in `results/main_experiments/`. The component-ablation run trains the main model again as its reference, and training is deterministic for a fixed seed, so it reproduced the same outputs. Both copies are kept because each folder is the complete output of one run; this repeated result is itself evidence that the runs are deterministic.

## Model names used in the files

| Name in files | Name in README / report |
| --- | --- |
| `RA: relative attributes (P+S, pairwise, DimABSA)` | ours, with λ_s = 0.1 |
| `Ablation: no similar pairs`, `RA [BERT]` | ours, final (λ_s = 0) |
| `Baseline: pointwise (...)`, `Pointwise [BERT]` | pointwise regression |
| `Baseline: BERT-CLS (classifier scores)` | BERT-CLS |
| `Baseline: aspect pooling, CE only (classifier scores)` | aspect pooling, classification only |
| `RA + pair bank [BERT]` | ours with the pair memory bank |
| `... [trained on laptops]` | reverse cross-domain direction |
