<div align="center">

# Learning Relative Attribute Representations for Aspect-Based Sentiment Analysis

**Not just *is it positive?*, but *how positive, how strong, and better than what?***

[![CI](https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.22-FFD21E)
![License](https://img.shields.io/badge/license-MIT-green)

**Harshita Shibe**<sup>1</sup> · **Saurabh Sharma**<sup>1</sup> · **Manav Malhotra**<sup>2</sup><br/>
<sub><sup>1</sup> Dept. of Electronics and Communication Engineering · <sup>2</sup> Dept. of Computer Science and Engineering · Thapar Institute of Engineering and Technology, Patiala<br/>Course project, Data Science Fundamentals (UNC 514), Group G8</sub>

**[📄 Report](report/G8_Final_Report_Data_Science.pdf)** · **[🎬 Demo video (84 s)](demo/demo.mp4)** · **[📦 Trained model](https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/releases/tag/v1.0)** · **[📊 Results](#5-results-and-evaluation)** · **[⚡ Quick start](#quick-start)**

</div>

<p align="center"><img src="figures/readme/research_summary.png" width="100%" alt="Architecture and key result"></p>

| | |
| --- | --- |
| **Problem** | ABSA labels every aspect *negative / neutral / positive*. A label cannot say how strong an opinion is, or which of two aspects is liked more. Most aspects are positive, so most comparisons tie. |
| **Contribution** | Two **relative attributes** per aspect, *positivity* and *opinion strength*, learned as ranking functions from **ordered pairs** of aspects (SemEval-2014 labels + DimABSA human ratings) on a shared aspect-aware BERT encoder. The scores rank aspects within a sentence, across reviews, and in comparative sentences (zero-shot). |
| **Result** | Ranks aspects closer to human ratings than classifier scores (**+3.6 / +7.7 points**) and than pointwise regression on the same data (**+1.1 / +1.8**, significant on 3/3 seeds; **+2.9 on close pairs**), with the best restaurant Macro-F1 of the four BERT models (**77.4%**). |
| **Rigour** | 3 seeds, paired bootstrap tests, controlled baselines, ablations, a second encoder (RoBERTa), dev-set-only tuning, frozen and checksummed results, CI. |
| **Built with** | Python · PyTorch · Hugging Face Transformers · scikit-learn · SciPy · pandas · matplotlib · Google Colab (T4) · GitHub Actions |

### Quick start

```bash
git clone https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis.git && cd Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis
pip install -r requirements.txt
curl -L -o m.zip https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/releases/download/v1.0/ra_bert_seed42.zip && mkdir -p checkpoints && unzip -q m.zip -d checkpoints
python scripts/predict.py --model checkpoints/ra_bert_seed42 \
    --sentence "Battery life is great, the screen is fine and the keyboard is terrible" --aspects "battery life" screen keyboard
```

```text
      aspect predicted  p_positive  positivity  opinion_strength
battery life  positive       0.992       2.603             1.144
      screen  positive       0.902       1.330            -0.147
    keyboard  negative       0.005      -3.032             1.328
most to least positively described: battery life > screen > keyboard
```

<p align="center"><a href="demo/demo.mp4"><img src="demo/demo_poster.png" width="640" alt="Demo video: an actual sentence, its aspects, predicted sentiment, positivity scores and ranking"></a><br/><sub>84-second demo: a real sentence, its aspects, predicted sentiment, positivity and opinion-strength scores, the ranking, a check against human ratings, and brand ranking. Every number is a real model output.</sub></p>

---

## Contents

0. [Quick start](#quick-start)
1. [Overview](#1-overview)
2. [Method and architecture](#2-method-and-architecture)
3. [Repository structure](#3-repository-structure)
4. [Execution guide](#4-execution-guide)
5. [Results and evaluation](#5-results-and-evaluation)
6. [Results gallery](#6-results-gallery)
7. [Demo](#7-demo)
8. [Reproducibility](#8-reproducibility)
9. [How the design evolved](#how-the-design-evolved) · [Limitations and future work](#9-limitations-and-future-work)
10. [Datasets, references and acknowledgements](#10-datasets-references-and-acknowledgements)

---

## 1. Overview

### The problem

Aspect-based sentiment analysis (ABSA) gives every aspect in a review one of three labels: negative, neutral or positive. A label says which way an opinion goes, but not how strong it is. It also cannot say which of two aspects is described more favourably. In *"the pasta was fine"* and *"the pasta was the best in the city"*, both aspects are simply **positive**. Most aspects in review data are positive, so most comparisons made with labels end in a tie.

### The idea

We describe every aspect with two **relative attributes**, following *Relative Attributes* by Parikh and Grauman (ICCV 2011):

| Attribute | Meaning | Ordered by |
| --- | --- | --- |
| **Positivity** `r_P` | how positively the aspect is described | SemEval label order; DimABSA valence `V` |
| **Opinion strength** `r_S` | how strongly an opinion is expressed, in either direction | SemEval neutral vs. polar; DimABSA `abs(V − 5)` |

Each attribute is a **linear ranking function** on an aspect-aware BERT representation. It is learned from **ordered pairs** of aspects ("A is described more positively than B"). Only the *order* of the scores matters. The pairs come from SemEval-2014 labels and from human valence ratings in DimABSA (1–9 scale). A sentiment classifier is trained on the same encoder.

The learned scores are then used to **compare**:
- aspects within one sentence,
- aspect terms and laptop brands across many reviews,
- the two objects in comparative sentences (CompSent-19, never used for training).

```mermaid
flowchart LR
    R["Review sentence<br/><i>the meat sandwiches were phenomenal,<br/>can't vouch for the peanut butter</i>"] --> A1["aspect: meat sandwiches"]
    R --> A2["aspect: peanut butter"]
    A1 --> E["Shared aspect-aware<br/>BERT encoder"]
    A2 --> E
    E --> P["Positivity r_P"]
    E --> S["Opinion strength r_S"]
    E --> C["Polarity class"]
    P --> Q1{{"Which aspect is<br/>liked more?"}}
    P --> Q2{{"Which brand is<br/>reviewed better?"}}
    P --> Q3{{"X better than Y?<br/>(zero-shot)"}}
    S --> Q4{{"How strongly is it<br/>expressed?"}}
    classDef ours fill:#fdebe3,stroke:#eb6834,color:#191919
    classDef task fill:#e8f1fc,stroke:#257de0,color:#191919
    class P,S ours
    class Q1,Q2,Q3,Q4 task
```

### Research questions

- **RQ1.** Do relative attributes learned from pairs rank aspects closer to human ratings than scores derived from an ordinary sentiment classifier?
- **RQ2.** Does pairwise (relative) supervision beat pointwise regression of the *same* targets, with identical data, encoder and training budget?
- **RQ3.** Do the learned attributes transfer between the restaurant and laptop domains?

### Key findings

| | Finding |
| --- | --- |
| ✅ RQ1 | Relative attributes rank aspects **+3.6 points (positivity)** and **+7.7 points (opinion strength)** closer to human ratings than classifier-derived scores on restaurants, with **equal or better Macro-F1 (77.4%)**. |
| ✅ RQ2 | Against pointwise regression on identical data, pairwise training improves opinion-strength ranking by **+1.83** and **+1.90** points and in-domain positivity ranking by **+1.09** points. Each gain is significant on 3/3 seeds. |
| 🔍 Where | The gain is concentrated on **close pairs**: +2.9 points for positivity when two aspects differ by only 0.5–1 on the 9-point scale, and about 0 for clearly different aspects. |
| ✅ RQ3 | Across domains, positivity ranking drops by only 1.3–2.2 points, against 3.4–3.8 points of Macro-F1. |
| 🔁 Robust | The same pattern holds with **RoBERTa-base**, which reaches 80.6% Macro-F1 and 88.8% positivity ranking. |
| ⚖️ Honest | Pointwise regression remains better at **absolute values** (calibrated RMSE 1.19 vs 1.26). A pair memory bank with about 70× more pairs gave **no gain**. |

---

## 2. Method and architecture

<p align="center"><img src="figures/diagrams/architecture.png" width="560" alt="Architecture block diagram"></p>

### 2.1 Aspect-aware encoder (`src/ra_model.py`)

1. The input is `[CLS] sentence [SEP] aspect [SEP]`, truncated to 128 tokens and encoded by BERT-base. This gives token states `H`.
2. The aspect is located **inside the sentence** using the dataset's character offsets. The mean of its token states, `h_a`, is the query.
3. The query attends over the **sentence tokens only**: separator tokens are excluded, and a distance penalty (γ = 0.1) is applied: `α_t ∝ exp(H_t·h_a/√d − γ·dist(t, aspect))`.
4. The aspect representation is `z = Σ_t α_t H_t`.

### 2.2 Heads

| Head | Formula | Trained with |
| --- | --- | --- |
| Positivity | `r_P = w_P · z` | pairwise hinge loss |
| Opinion strength | `r_S = w_S · z` | pairwise hinge loss |
| Sentiment classifier | `p(y \| z) = softmax(W z + b)` | cross-entropy on SemEval only (DimABSA has no classes) |

### 2.3 Pair construction and loss (`relative_losses` in `src/ra_model.py`)

<p align="center"><img src="figures/diagrams/pair_construction.png" width="620" alt="Pair construction workflow"></p>

Pairs are built **inside each mini-batch**, and only between aspects from the **same dataset**, because SemEval labels and DimABSA ratings use different scales. Two aspects form an **ordered pair** when their gold targets differ by more than δ = 0.5. Each ordered pair is penalised with a hinge loss whenever the higher-ranked aspect does not lead by at least the margin m = 1:

```
L_pair = Σ_k  mean over ordered pairs (i, j) of  max(0, m − (r_k(i) − r_k(j)))
L      = L_CE + λ_o · L_pair + λ_s · L_sim        (λ_o = 1, λ_s = 0 in the final model)
```

`L_sim` is Parikh and Grauman's similar-pair term: the squared score difference for pairs within 0.25. Its weight λ_s was **tuned on the DimABSA dev set**, which selected λ_s = 0 (see [§5.6](#56-hyperparameter-selection-dev-set-only)).

### 2.4 Training (`src/ra_engine.py`)

Every step draws two batches:
- 16 **class-balanced** SemEval aspects, which give cross-entropy and label pairs;
- 16 DimABSA aspects, which give rating pairs.

Both batches pass through the shared model, and the parameters are updated with the sum of their losses. The epoch with the best **validation Macro-F1** is kept (a 15% stratified split of SemEval restaurants).

<details>
<summary><b>One training step, as a sequence diagram</b></summary>

```mermaid
sequenceDiagram
    autonumber
    participant SS as SemEval sampler<br/>(class-balanced)
    participant DS as DimABSA sampler
    participant M as Shared model
    participant L as Losses
    participant O as AdamW
    loop every training step
        SS->>M: 16 aspects with labels
        M->>L: class probabilities + r_P, r_S
        L-->>L: cross-entropy + label pairs (hinge)
        DS->>M: 16 aspects with valence V
        M->>L: r_P, r_S
        L-->>L: rating pairs (hinge), same dataset only
        L->>O: summed loss, gradients clipped at 1.0
    end
    Note over M,O: after each epoch: validation Macro-F1,<br/>keep the best epoch (3 epochs in total)
```

</details>

### 2.5 Using the scores (`src/ra_eval.py`)

| Task | How |
| --- | --- |
| Within-sentence comparison | the aspect with the higher `r_P` is described more positively |
| Entity ranking | mean `r_P` over all mentions of an aspect term or brand (≥ 8 mentions) |
| Comparative sentences (zero-shot) | each object is scored as an aspect, and the sentence prefers the object with the higher `r_P` |
| Unseen *conflict* class (zero-shot) | Gaussian per class in `(r_P, r_S)` space; conflict is modelled as lying between the negative and positive classes |

<details>
<summary><b>How every test set feeds the evaluation (diagram)</b></summary>

```mermaid
flowchart LR
    subgraph T[Test sets]
        T1[SemEval-2014<br/>restaurants + laptops]
        T2[DimABSA<br/>restaurants + laptops]
        T3[CompSent-19]
        T4[SemEval conflict aspects]
    end
    subgraph M[What is measured]
        M1[Macro-F1, per-class recall,<br/>confusion matrices]
        M2[Pairwise ranking accuracy,<br/>Spearman, Kendall, RMSE]
        M3[Within-sentence accuracy]
        M4[Entity ranking:<br/>aspect terms, brands]
        M5[Zero-shot BETTER / WORSE,<br/>cycle rate]
        M6[Zero-shot conflict AUROC]
    end
    T1 --> M1
    T2 --> M2
    T2 --> M3
    T2 --> M4
    T3 --> M5
    T4 --> M6
    M1 & M2 & M3 & M4 & M5 & M6 --> B[(3 seeds +<br/>paired bootstrap)]
```

</details>

### 2.6 Baselines

| Baseline | What it isolates |
| --- | --- |
| **BERT-CLS** | standard [CLS] classifier; scores read from probabilities: `P = p(pos) − p(neg)`, `S = 1 − p(neu)` |
| **Aspect pooling, CE only** | the same encoder as ours, trained only for classification; scores derived the same way (RQ1) |
| **Pointwise regression** | the **same architecture, data and targets**, but trained with MSE on absolute target values. It is the key control for RQ2. |

<details>
<summary><b>Design decisions that were tested and rejected</b></summary>

| Design | Outcome | Where |
| --- | --- | --- |
| Classifier that sees only the attribute scores (concept-bottleneck style) | Ranking held up, but classification was unstable: Macro-F1 62.5 ± 11.3 | `results/main_experiments`, ablation |
| Arousal as a third attribute ("intensity") | Redundant with opinion strength (r = 0.73–0.92 with `abs(V − 5)`); adds nothing | EDA + ablation |
| Pair memory bank (512 detached scores, about 70× more pairs) | No gain: all differences within ±0.2 points | `results/robustness` |
| Similar-pair term (λ_s = 0.1) | Slightly worse on the dev set, so λ_s = 0 was chosen | `results/robustness/tuning_dev.csv` |

</details>

A longer write-up with every equation is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## 3. Repository structure

<p align="center"><img src="figures/diagrams/pipeline.png" width="100%" alt="Pipeline from data to verification"></p>

<details>
<summary><b>Full directory tree</b></summary>

```
ABSA/
├── .github/workflows/ci.yml      tests + result verification on every push
├── README.md
├── LICENSE                       MIT
├── requirements.txt
├── report/
│   ├── G8_Final_Report_Data_Science.pdf    final evaluation report (28 pages)
│   └── G8_Final_Report_Data_Science.docx   editable Word source of the report
├── .gitignore
├── src/                          core library (imported by scripts and notebooks)
│   ├── ra_data.py                datasets, attribute targets, leakage report, batching
│   ├── ra_model.py               aspect-aware encoder, heads, pairwise / memory-bank / pointwise losses
│   ├── ra_engine.py              training loop and prediction
│   ├── ra_eval.py                all metrics, bootstrap CIs, paired tests
│   ├── data.py, engine.py        shared helpers (SemEval parsing, seeding); also the preliminary model
│   └── model.py                  preliminary label-ranking model
├── scripts/                      runnable entry points
│   ├── run_ra.py                 main experiments and component ablations
│   ├── run_robust.py             dev-set tuning, final comparison, RoBERTa, pair memory bank
│   ├── train_final.py            train the final model once and save a checkpoint
│   ├── predict.py                score new sentences with a saved checkpoint
│   ├── plot_ra.py                figures for one experiment folder
│   ├── human_eval.py             builds / scores the pairwise human-evaluation form
│   ├── verify_results.py         integrity checks (checksums, README numbers, links, commands)
│   ├── make_readme_figures.py    overview charts for this README, drawn from results/tables
│   └── preliminary/              earlier label-ranking model (run_experiments, compare, explain)
├── notebooks/
│   ├── 01_EDA.ipynb                        exploratory analysis (executed)
│   ├── 02_Main_Experiments_Colab.ipynb     self-contained Colab version of run_ra.py --suite all
│   ├── 03_Component_Ablations_Colab.ipynb  self-contained Colab version of run_ra.py --suite extra
│   ├── 04_Robustness_Colab.ipynb           self-contained Colab version of run_robust.py
│   ├── 05_Results_Analysis.ipynb           final tables and figures from saved results (executed)
│   ├── 06_Train_and_Predict_Colab.ipynb    train + save the final model, score your own sentences
│   └── preliminary/Label_Ranking_Baseline_Colab.ipynb
├── results/                      frozen experimental outputs (see docs/RESULTS_FILES.md)
│   ├── MANIFEST.sha256           checksums of every frozen result and figure
│   ├── tables/                   final tables used in the report and this README
│   ├── eda/                      dataset statistics
│   ├── main_experiments/         main model, 3 baselines, 4 ablations, cross-domain (3 seeds)
│   ├── component_ablations/      each loss removed in turn (3 seeds)
│   ├── robustness/               tuning, final BERT/RoBERTa comparison, pair bank; scores/ = per-aspect test scores
│   ├── bottleneck_attempt/       first design (historical)
│   └── preliminary_label_ranking/  earlier model (historical)
├── figures/
│   ├── diagrams/                 architecture, pipeline, pair construction, example sentence
│   ├── readme/                   overview charts drawn from the saved tables
│   ├── eda/  analysis/  robustness/  main_experiments/  component_ablations/
├── demo/                         compare_aspects.py: explore the saved model scores (no GPU)
├── tests/                        unit tests (losses, metrics) + notebook/src consistency test
├── human_eval/                   prepared pairwise human-evaluation form (not collected)
├── docs/                         methodology, result-file reference, audit log
└── data/                         put the SemEval-2014 XML files here (not redistributed)
```

</details>

| Kind | Files |
| --- | --- |
| **Final evaluation report** | [`report/G8_Final_Report_Data_Science.pdf`](report/G8_Final_Report_Data_Science.pdf) (Word source: `.docx` in the same folder) |
| **Core implementation** | `src/` |
| **Experiments (training)** | `scripts/run_ra.py`, `scripts/run_robust.py`, notebooks `02`–`04` |
| **Analysis (no training)** | `notebooks/05_Results_Analysis.ipynb`, `scripts/plot_ra.py` |
| **Exploration** | `notebooks/01_EDA.ipynb` |
| **Validation** | `scripts/verify_results.py`, `tests/` |
| **Generated outputs** | `results/`, `figures/` (frozen; checked against `results/MANIFEST.sha256`) |
| **Historical / preliminary** | `scripts/preliminary/`, `notebooks/preliminary/`, `results/preliminary_label_ranking/`, `results/bottleneck_attempt/` |

> **Note on the Colab notebooks.** Notebooks `02`–`04` contain inline copies of the `src/` modules, so that each one runs on Colab without uploading the repository. [`tests/test_notebook_sync.py`](tests/test_notebook_sync.py) compares every function and class in these copies with `src/`, ignoring docstrings, and **fails in CI as soon as one drifts**. The experiment drivers inside the notebooks correspond to `scripts/run_ra.py` and `scripts/run_robust.py`. Notebook `06` contains no copy: it clones the repository and calls the scripts.

---

## 4. Execution guide

### 4.1 What to run, in which order

| Order | File / script | Purpose | When to run | Dependencies |
| --- | --- | --- | --- | --- |
| 0 | `pip install -r requirements.txt` | install the pinned packages | once | Python 3.13 (3.10+ works) |
| 1 | data setup (see [§8.2](#82-datasets)) | get SemEval XML, clone DimABSA and CompSent-19 | once | internet |
| 2 | `python scripts/verify_results.py` | check that the frozen results are intact | any time; **validation only** | none (standard library) |
| 3 | `python -m pytest tests -q` | unit tests of losses and metrics; notebook copies match `src/` | any time; **validation only** (also runs in CI) | torch, numpy, pandas, scipy, scikit-learn |
| 4 | `notebooks/01_EDA.ipynb` | dataset statistics and EDA figures | optional; **exploration** | step 1 |
| 5 | `scripts/run_ra.py --suite all` (= notebook 02) | main model, 3 baselines, 4 ablations, cross-domain | **once** (about 3 h on a T4) | step 1, GPU |
| 6 | `scripts/run_ra.py --suite extra` (= notebook 03) | component ablations (each loss removed) | **once** (about 1 h) | step 1, GPU |
| 7 | `scripts/run_robust.py` (= notebook 04) | dev-set tuning, final BERT/RoBERTa comparison, pair bank | **once** (about 2.5 h) | step 1, GPU |
| 8 | `notebooks/05_Results_Analysis.ipynb` | final tables (`results/tables`) and figures (`figures/analysis`) | after 5–7, or directly on the frozen results | results of 5–7 |
| 9 | `scripts/plot_ra.py` | per-experiment figures | optional | results of 5 or 6 |
| 9b | `python scripts/make_readme_figures.py` | redraw the two overview charts in this README | optional | `results/tables`, `results/eda` |
| 10 | `python demo/compare_aspects.py` | explore saved model scores | any time | pandas, frozen results |
| 11 | `scripts/train_final.py` (= notebook 06) | train the final model once and **save a checkpoint** | optional: a checkpoint is already published as a Release (§4.4) | step 1, GPU |
| 12 | `scripts/predict.py` | score **new sentences** with the checkpoint | any time | released checkpoint, or step 11 |
| — | `scripts/human_eval.py make` | rebuild the human-evaluation form | **do not rerun**; the form is already built | `results/main_experiments` |
| — | `scripts/preliminary/*` | earlier label-ranking model | optional, historical | step 1, GPU |

> **Do not rerun steps 5–7 just to read the results.** They retrain every model and overwrite the frozen outputs. A rerun on another GPU or library version can differ in the last decimal. To *inspect* the results, use notebook 05, the tables in `results/tables/`, or the demo.

### 4.2 Quick start (no GPU, about one minute)

```bash
git clone https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis.git
cd Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis
pip install -r requirements.txt
python scripts/verify_results.py           # checksums, README numbers, links, commands
python -m pytest tests -q                  # 10 tests: losses, metrics, notebook/src sync
python demo/compare_aspects.py             # real model scores for a test sentence
```

### 4.3 Full reproduction (GPU)

<details>
<summary><b>Commands for all three experiments</b></summary>

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/DimABSA/DimABSA2026 external/DimABSA2026
git clone --depth 1 https://github.com/uhh-lt/comparative external/comparative
# put the four SemEval-2014 XML files in data/  (see data/README.md)

DIM=external/DimABSA2026/task-dataset/track_a/subtask_1/eng
COMP=external/comparative/Classification/all_data_files

# step 5: main experiments (3 seeds)
python scripts/run_ra.py --data data --dim $DIM --comp $COMP --out results/main_experiments --suite all

# step 6: component ablations (3 seeds, no cross-domain runs)
python scripts/run_ra.py --data data --dim $DIM --comp $COMP --out results/component_ablations --suite extra --cross_seeds

# step 7: tuning + final comparison + RoBERTa + pair bank (3 seeds)
python scripts/run_robust.py --data data --dim $DIM --comp $COMP --out results/robustness

# step 8: open and run notebooks/05_Results_Analysis.ipynb (Jupyter, from the notebooks/ folder)
# step 9 (optional)
python scripts/plot_ra.py --res results/main_experiments --out figures/main_experiments
```

</details>

**On Colab instead:** open notebook 02, 03 or 04, set *Runtime → T4 GPU*, choose *Run all*, and upload the four XML files when asked. The notebooks clone DimABSA and CompSent-19 themselves. Each notebook downloads a results zip at the end; unzip it into the matching `results/` folder, then run notebook 05.

**Smoke test (CPU, minutes):** add `--limit 64 --epochs 1 --seeds 42 --abl_seeds 42 --cross_seeds` to any `run_ra.py` command, and `--limit 64 --epochs 1 --seeds 42 --skip_tune` to `run_robust.py`. Write the output to a scratch folder, not to `results/`.

### 4.4 Use the trained model on your own sentences

A trained checkpoint of the final model (BERT-base, relative attributes, λ_s = 0, margin 1, seed 42) is published as a **[GitHub Release](https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/releases)** asset: `ra_bert_seed42.zip`, about 405 MB. It is not stored in Git because of its size.

```bash
# 1. download and unzip the checkpoint (or download it from the Releases page)
curl -L -o ra_bert_seed42.zip https://github.com/HarshitaShibe/Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis/releases/download/v1.0/ra_bert_seed42.zip
mkdir -p checkpoints && unzip ra_bert_seed42.zip -d checkpoints

# 2. score your own sentences (CPU is enough)
python scripts/predict.py --model checkpoints/ra_bert_seed42 \
    --sentence "Battery life is great, the screen is fine and the keyboard is terrible" \
    --aspects "battery life" screen keyboard
python scripts/predict.py --model checkpoints/ra_bert_seed42 --csv my_aspects.csv --out scored.csv
```

Real output of the published checkpoint (full output in [`demo/predict_sample_output.txt`](demo/predict_sample_output.txt)):

```text
      aspect predicted  p_negative  p_neutral  p_positive  positivity  opinion_strength
battery life  positive       0.003      0.005       0.992       2.603             1.144
      screen  positive       0.028      0.070       0.902       1.330            -0.147
    keyboard  negative       0.990      0.005       0.005      -3.032             1.328

most to least positively described: battery life > screen > keyboard
```

*"Fine"* is still classified as positive, but the attributes show more than the label can. The screen is described **less positively** than the battery, and with the **weakest opinion** of the three aspects.

**The checkpoint was verified against the saved results.**
- Its test metrics equal the seed-42 run of the robustness experiment exactly: rest Macro-F1 77.00, positivity ranking 87.18 (rest) and 85.79 (laptop), opinion-strength ranking 77.77 and 74.97 (see `meta.json`).
- On the first 300 DimABSA restaurant test aspects, its CPU scores differ from the saved GPU scores in [`results/robustness/scores/rabert__seed42.csv`](results/robustness/scores/rabert__seed42.csv) by at most 0.005, the difference between fp16 and fp32 (Spearman ρ = 0.99999).

<details>
<summary><b>Train the checkpoint yourself</b></summary>

[`scripts/train_final.py`](scripts/train_final.py) trains the final model with exactly the settings of the robustness experiment, saves the checkpoint, and prints its test metrics next to the reported 3-seed values. On Colab, [`notebooks/06_Train_and_Predict_Colab.ipynb`](notebooks/06_Train_and_Predict_Colab.ipynb) does the same and lets you download the zip.

```bash
python scripts/train_final.py --data data --dim $DIM --out checkpoints/ra_bert_seed42      # GPU, ~15-20 min
```

</details>

---

## 5. Results and evaluation

### 5.1 Experimental protocol

```mermaid
flowchart LR
    subgraph E1["Main experiments · run_ra.py --suite all · notebook 02"]
        a1[Ours, λ_s = 0.1]:::ours
        a2[BERT-CLS]
        a3[Aspect pooling, CE only]
        a4[Pointwise regression]
        a5[4 ablations:<br/>labels only · no similar pairs ·<br/>+ arousal · bottleneck]
        a6[Ours + pointwise<br/>trained on laptops]
    end
    subgraph E2["Component ablations · run_ra.py --suite extra · notebook 03"]
        b1[Ours]:::ours
        b2[no positivity loss · no opinion-strength loss ·<br/>no classification loss]
    end
    subgraph E3["Robustness · run_robust.py · notebook 04"]
        c0[Dev tuning: λ_s × margin<br/>→ λ_s = 0, m = 1]
        c1[Ours vs pointwise, BERT]:::ours
        c2[Ours vs pointwise, RoBERTa]:::ours
        c3[Ours + pair memory bank]
        c0 --> c1
    end
    E1 --> R[(results/)]
    E2 --> R
    E3 --> R
    R --> N[05_Results_Analysis.ipynb<br/>→ results/tables + figures/analysis]
    classDef ours fill:#fdebe3,stroke:#eb6834,color:#191919
```

All three experiments use seeds 42, 43 and 44.

| Item | Setting |
| --- | --- |
| Training data | SemEval-2014 **restaurants** train (85%; 15% stratified validation) + DimABSA restaurant train pairs |
| Test sets | SemEval-2014 restaurant / laptop test (classification); DimABSA restaurant / laptop test (ranking); CompSent-19 (comparison) |
| Domains | trained on restaurants, so **laptop columns are cross-domain**; the reverse direction is also run (§5.4) |
| Seeds | 42, 43, 44; results are reported as mean ± standard deviation |
| Significance | 95% bootstrap CIs (1,000 resamples) and **paired bootstrap tests** on the same resampled test items |
| Model selection | epoch with the best validation Macro-F1; loss weights tuned on the DimABSA **dev** set only |
| Hardware | Google Colab, NVIDIA Tesla T4 (16 GB), fp16 |

### 5.2 Evaluation metrics

<details>
<summary><b>Definitions of all metrics</b></summary>

| Metric | Definition | Why |
| --- | --- | --- |
| **Macro-F1** | mean F1 over negative / neutral / positive | neutral is a minority class |
| **Pairwise ranking accuracy** | share of test pairs with gold gap > 0.5 that the model orders correctly | the main relative measure |
| Spearman ρ, Kendall τ | rank correlation with human valence | whole-list agreement |
| Within-sentence accuracy | pairwise accuracy restricted to aspects of the same sentence | the comparison users care about |
| Entity Kendall τ | model vs. human order of aspect terms / brands (≥ 8 mentions) | ranking across reviews |
| CompSent-19 Macro-F1, cycle rate | BETTER/WORSE prediction; share of cyclic object triads | zero-shot comparison and transitivity |
| Calibrated RMSE | RMSE after a linear map to 1–9 fitted on the dev set | absolute accuracy (where pointwise should win) |

</details>

### 5.3 Main comparison (RQ1, RQ2)

Source: [`results/tables/main_comparison.csv`](results/tables/main_comparison.csv). Rank columns are pairwise ranking accuracy against DimABSA human valence (%). P = positivity, S = opinion strength.

| Model | Macro-F1 rest | Macro-F1 lap | P rank rest | P rank lap | S rank rest | S rank lap |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-CLS (scores from classifier) | 74.3 ± 0.6 | 69.2 ± 2.3 | 83.4 ± 0.6 | 83.0 ± 0.7 | 67.9 ± 3.2 | 66.1 ± 3.0 |
| Aspect pooling, classification only | 76.1 ± 0.8 | 72.7 ± 0.8 | 83.6 ± 0.4 | 84.2 ± 0.1 | 69.6 ± 1.6 | 68.7 ± 1.4 |
| Pointwise regression (same data) | 76.2 ± 0.5 | 73.2 ± 1.9 | 86.1 ± 0.2 | 85.6 ± 0.5 | 75.5 ± 0.9 | 73.7 ± 1.3 |
| **Relative attributes (ours)** | **77.4 ± 1.7** | 73.0 ± 1.0 | **87.2 ± 0.2** | **85.9 ± 0.4** | **77.3 ± 0.5** | **75.6 ± 0.6** |
| Pointwise regression, RoBERTa | 79.4 ± 1.0 | 76.4 ± 0.5 | 88.1 ± 0.5 | 88.2 ± 1.1 | 77.5 ± 0.6 | 77.0 ± 1.7 |
| **Relative attributes, RoBERTa** | **80.6 ± 0.4** | **77.1 ± 1.9** | **88.8 ± 0.5** | **88.4 ± 0.5** | **79.2 ± 0.7** | **78.5 ± 1.2** |

<p align="center"><img src="figures/readme/headline_ranking.png" width="820" alt="Ranking accuracy of the four BERT models"></p>

**What the numbers mean.**
- *RQ1.* Classifier probabilities already contain some order information (83–84% positivity accuracy). They describe **opinion strength** poorly (66–70%), because the confidence that an aspect is not neutral is a different quantity from how strongly an opinion is worded. Learning the attributes from pairs adds 3.6 (P) and 7.7 (S) points on restaurants, and the paired tests against both classifier baselines are significant on every seed. Classification does not suffer, and neutral F1 rises to 61.0% (55.2% for BERT-CLS).
- *RQ2.* Pointwise regression already gains a lot because it uses the human ratings. Pairwise training on **exactly the same data** is still ahead. Table 5.3b shows the paired tests.

**5.3b Paired bootstrap tests, ours − pointwise** ([`paired_tests_final_model.csv`](results/tables/paired_tests_final_model.csv); points, mean over seeds, seeds where the 95% CI excludes 0)

| Measure | BERT: Δ [95% CI] | seeds | RoBERTa: Δ [95% CI] | seeds |
| --- | --- | --- | --- | --- |
| Positivity rank, restaurants | +1.09 [0.68, 1.51] | 3/3 | +0.76 [0.24, 1.29] | 3/3 |
| Positivity rank, laptops (cross-domain) | +0.21 [−0.13, 0.56] | 1/3 | +0.19 [−0.29, 0.69] | 2/3 |
| Opinion-strength rank, restaurants | +1.83 [1.21, 2.44] | 3/3 | +1.68 [0.83, 2.49] | 3/3 |
| Opinion-strength rank, laptops | +1.90 [1.13, 2.66] | 3/3 | +1.48 [0.53, 2.44] | 3/3 |
| Macro-F1, restaurants | +1.13 [−0.54, 2.80] | 1/3 | +1.21 [−0.62, 3.13] | 1/3 |

Classification differences are **not** significant. The ranking gains are significant, apart from positivity in the cross-domain direction, which is a tie.

### 5.4 Where the gain comes from, and transfer (RQ3)

**Gain by gold gap** ([`ranking_by_gold_gap.csv`](results/tables/ranking_by_gold_gap.csv), BERT, ours − pointwise, points):

| Gold valence gap | Positivity, rest | Positivity, lap | Opinion strength, rest | Opinion strength, lap |
| --- | --- | --- | --- | --- |
| 0.5–1 (close pairs) | **+2.87** | +1.42 | +1.97 | +1.73 |
| 1–2 | +1.93 | +0.72 | +1.70 | +1.97 |
| 2–4 | +0.25 | −0.48 | +1.74 | +2.31 |
| above 4 | −0.06 | −0.24 | — | — |

Pairwise supervision helps on the **fine distinctions** that a relative representation is meant to capture. Clearly different aspects are ordered almost perfectly by both models. On laptops, a small loss on easy pairs cancels the gain on close pairs, which explains the overall tie there.

**Cross-domain, both directions** ([`cross_domain.csv`](results/tables/cross_domain.csv); model with λ_s = 0.1):

| Trained on | Model | P rank rest | P rank lap | Macro-F1 rest | Macro-F1 lap |
| --- | --- | --- | --- | --- | --- |
| restaurants | Ours | 86.9 ± 0.2 | 85.6 ± 0.5 | 76.6 ± 1.2 | 72.8 ± 1.5 |
| restaurants | Pointwise | 86.1 ± 0.2 | 85.6 ± 0.5 | 76.2 ± 0.5 | 73.2 ± 1.9 |
| laptops | Ours | 84.7 ± 0.1 | 86.9 ± 0.3 | 71.9 ± 1.5 | 75.3 ± 1.5 |
| laptops | Pointwise | 84.1 ± 0.2 | 86.5 ± 0.1 | 71.9 ± 1.7 | 74.9 ± 1.3 |

For our model, moving to the unseen domain costs 1.3–2.2 points of positivity ranking but 3.4–3.8 points of Macro-F1. The **scores transfer better than the class decisions**.

### 5.5 Ablation study

Source: [`results/tables/ablations.csv`](results/tables/ablations.csv). Restaurants, 3 seeds. The reference is the **similar-pair variant** (λ_s = 0.1), which was the reference configuration when the ablations were run; removing its similar-pair term gives the **final model** used everywhere else.

| Variant | Macro-F1 | P rank | S rank | Within-sentence |
| --- | --- | --- | --- | --- |
| Reference: similar-pair variant (λ_s = 0.1) | 76.6 ± 1.2 | 86.9 ± 0.2 | 76.9 ± 0.5 | 80.8 ± 0.9 |
| **Final model**: no similar-pair term (λ_s = 0) | 77.4 ± 1.7 | 87.2 ± 0.2 | 77.3 ± 0.5 | 80.3 ± 0.4 |
| Labels only (no DimABSA pairs) | 76.2 ± 0.2 | 82.8 ± 0.5 | 67.5 ± 2.4 | 75.7 ± 1.2 |
| No positivity ranking loss | 76.6 ± 0.7 | 59.1 ± 16.1 | 75.9 ± 0.6 | 52.8 ± 11.1 |
| No opinion-strength ranking loss | 75.8 ± 1.2 | 87.1 ± 0.3 | 66.5 ± 6.8 | 79.9 ± 0.8 |
| No classification objective | — | 87.1 ± 0.1 | 76.6 ± 0.2 | 79.7 ± 1.8 |
| + arousal as a third attribute | 76.5 ± 1.2 | 86.7 ± 0.2 | 76.5 ± 0.5 | 80.0 ± 1.6 |
| Bottleneck classifier on `(r_P, r_S)` | 62.5 ± 11.3 | 86.9 ± 0.1 | 76.7 ± 0.3 | 81.3 ± 0.6 |

1. **Each attribute needs its own pairs.** Without its loss, positivity falls to about chance level, with high variance across seeds. Removing the opinion-strength loss costs 10.4 points of S rank and leaves positivity unchanged.
2. **The human ratings are the most valuable supervision.** With labels only, the model loses 4.1 (P) and 9.4 (S) points, because labels cannot order aspects of the same class.
3. **Ranking and classification do not interfere.** Removing cross-entropy leaves the rankings unchanged.
4. **Some components add nothing.** These are the similar-pair term, arousal, and the bottleneck classifier; the bottleneck preserves ranking but is unstable at classification.

### 5.6 Hyperparameter selection (dev set only)

[`results/robustness/tuning_dev.csv`](results/robustness/tuning_dev.csv), BERT, seed 42. The rule, fixed in advance, was to keep the default (λ_s = 0.1, m = 1) unless another setting was at least 0.5 point better on the mean dev ranking accuracy. The setting **λ_s = 0, m = 1** scored 84.7 against 84.0 for the default, so it was adopted.

### 5.7 Comparison tasks, absolute error and other observations

<details>
<summary><b>Table: comparison tasks, entity rankings, CompSent-19 and absolute error</b></summary>

| Measure (mean over 3 seeds) | BERT-CLS | CE only | Pointwise | **Ours** | Ours, RoBERTa |
| --- | --- | --- | --- | --- | --- |
| Within-sentence accuracy, rest (%) | 67.7 | 76.1 | 77.9 | **80.3** | 82.0 |
| Restaurant aspects vs. human order, Kendall τ | 0.612 | 0.705 | 0.746 | 0.719 | 0.766 |
| Laptop brands vs. human order, Kendall τ | 0.809 | 0.833 | 0.929 | 0.905 | 0.833 |
| CompSent-19 Macro-F1, zero-shot (%) | 55.3 | 67.9 | 61.9 | 62.8 | 81.2 |
| CompSent-19 cyclic triads (gold labels: 27.1%) | 0.127 | 0.190 | 0.166 | 0.113 | 0.229 |
| Calibrated RMSE, positivity (lower is better) | 1.346 | 1.287 | **1.194** | 1.260 | 1.174 |

Sources: [`main_comparison.csv`](results/tables/main_comparison.csv), [`absolute_error_consistency_entities.csv`](results/tables/absolute_error_consistency_entities.csv).

</details>

- **Entity rankings** rest on small sets (26 aspects, 8 brands); a single swapped pair of brands changes τ by about 0.07. Pointwise regression is as good here.
- **CompSent-19** is above the majority-class level (about 41% Macro-F1) for every model, but varies strongly between seeds. RoBERTa helps most.
- **Neutral is the hardest class** for every model ([`per_class_recall.csv`](results/tables/per_class_recall.csv)). Neutral recall is 41.7% for BERT-CLS, 53.4% for pointwise and 57.7% for ours; negative and positive recall stay between 80% and 95%.
- **Zero-shot conflict detection** in `(r_P, r_S)` space reaches AUROC 0.72 (restaurants) and 0.69 (laptops), about the same as pointwise regression (0.72 / 0.71).
- **Error analysis** ([`error_examples.csv`](results/tables/error_examples.csv)): the largest ranking errors involve sarcasm, praise expressed through comparison or negation, and sentiment taken from a neighbouring aspect.

---

## 6. Results gallery

All images are generated from the saved results by the code in this repository.

| | |
| --- | --- |
| <img src="figures/analysis/pairwise_gain_by_gap.png" width="420"><br><sub>Ours − pointwise by gold gap (mean ± sd over seeds)</sub> | <img src="figures/robustness/paired_differences.png" width="420"><br><sub>Paired differences with 95% CIs (BERT, RoBERTa, pair bank)</sub> |
| <img src="figures/analysis/ablations_ranking.png" width="420"><br><sub>Ablation study: ranking accuracy</sub> | <img src="figures/analysis/cross_domain.png" width="420"><br><sub>Cross-domain transfer in both directions</sub> |
| <img src="figures/analysis/confusion_matrices.png" width="420"><br><sub>Confusion matrices, restaurants (3 seeds summed)</sub> | <img src="figures/main_experiments/attribute_space.png" width="420"><br><sub>Learned attribute space by gold class (λ_s = 0.1 model, seed 42)</sub> |
| <img src="figures/main_experiments/entities_lap_brands.png" width="420"><br><sub>Laptop brands: human vs. model order</sub> | <img src="figures/eda/dimabsa_va_redundancy.png" width="420"><br><sub>EDA: arousal is redundant with opinion strength</sub> |

<details>
<summary><b>More EDA figures</b></summary>

| | |
| --- | --- |
| <img src="figures/eda/semeval_label_distribution.png" width="420"><br><sub>SemEval-2014 class balance</sub> | <img src="figures/eda/dimabsa_va_distributions.png" width="420"><br><sub>DimABSA valence and arousal</sub> |
| <img src="figures/eda/pair_gap_distribution.png" width="420"><br><sub>Valence gaps over all training pairs</sub> | <img src="figures/eda/compsent_overview.png" width="420"><br><sub>CompSent-19 overview</sub> |

</details>

---

## 7. Demo

[`demo/compare_aspects.py`](demo/compare_aspects.py) needs no GPU, no training and no download. It reads the per-aspect scores that the final model wrote for the DimABSA test sets, and prints them next to the human ratings. Full output: [`demo/sample_output.txt`](demo/sample_output.txt).

```text
$ python demo/compare_aspects.py
Sentence (rest26_aspect_va_test_688, dim_rest_test):
  "I can't vouch for the peanut butter or meatless menu , but the meat sandwiches that we bought were absolutely phenomenal"

  aspect                       human valence (1-9)  model positivity  model opinion strength
  meat sandwiches                             8.12              4.16                    2.98
  meatless menu                               6.17             -2.01                    0.14
  peanut butter                               4.75             -2.50                    0.43

  order by human rating : meat sandwiches > meatless menu > peanut butter
  order by model score  : meat sandwiches > meatless menu > peanut butter
```

Other options: `--find battery` lists matching test sentences, `--sid <id>` shows one sentence, `--seed 43` uses another seed, and `--brands` ranks laptop brands across reviews. See [`demo/README.md`](demo/README.md) for the walkthrough. To score **new** sentences instead of the saved test set, download the released checkpoint and use `scripts/predict.py` ([§4.4](#44-use-the-trained-model-on-your-own-sentences)). The [84-second demo video](demo/demo.mp4) walks through one sentence end to end; [`demo/make_demo_video.py`](demo/make_demo_video.py) renders it from saved model outputs.

---

## 8. Reproducibility

### 8.1 Environment

- Python 3.13 (3.10+ works). [`requirements.txt`](requirements.txt) **pins the exact versions** with which the code, tests and verification were last checked; CI installs the same versions.
- The experiments were run on Google Colab (NVIDIA Tesla T4, 16 GB) with fp16.
- The analysis notebooks, demo, tests and verification run on CPU.

### 8.2 Datasets

<p align="center"><img src="figures/readme/data_overview.png" width="760" alt="Number of aspects per dataset split"></p>

| Dataset | How to get it | Used for |
| --- | --- | --- |
| SemEval-2014 Task 4 (restaurants, laptops) | official release; put the 4 XML files in `data/` ([`data/README.md`](data/README.md)) | class labels, classification tests |
| DimABSA (English, track A, subtask 1) | `git clone https://github.com/DimABSA/DimABSA2026 external/DimABSA2026` | valence pairs, ranking tests |
| CompSent-19 | `git clone https://github.com/uhh-lt/comparative external/comparative` | zero-shot comparison test |

Preprocessing is done in code, in `src/ra_data.py`:
- conflict aspects are kept aside for the zero-shot test;
- implicit (`NULL`) DimABSA aspects are dropped;
- DimABSA training sentences that also occur in a test set are removed;
- CompSent-19 keeps BETTER/WORSE sentences with annotator agreement ≥ 0.6.

A leakage report is written to [`results/eda/leakage.csv`](results/eda/leakage.csv).

### 8.3 Configuration

<details>
<summary><b>Training configuration</b></summary>

| Setting | Value |
| --- | --- |
| Encoder | `bert-base-uncased` (`roberta-base` as second encoder) |
| Max length / batch | 128 tokens / 16 SemEval + 16 DimABSA aspects per step |
| Optimiser | AdamW, lr 2e-5 (encoder) and 1e-3 (heads), weight decay 0.01, 10% linear warm-up, gradient clipping 1.0 |
| Epochs | 3 (best validation Macro-F1 kept) |
| Pairs | ordered gap δ = 0.5, similar gap 0.25, margin m = 1, λ_o = 1; λ_s = 0.1 in main experiments and ablations, 0 in the final model |
| Seeds | 42, 43, 44 |

</details>

The exact configuration of every run is saved as `config.json` next to its results.

### 8.4 Validation and integrity checks

```bash
python scripts/verify_results.py   # SHA-256 of all frozen results/figures, README numbers vs. CSVs, links, commands
python -m pytest tests -q          # losses and metrics on toy inputs; notebook copies match src/
```

---

## How the design evolved

Every step below is backed by saved results, so the design decisions can be traced.

```mermaid
flowchart LR
    s1["<b>Preliminary</b><br/>aspect pooling + ranking<br/>on class labels only<br/>Macro-F1 75.8"] --> s2["<b>Bottleneck attempt</b><br/>classifier sees only<br/>3 attribute scores<br/>Macro-F1 60.4 ± 10.3"]
    s2 -->|classifier moved to z,<br/>arousal dropped| s3["<b>Main experiments</b><br/>2 attributes, 3 baselines,<br/>ablations, cross-domain"]
    s3 --> s4["<b>Component ablations</b><br/>each loss removed"]
    s4 --> s5["<b>Robustness</b><br/>dev tuning → λ_s = 0<br/>RoBERTa · pair bank"]
    s5 --> s6["<b>Final model</b><br/>Macro-F1 77.4<br/>P rank 87.2 · S rank 77.3"]
    classDef fin fill:#fdebe3,stroke:#eb6834,color:#191919
    class s6 fin
```

---

## 9. Limitations and future work

**Limitations**
- **No human pairwise judgments.** A 30-pair form is prepared in [`human_eval/`](human_eval/README.md), but responses were not collected. "Human" always means DimABSA ratings, in which each aspect was rated on its own. There is also no inter-annotator ceiling for pairwise agreement.
- **Modest overall effect.** Pairwise over pointwise is worth 1–2 points overall and is a tie for cross-domain positivity. Pointwise regression is better on absolute values.
- **Dependent attributes.** Opinion strength is derived from the same valence annotation as positivity. Only SemEval's neutral labels give it an independent signal.
- **Small evaluation sets for some tasks.** The entity rankings cover 26 aspects and 8 brands, and CompSent-19 results vary across seeds.
- **Scope.** The study covers English only, two domains, base-size encoders, and a 3-epoch budget.
- **Data quirks.** The official SemEval-2014 data share one sentence between restaurant train and test, and one between laptop train and test (reported in `results/eda/leakage.csv`).
- **Historical folders.** `results/bottleneck_attempt/` and `results/preliminary_label_ranking/` were produced by earlier versions of the code. They are kept to document the development history. Only the preliminary model can still be rerun (with `scripts/preliminary/`).

**Future work**
- Run a pairwise human study, which tests the central claim directly.
- Combine pairwise and pointwise objectives to learn both order and scale.
- Add training signal for sarcasm, comparison and aspect attribution, which cause most errors.
- Extend to further DimABSA languages and domains, and to larger encoders.

---

## 10. Datasets, references and acknowledgements

The complete write-up is in the **[final evaluation report](report/G8_Final_Report_Data_Science.pdf)**. It covers the literature study, methodology with equations and algorithms, all experiments, the ablation study, the comparison with published models, and limitations.

<details>
<summary><b>References</b></summary>

1. M. Pontiki *et al.*, "SemEval-2014 Task 4: Aspect based sentiment analysis," *SemEval*, 2014.
2. L.-H. Lee *et al.*, "DimABSA: Building multilingual and multidomain datasets for dimensional aspect-based sentiment analysis," *ACL*, 2026. Data: <https://github.com/DimABSA/DimABSA2026>
3. A. Panchenko *et al.*, "Categorizing comparative sentences," *Workshop on Argument Mining*, 2019. Data: <https://github.com/uhh-lt/comparative>
4. D. Parikh and K. Grauman, "Relative attributes," *ICCV*, 2011.
5. H. P. Martinez, G. N. Yannakakis and J. Hallam, "Don't classify ratings of affect; rank them!," *IEEE Trans. Affective Computing*, 2014.
6. J. Devlin *et al.*, "BERT," *NAACL*, 2019; Y. Liu *et al.*, "RoBERTa," arXiv:1907.11692, 2019.
7. P. W. Koh *et al.*, "Concept bottleneck models," *ICML*, 2020.
8. Z. Xiao *et al.*, "BERT4GCN," *EMNLP*, 2021 (published BERT/RoBERTa ABSA baselines used for comparison in the report).

</details>

The datasets are **not redistributed** here; please follow their original licences and cite them when you use them.

**Acknowledgements.** AI assistance was used, with the permission of the course instructor, for literature search, writing and debugging code, and drafting documentation. All experiments were run on Google Colab, and every reported number was checked against the result files (`scripts/verify_results.py` repeats this check).

**Licence.** The code and documentation are released under the [MIT License](LICENSE). The datasets keep their own licences and are not covered by it.
