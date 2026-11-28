# Pairwise human evaluation (prepared, not collected)

`form.csv` holds 30 aspect pairs from the DimABSA restaurant test set. There are 10 pairs in each of three gold-valence-gap bins: under 0.75, 0.75–2 and above 2. Pairs were sampled from the gold scores only; the model played no part in choosing them. Raters answer which aspect is talked about more positively: A, B or same.

| File | Contents |
| --- | --- |
| `form.csv` | The 30 pairs given to raters |
| `key.csv` | Model answer and DimABSA gold answer for each pair (hidden from raters) |
| `responses_template.csv` | Expected response format: `rater, pair_id, answer` |
| `create_human_eval_form.gs` | Google Apps Script that builds a Google Form with these 30 pairs (paste into script.google.com and run `createForm`) |

Scoring: `python scripts/human_eval.py score --dir human_eval` gives Fleiss κ, model vs human majority, and gold vs human majority.

**Status:** responses were not collected for this project. The results therefore report agreement with DimABSA ratings, not direct human comparisons; this is stated as a limitation.

To rebuild the form from the saved model scores (normally not needed, because the form above is final): `python scripts/human_eval.py make --scores results/main_experiments/dim_rest_scores__main.csv --out human_eval`. With the default sampling seed, this reproduces `form.csv` exactly.
