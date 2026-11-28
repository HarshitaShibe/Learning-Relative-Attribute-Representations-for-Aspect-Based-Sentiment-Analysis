# Repository audit and cleanup log

This log records the final audit before submission (28 Nov 2026). Its purpose is to make every change traceable.

## 1. What was inspected

Every file in the project folder was inspected before any change: 230 files, about 27 MB.

| Check | Result |
| --- | --- |
| Credentials, tokens, API keys | none found |
| Local machine paths (`C:\`, `/Users/`, `/home/`, Colab Drive mounts) | none found in code, notebooks or results |
| Caches (`__pycache__`, `.ipynb_checkpoints`), virtual environments, IDE folders | none present |
| Model checkpoints / large binaries | none; no `.pt`/`.bin` files were saved |
| Raw datasets | none committed (SemEval XML, DimABSA and CompSent-19 are obtained by the user) |
| Notebook errors | 0 error outputs; `01` and `05` are executed, `02`–`04` and the preliminary notebook are clean (no outputs) |
| Duplicate files | 10 byte-identical files between `results/main_experiments` and `results/component_ablations`. These are kept on purpose; see `docs/RESULTS_FILES.md` |
| Colab notebooks vs. `src/` | the inline library cells of notebooks 02 and 04 match `src/` line for line, apart from docstrings |
| Unused imports | one (`glob` in the preliminary `compare.py`); removed |

## 2. Files removed

| File | Why |
| --- | --- |
| *(none deleted)* | No genuinely unnecessary research file was found. |
| local working copies of the report (.docx/.pdf) | Kept out of Git (`local_reports/` in `.gitignore`); the final report is in `report/`. |

## 3. Files moved or renamed

Entry points were separated from the library, so that `src/` contains only importable modules.

| Before | After |
| --- | --- |
| `src/run_ra.py` | `scripts/run_ra.py` |
| `src/run_robust.py` | `scripts/run_robust.py` |
| `src/plot_ra.py` | `scripts/plot_ra.py` |
| `src/human_eval.py` | `scripts/human_eval.py` |
| `src/run_experiments.py` | `scripts/preliminary/run_experiments.py` |
| `src/compare.py` | `scripts/preliminary/compare.py` |
| `src/explain.py` | `scripts/preliminary/explain.py` |

Each moved script that imports library code has a two-line path setup at the top, so it still finds `src/` when run from the repository root. Usage lines in docstrings were updated to the new paths.

## 4. Code changes (behaviour unchanged)

| File | Change |
| --- | --- |
| `scripts/run_ra.py` | The final console print of paired tests crashed with `KeyError: 'vs'` when only the main model was run, because the table was empty. It is now skipped in that case. All result files were already written before this print, so no saved result was affected. |
| `scripts/preliminary/compare.py` | Removed the unused `import glob`. |
| `scripts/preliminary/run_experiments.py` | Usage lines now write to `results/preliminary_label_ranking`. |

No model, loss, metric, hyperparameter or random seed was changed. Every saved result is byte-identical to its frozen version (`results/MANIFEST.sha256`).

## 5. Files added

| File | Purpose |
| --- | --- |
| `README.md` | rewritten from scratch from the code and the saved results |
| `results/MANIFEST.sha256` | SHA-256 of all 195 frozen result and figure files, taken **before** any change |
| `scripts/verify_results.py` | checks checksums, README numbers against CSVs, Markdown links and documented commands |
| `tests/test_core.py` | 8 unit tests of the pairwise and pointwise losses, ranking accuracy, paired bootstrap and aspect matching |
| `demo/compare_aspects.py`, `demo/sample_output.txt`, `demo/README.md` | demo built on the saved model scores (real outputs, no GPU) |
| `figures/diagrams/*.png`, `docs/pipeline.dot` | architecture, pipeline, pair-construction diagrams; an example sentence drawn from saved scores |
| `docs/METHODOLOGY.md`, `docs/RESULTS_FILES.md`, `docs/AUDIT.md` | documentation |
| `report/G8_Final_Report_Data_Science.pdf`, `.docx` | final evaluation report (PDF and its Word source), added at the author's request; replaces the earlier `G8_Final_Report.pdf` |
| `LICENSE` | MIT License for the code and documentation (datasets excluded) |
| `scripts/make_readme_figures.py`, `figures/readme/*.png` | overview charts for the README, drawn from `results/tables` and `results/eda` |

## 6. Verification performed

| Check | Result |
| --- | --- |
| `scripts/run_ra.py --suite extra` smoke run (tiny BERT, 64 rows, CPU) | completed; all output files written |
| `scripts/run_robust.py` smoke run (tiny BERT and RoBERTa, 64 rows, CPU) | completed; 5 models |
| `scripts/plot_ra.py` on the frozen `results/main_experiments` | completed |
| `scripts/human_eval.py make` | reproduces the 30 pairs in `human_eval/form.csv` exactly |
| `scripts/preliminary/run_experiments.py` and `compare.py` smoke runs | completed |
| `python -m pytest tests -q` | 8 passed |
| `python scripts/verify_results.py` | all checks passed |

The smoke runs used tiny randomly initialised models and wrote to temporary folders, never to `results/`.

## 7. Items that need manual attention

- **Git.** The repository was pushed to GitHub. The pushed tree was checked: it contains no caches, reports folder or datasets.
- **Demo video.** None exists. `demo/README.md` explains how to add one.
- **Human evaluation.** Responses were never collected; this is stated as a limitation everywhere.

## 8. Follow-up improvements (after the first push)

| Issue found in review | Fix |
| --- | --- |
| Author list in the README differed from the report | README now lists the report's authors and affiliations |
| "tests passing" badge was static | `.github/workflows/ci.yml` runs the tests, `verify_results.py`, a compile check and the demo on every push; the badge shows the real CI status |
| No trained model could be used on new text | `scripts/train_final.py` trains and saves the final model; `scripts/predict.py` scores any sentence; `notebooks/06_Train_and_Predict_Colab.ipynb` does both on Colab. All three were smoke-tested end to end with a tiny model. Weights are not committed (too large), see README §4.4 |
| Library code duplicated in the Colab notebooks could drift | `tests/test_notebook_sync.py` compares every function and class in notebooks 02–04 and the preliminary notebook with `src/` (docstrings ignored), and fails on any difference. A deliberate one-character change to `src/ra_eval.py` was used to confirm that it fails |
| `requirements.txt` used only minimum versions | exact pins (the versions used for the final checks); CI installs the same ones |
| README too long | details (tree, full commands, metric definitions, secondary tables, configuration, references, two diagrams) moved into collapsible sections |
| Line endings could break the checksums on Windows | `.gitattributes` turns off end-of-line conversion for `results/` and marks `figures/` as binary |
| Local report folder name in `.gitignore` | the old local report folder is no longer in the project; `.gitignore` and `scripts/verify_results.py` now refer to a neutral `local_reports/` folder for any local copies |
| No published weights | The checkpoint `ra_bert_seed42.zip`, trained with notebook 06, is published as a GitHub Release asset (v1.0). Its test metrics equal the saved seed-42 robustness run exactly. Its scores on 300 test aspects match `results/robustness/scores/rabert__seed42.csv` within 0.005 (fp16 vs. fp32) |
