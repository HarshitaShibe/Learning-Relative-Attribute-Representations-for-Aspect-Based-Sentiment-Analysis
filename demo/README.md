# Demo

The demo shows what the learned relative attributes do, using **real outputs of the trained model**.

It needs no GPU, no training, no dataset download and no model checkpoint. During the robustness experiment, the final model (relative attributes, BERT-base) wrote a positivity and an opinion-strength score for every aspect of both DimABSA test sets (`results/robustness/scores/rabert__seed{42,43,44}.csv`). The demo reads those files and prints the scores next to the human ratings.

```bash
pip install pandas
python demo/compare_aspects.py                                # the example sentence from the README
python demo/compare_aspects.py --find "battery"               # multi-aspect test sentences that mention a word
python demo/compare_aspects.py --sid lap26_aspect_va_test_383 # one sentence by id
python demo/compare_aspects.py --sid rest26_aspect_va_test_688 --seed 43   # the same sentence, another seed
python demo/compare_aspects.py --brands                       # laptop brands ranked across all reviews
```

[`sample_output.txt`](sample_output.txt) contains the output of the first and last commands.

## How to read the output

- **Human valence** is the DimABSA rating on a 1–9 scale, averaged over annotators.
- **Model positivity / opinion strength** are relative scores, so only their **order** is meaningful. A negative positivity score does not mean "negative sentiment"; it only means "described less positively than aspects with higher scores".
- The last lines compare the order given by the human ratings with the order given by the model.

## Walkthrough (for a presentation)

1. **Within a sentence.** Run the default command. All three aspects might receive the same or a similar polarity label, yet the human ratings order them, and so do the model scores.
2. **Across reviews.** Run `--brands`. Each brand is scored by the mean positivity over all its test mentions. The model order matches the human order except for one adjacent pair, *hp* and *lenovo*.
3. **Limits.** Run `--sid lap26_aspect_va_test_383` (*"The system boots up fast, the screen looks great, battery life is great"*). Here the model swaps *battery life* and *screen*, two aspects whose human ratings are close; close pairs are the hardest case. The README's error analysis lists the typical failures: sarcasm, comparison and negation.

## Scoring new sentences

This demo uses saved test-set scores. To score sentences of your own, download the released checkpoint `ra_bert_seed42.zip` from the repository's Releases page and run `scripts/predict.py`; see the main README, §4.4. [`predict_sample_output.txt`](predict_sample_output.txt) shows real output of that checkpoint.

## Video

[`demo.mp4`](demo.mp4) is an 84-second silent walkthrough (1280×720). It covers:
- one sentence and its aspect terms;
- the command that runs the model, and the predicted sentiment with probabilities;
- positivity and opinion-strength scores, and the resulting ranking;
- a DimABSA test sentence compared with human ratings;
- the laptop-brand ranking, and the key result.

Every number in it is a real output: the sentence scores come from `scripts/predict.py` with the v1.0 checkpoint ([`video_data/`](video_data)), and the human ratings and brand table come from the saved results. [`make_demo_video.py`](make_demo_video.py) re-renders it; this needs ffmpeg and the Inter and DejaVu Sans Mono fonts. Note that the model **scores** aspect terms but does not **extract** them: the aspects are given as input, as in SemEval aspect-term sentiment analysis.
