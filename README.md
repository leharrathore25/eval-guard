# eval-guard

A Claude Code plugin that checks how a machine learning model was evaluated, and points out the common mistakes that make results look better than they are.

I built it after finding these mistakes in my own work. In a college project on toxic comments, our model was about 95% accurate but missed 30% of the toxic comments, and its TF-IDF vectorizer had been fitted on all the data before the train/test split. eval-guard catches both.

## What it checks

| Check | What goes wrong | Skill |
|---|---|---|
| Preprocessing fitted before the split | A scaler, vectorizer, imputer, feature selector or oversampler that learns from all the data has seen the test rows, so test scores are too optimistic | `/eval-guard:check-leakage` |
| Accuracy on imbalanced data | 95% accuracy can mean the model misses most of the rare class | `/eval-guard:check-metrics` |
| No baseline | Without "always predict the most common class" to compare with, a score means little | `/eval-guard:audit` |
| No uncertainty | One score from one split can move a lot with a different split | `/eval-guard:audit`, `/eval-guard:check-metrics` |
| No random seed | Results cannot be reproduced | `/eval-guard:audit` |

`/eval-guard:audit` runs the leakage and reporting checks together.

## Install

In Claude Code:

```
/plugin marketplace add leharrathore25/eval-guard
/plugin install eval-guard@lehar-eval-guard
```

Or try it for one session from a clone:

```bash
git clone https://github.com/leharrathore25/eval-guard
claude --plugin-dir ./eval-guard
```

## Use

```
/eval-guard:audit path/to/project
/eval-guard:check-leakage notebook.ipynb
/eval-guard:check-metrics predictions.csv
```

`check-metrics` needs a CSV with a column of true labels and a column of predictions (`y_true` and `y_pred` by default). You can save one with:

```python
pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv("predictions.csv", index=False)
```

The checks are plain Python scripts with no dependencies, so you can also run them without Claude:

```bash
python3 scripts/run_evalguard.py audit path/to/project
python3 scripts/run_evalguard.py metrics predictions.csv
```

## Example: my toxic comment project

Running `audit` on [Toxic-Comment-Filtration-System](https://github.com/leharrathore25/Toxic-Comment-Filtration-System):

```
- [HIGH] NLP_DL_Main.ipynb:90 (fit-before-split)
    `tfidf_matrix = tfidf_vectorizer.fit_transform(df_filtered['comment_text'].values)`
    TfidfVectorizer.fit_transform() runs before the train/test split (line 113). It learns from
    the test rows too, so test scores can be too optimistic.
- [MEDIUM] no-baseline: No baseline found (for example a majority-class DummyClassifier).
- [MEDIUM] no-uncertainty: No confidence intervals, cross-validation or standard deviations found.
```

All three are real: the vectorizer's vocabulary and IDF weights were computed on every comment, including the test ones, and the project reported no baseline or confidence interval.

## How it works

- **Leakage**: parses each `.py` file and notebook (code cells in order) with Python's `ast` module, tracks which variables hold preprocessing objects, and flags any `fit`, `fit_transform`, `fit_resample` or `fit_on_texts` on them that comes before the first `train_test_split` or cross-validation splitter. It also flags `fillna(df.mean())`-style filling before the split.
- **Metrics**: computes accuracy, the majority-class baseline, per-class precision, recall and F1, balanced accuracy, and 95% bootstrap confidence intervals, then warns when accuracy hides misses on the rare class or is close to the baseline.
- **Reporting**: searches READMEs, notebooks (including outputs) and code for other metrics, a baseline, uncertainty and a seed.

## Limits

These are heuristics that read code without running it. They can be fooled by notebooks run out of order, a split inside a function, or a pipeline built in an unusual way, so the skills tell Claude to open and confirm every finding before reporting it. eval-guard does not check whether the test set reflects real use, label quality, or target leakage through features that are only known after the outcome.

## Tests

```bash
pip install pytest
python3 -m pytest
```

## License

MIT
