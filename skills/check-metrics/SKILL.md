---
name: check-metrics
description: Check whether a classifier's reported accuracy hides problems, from a CSV of true and predicted labels - compares with a majority-class baseline, reports per-class precision and recall, and adds bootstrap confidence intervals. Use when the user shares predictions or asks whether their metrics are trustworthy.
argument-hint: "[predictions.csv] [--true column] [--pred column]"
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" *), Read
---

Check the metrics for the predictions in `$ARGUMENTS`.

1. The CSV needs a column of true labels and a column of predicted labels. The defaults are `y_true` and `y_pred`. If the columns are named differently, read the header first and pass `--true <col> --pred <col>`. If the user has no CSV, explain how to save one in two lines of pandas: `pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv("predictions.csv", index=False)`.

2. Run:

   `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" metrics <csv> [--true COL] [--pred COL]`

3. Explain the result in plain words:
   - How accuracy compares with always predicting the most common class.
   - Which class the model handles worst, using recall, and what that means in practice (for example, how many toxic comments it lets through).
   - How wide the confidence intervals are, and whether the test set is big enough to compare two models.
   - Which metric the user should report instead of, or alongside, accuracy.

Keep it short and concrete. Do not invent numbers that the script did not print.
