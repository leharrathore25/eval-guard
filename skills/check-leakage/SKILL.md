---
name: check-leakage
description: Find data leakage where scalers, vectorizers, imputers, feature selectors or oversamplers are fitted on the full dataset before the train/test split, in Python files or Jupyter notebooks. Use when the user asks about data leakage or why test scores look too good.
argument-hint: "[path to project, file or notebook]"
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" *), Read, Grep
---

Check `$ARGUMENTS` (or the current directory) for preprocessing that is fitted before the train/test split.

1. Run:

   `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" leakage <path>`

2. Open each reported line and confirm the finding. The check reads code in file order, so a notebook run out of order or a split inside a function can fool it.

3. For each confirmed case, explain in one or two sentences why it leaks (the fitted object has seen the test rows), and show the fix: split first and fit on the training data only, or use a scikit-learn `Pipeline` so cross-validation refits each step inside each fold.

4. Mention briefly that this check does not catch target leakage through features (a column that is only known after the outcome); ask the user whether any feature could be like that.
