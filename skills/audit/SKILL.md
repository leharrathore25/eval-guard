---
name: audit
description: Audit an ML project's evaluation for common mistakes - preprocessing fitted before the train/test split, accuracy-only reporting, no baseline, no uncertainty, no random seed. Use when the user asks to check, review or sanity-check how a model was evaluated.
argument-hint: "[path to project, file or notebook]"
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" *), Read, Grep, Glob
---

Audit the evaluation of the ML project at `$ARGUMENTS` (use the current directory if no path was given).

1. Run the checks:

   `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/run_evalguard.py" audit <path>`

2. The checks read code without running it, so they can be wrong. For every HIGH or MEDIUM finding, open the file at the reported line and confirm it:
   - For `fit-before-split`, check that the object really learns from the data and that the split really comes later in execution order (in notebooks, cells may have been run out of order).
   - For reporting gaps, search the project for the missing item before agreeing it is missing.
   Drop any finding that turns out to be wrong, and say that you dropped it and why.

3. Write a short report for the user:
   - Start with one line: how many confirmed problems, and the most important one.
   - For each confirmed problem: where it is, what goes wrong in plain words, and the smallest fix (show the corrected code when it is short, for example moving the split above the fit or wrapping steps in a scikit-learn `Pipeline`).
   - End with what eval-guard cannot check: whether the test set represents real use, label quality, and leakage through features that encode the target.

4. If the user has true labels and predictions saved, suggest `/eval-guard:check-metrics` for a metric-level check.

Do not change the user's files unless they ask you to apply a fix.
