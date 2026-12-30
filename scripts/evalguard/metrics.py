"""Check whether reported metrics tell the real story, from true labels and predictions.

Accuracy can look excellent on imbalanced data while the model misses most of the
rare class. This module compares accuracy with a majority-class baseline, reports
per-class precision and recall, and adds bootstrap confidence intervals so a
single number is not over-trusted. It uses only the Python standard library.
"""

import csv
import random
from collections import Counter


def load_labels(csv_path, true_col="y_true", pred_col="y_pred"):
    """Read true and predicted labels from a CSV file with a header row."""
    y_true, y_pred = [], []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {true_col, pred_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}. "
                             f"Found: {', '.join(reader.fieldnames or [])}")
        for row in reader:
            y_true.append(row[true_col].strip())
            y_pred.append(row[pred_col].strip())
    if not y_true:
        raise ValueError("CSV has no rows.")
    return y_true, y_pred


def per_class_scores(y_true, y_pred):
    """Precision, recall, F1 and support for every class."""
    scores = {}
    for cls in sorted(set(y_true) | set(y_pred)):
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred))
        fp = sum(t != cls and p == cls for t, p in zip(y_true, y_pred))
        fn = sum(t == cls and p != cls for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[cls] = {"precision": precision, "recall": recall, "f1": f1,
                       "support": sum(t == cls for t in y_true)}
    return scores


def accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def bootstrap_ci(y_true, y_pred, stat, n_resamples=1000, seed=0, level=0.95):
    """Percentile bootstrap confidence interval for stat(y_true, y_pred)."""
    rng = random.Random(seed)
    n = len(y_true)
    values = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(stat([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    values.sort()
    lo = values[int((1 - level) / 2 * n_resamples)]
    hi = values[int((1 + level) / 2 * n_resamples) - 1]
    return lo, hi


def evaluate(y_true, y_pred, n_resamples=1000, seed=0):
    """Return a dict with the numbers and a list of plain-English warnings."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred have different lengths.")
    n = len(y_true)
    counts = Counter(y_true)
    majority_class, majority_count = counts.most_common(1)[0]
    minority_class, minority_count = min(counts.items(), key=lambda kv: kv[1])
    baseline = majority_count / n
    acc = accuracy(y_true, y_pred)
    classes = per_class_scores(y_true, y_pred)
    macro_f1 = sum(c["f1"] for c in classes.values()) / len(classes)
    balanced_acc = sum(classes[c]["recall"] for c in counts) / len(counts)

    def minority_recall(t, p):
        return per_class_scores(t, p).get(minority_class, {"recall": 0.0})["recall"]

    acc_ci = bootstrap_ci(y_true, y_pred, accuracy, n_resamples, seed)
    rec_ci = bootstrap_ci(y_true, y_pred, minority_recall, n_resamples, seed)

    warnings = []
    minority_share = minority_count / n
    if len(counts) > 1 and minority_share < 0.2:
        warnings.append(("imbalanced", "medium",
                         f"The data is imbalanced: class '{minority_class}' is only {minority_share:.1%} of the rows. "
                         "Accuracy alone is misleading here; report per-class recall and F1."))
    if acc - baseline < 0.05:
        warnings.append(("near-baseline", "high",
                         f"Accuracy ({acc:.1%}) is within 5 points of always predicting '{majority_class}' "
                         f"({baseline:.1%}). The model may not be learning much."))
    min_recall = classes[minority_class]["recall"]
    if acc >= 0.9 and min_recall < 0.8 and len(counts) > 1:
        warnings.append(("accuracy-hides-misses", "high",
                         f"Accuracy is {acc:.1%}, but the model finds only {min_recall:.1%} of class "
                         f"'{minority_class}', so it misses {1 - min_recall:.1%} of them."))
    if acc_ci[1] - acc_ci[0] > 0.10 or n < 200:
        warnings.append(("small-test-set", "medium",
                         f"The test set is small (n={n}); the 95% interval for accuracy is "
                         f"{acc_ci[0]:.1%} to {acc_ci[1]:.1%}. Treat small differences between models with care."))

    return {
        "n": n,
        "class_counts": dict(counts),
        "accuracy": acc,
        "accuracy_ci95": acc_ci,
        "majority_class": majority_class,
        "majority_baseline": baseline,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "per_class": classes,
        "minority_class": minority_class,
        "minority_recall_ci95": rec_ci,
        "warnings": [{"check": c, "severity": s, "message": m} for c, s, m in warnings],
    }
