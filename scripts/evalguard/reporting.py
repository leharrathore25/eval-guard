"""Check how results are reported: only accuracy? no baseline? no uncertainty? no seed?

This reads READMEs, notebooks (including their outputs) and code, and looks for
the words and calls that usually come with careful evaluation. Missing words do
not prove a mistake, so each result is a prompt to check, not a verdict.
"""

import re
from pathlib import Path

from .sources import SKIP_DIRS, read_text_for_scan

PATTERNS = {
    "accuracy": r"\baccuracy\b|accuracy_score",
    "other_metrics": r"\bprecision\b|\brecall\b|\bf1\b|f1_score|\bauc\b|roc_auc|classification_report|confusion_matrix|\bmae\b|\brmse\b",
    "baseline": r"\bbaseline\b|DummyClassifier|DummyRegressor|majority class|random guess",
    "uncertainty": r"confidence interval|\bbootstrap|cross_val_score|cross_validate|KFold|\bstd\b|standard deviation|±|\+/-",
    "seed": r"random_state\s*=|\bseed\b|manual_seed|set_seed",
}

TEXT_SUFFIXES = {".md", ".txt", ".rst", ".py", ".ipynb"}


def scan_reporting(root):
    """Return which reporting habits appear anywhere under root, and warnings for the missing ones."""
    root = Path(root)
    files = [root] if root.is_file() else [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in TEXT_SUFFIXES and not any(part in SKIP_DIRS for part in p.parts)
    ]
    found = {key: [] for key in PATTERNS}
    for file in files:
        text = read_text_for_scan(file)
        for key, pattern in PATTERNS.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                found[key].append(str(file))

    warnings = []
    if found["accuracy"] and not found["other_metrics"]:
        warnings.append(("only-accuracy", "high",
                         "Accuracy is the only metric mentioned. Add precision, recall and F1 "
                         "(per class), or AUC, especially if the classes are imbalanced."))
    if not found["baseline"]:
        warnings.append(("no-baseline", "medium",
                         "No baseline found (for example a majority-class DummyClassifier). "
                         "Without one, a score has nothing to be compared with."))
    if not found["uncertainty"]:
        warnings.append(("no-uncertainty", "medium",
                         "No confidence intervals, cross-validation or standard deviations found. "
                         "A single score from one split can change a lot with a different split."))
    if not found["seed"]:
        warnings.append(("no-seed", "info",
                         "No random seed found (random_state, seed). Results may not be reproducible."))

    return {
        "files_scanned": len(files),
        "found": {key: sorted(set(paths)) for key, paths in found.items()},
        "warnings": [{"check": c, "severity": s, "message": m} for c, s, m in warnings],
    }
