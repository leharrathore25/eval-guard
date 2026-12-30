"""Find preprocessing that is fitted on the full dataset before the train/test split.

If a scaler, vectorizer, imputer or feature selector learns from all of the data
before the data is split, information from the test set leaks into training and
the test score looks better than it should. This module looks for that pattern
in plain Python files and notebooks. It is a heuristic: it reads the code, it
does not run it, so every finding should be confirmed by reading the line.
"""

import ast
from dataclasses import dataclass, asdict

from .sources import iter_code_files, read_code

# Classes that learn something from the data when you call fit / fit_transform.
PREPROCESSORS = {
    # scaling
    "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Normalizer",
    "QuantileTransformer", "PowerTransformer",
    # text
    "TfidfVectorizer", "CountVectorizer", "TfidfTransformer", "Tokenizer",
    # encoding and imputation
    "OneHotEncoder", "OrdinalEncoder", "TargetEncoder", "SimpleImputer", "KNNImputer", "IterativeImputer",
    # dimensionality reduction and feature selection
    "PCA", "TruncatedSVD", "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV",
    "VarianceThreshold",
    # resampling (imbalanced-learn)
    "SMOTE", "ADASYN", "RandomOverSampler", "RandomUnderSampler",
}

FIT_METHODS = {"fit", "fit_transform", "fit_resample", "fit_on_texts"}
SPLIT_FUNCTIONS = {"train_test_split"}
SPLITTER_CLASSES = {"KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit", "ShuffleSplit",
                    "StratifiedShuffleSplit"}
STAT_METHODS = {"mean", "median", "std", "max", "min", "mode"}


@dataclass
class Finding:
    check: str
    severity: str  # "high", "medium" or "info"
    file: str
    line: int
    code: str
    message: str

    def to_dict(self):
        return asdict(self)


def _call_name(node):
    """Name of the function or method being called, e.g. 'fit' for x.fit()."""
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _constructed_class(node):
    """If node is a call like StandardScaler(...), return 'StandardScaler'."""
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name and name[:1].isupper():
            return name
    return None


def analyse_source(source, filename="<string>"):
    """Return a list of Findings for one file's source code."""
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        return [Finding("parse-error", "info", filename, err.lineno or 0, "",
                        "Could not parse this file, so it was not checked.")]

    lines = source.splitlines()

    def code_at(lineno):
        return lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""

    # Pass 1: remember which variable names hold which classes, e.g. scaler -> StandardScaler.
    var_class = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            cls = _constructed_class(node.value)
            if cls:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        var_class[target.id] = cls

    # Pass 2: find where the data is split, and every fit call.
    split_lines = []
    fits = []          # (line, class name, method)
    stat_fills = []    # lines like df.fillna(df.mean())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name in SPLIT_FUNCTIONS or name in SPLITTER_CLASSES:
            split_lines.append(node.lineno)
        if name in FIT_METHODS and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            cls = None
            if isinstance(owner, ast.Name):
                cls = var_class.get(owner.id)
            else:
                cls = _constructed_class(owner)  # e.g. TfidfVectorizer().fit_transform(...)
            if cls in PREPROCESSORS:
                fits.append((node.lineno, cls, name))
        if name == "fillna" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Call) and _call_name(arg) in STAT_METHODS:
                stat_fills.append(node.lineno)

    findings = []
    first_split = min(split_lines) if split_lines else None

    if first_split is None:
        if fits:
            findings.append(Finding(
                "no-split-found", "info", filename, fits[0][0], code_at(fits[0][0]),
                "Preprocessing is fitted here, but no train/test split was found in this file. "
                "If the split happens in another file, check that preprocessing is fitted on the training part only."))
        return findings

    for lineno, cls, method in sorted(fits):
        if lineno < first_split:
            findings.append(Finding(
                "fit-before-split", "high", filename, lineno, code_at(lineno),
                f"{cls}.{method}() runs before the train/test split (line {first_split}). "
                f"It learns from the test rows too, so test scores can be too optimistic. "
                f"Split first, then fit {cls} on the training data only (or use a Pipeline)."))

    for lineno in sorted(stat_fills):
        if lineno < first_split:
            findings.append(Finding(
                "stat-fill-before-split", "medium", filename, lineno, code_at(lineno),
                f"Missing values are filled with a statistic of the whole dataset before the split "
                f"(line {first_split}). Compute the statistic on the training data only."))

    return findings


def scan_path(path):
    """Scan a file or folder and return all Findings."""
    findings = []
    for file in iter_code_files(path):
        findings.extend(analyse_source(read_code(file), str(file)))
    return findings
