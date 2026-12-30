from pathlib import Path

from evalguard.leakage import analyse_source, scan_path

FIX = Path(__file__).parent / "fixtures"


def checks(findings):
    return sorted(f.check for f in findings)


def test_tfidf_fitted_before_split_is_flagged():
    findings = scan_path(FIX / "leaky_tfidf.py")
    assert checks(findings) == ["fit-before-split", "stat-fill-before-split"]
    fit = [f for f in findings if f.check == "fit-before-split"][0]
    assert fit.line == 10 and "TfidfVectorizer" in fit.message


def test_fit_after_split_is_clean():
    assert scan_path(FIX / "clean_pipeline.py") == []


def test_notebook_cells_are_read_in_order():
    findings = scan_path(FIX / "leaky_scaler.ipynb")
    assert checks(findings) == ["fit-before-split"]
    assert "StandardScaler" in findings[0].message


def test_inline_constructor_is_flagged():
    src = ("from sklearn.preprocessing import MinMaxScaler\n"
           "X = MinMaxScaler().fit_transform(X)\n"
           "X_tr, X_te = train_test_split(X)\n")
    assert checks(analyse_source(src)) == ["fit-before-split"]


def test_model_fit_before_split_is_not_flagged():
    src = ("from sklearn.linear_model import LogisticRegression\n"
           "m = LogisticRegression()\n"
           "m.fit(X, y)\n"
           "X_tr, X_te = train_test_split(X)\n")
    assert analyse_source(src) == []


def test_no_split_gives_info_only():
    src = "s = StandardScaler()\nX = s.fit_transform(X)\n"
    findings = analyse_source(src)
    assert [(f.check, f.severity) for f in findings] == [("no-split-found", "info")]


def test_syntax_error_does_not_crash():
    assert checks(analyse_source("def broken(:\n")) == ["parse-error"]


def test_notebook_with_bare_pip_line_still_parses(tmp_path):
    import json
    nb = {"cells": [
        {"cell_type": "code", "source": ["pip install opendatasets\n", "import pandas as pd\n"]},
        {"cell_type": "code", "source": ["s = StandardScaler()\n", "X = s.fit_transform(X)\n"]},
        {"cell_type": "code", "source": ["a, b = train_test_split(X)\n"]},
    ]}
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(nb))
    assert checks(scan_path(path)) == ["fit-before-split"]
