from pathlib import Path

import pytest

from evalguard.metrics import evaluate, load_labels

FIX = Path(__file__).parent / "fixtures"


def test_accuracy_hides_minority_misses():
    y_true, y_pred = load_labels(FIX / "imbalanced_predictions.csv")
    r = evaluate(y_true, y_pred, n_resamples=200)
    assert r["accuracy"] == pytest.approx(0.95)
    assert r["majority_baseline"] == pytest.approx(0.90)
    assert r["per_class"]["1"]["recall"] == pytest.approx(0.70)
    names = {w["check"] for w in r["warnings"]}
    assert {"imbalanced", "accuracy-hides-misses"} <= names
    lo, hi = r["accuracy_ci95"]
    assert lo <= r["accuracy"] <= hi


def test_balanced_good_model_has_no_warnings():
    y_true = ["a", "b"] * 300
    y_pred = list(y_true)
    y_pred[0] = "b"
    r = evaluate(y_true, y_pred, n_resamples=200)
    assert r["warnings"] == []


def test_model_no_better_than_majority_is_flagged():
    y_true = ["0"] * 900 + ["1"] * 100
    y_pred = ["0"] * 1000
    names = {w["check"] for w in evaluate(y_true, y_pred, n_resamples=200)["warnings"]}
    assert "near-baseline" in names


def test_missing_column_message(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("label,pred\n1,1\n")
    with pytest.raises(ValueError, match="missing column"):
        load_labels(f)
