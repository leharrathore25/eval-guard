from evalguard.reporting import scan_reporting


def test_accuracy_only_readme_gets_warnings(tmp_path):
    (tmp_path / "README.md").write_text("Our model reaches 94% accuracy on the test set.")
    names = {w["check"] for w in scan_reporting(tmp_path)["warnings"]}
    assert names == {"only-accuracy", "no-baseline", "no-uncertainty", "no-seed"}


def test_careful_project_has_no_warnings(tmp_path):
    (tmp_path / "README.md").write_text(
        "Accuracy 0.94, recall 0.70, F1 0.77 against a majority-class baseline of 0.90. "
        "95% confidence interval from 1,000 bootstrap resamples.")
    (tmp_path / "train.py").write_text("train_test_split(X, y, random_state=42)\n")
    assert scan_reporting(tmp_path)["warnings"] == []
