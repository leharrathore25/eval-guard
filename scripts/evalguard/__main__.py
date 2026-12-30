"""Command line entry point: python3 -m evalguard <command> ...

Commands
  audit PATH                 leakage + reporting checks on a file or folder
  leakage PATH               only the leakage check
  metrics CSV [--true COL] [--pred COL]
                             metric check from a CSV of true and predicted labels
Add --json to any command for machine-readable output.
"""

import argparse
import json
import sys

from . import __version__
from .leakage import scan_path
from .metrics import evaluate, load_labels
from .reporting import scan_reporting

ICON = {"high": "[HIGH]", "medium": "[MEDIUM]", "info": "[INFO]"}


def _print_leakage(findings):
    print("## Leakage check\n")
    if not findings:
        print("No preprocessing fitted before the train/test split was found.\n")
        return
    for f in findings:
        print(f"- {ICON[f.severity]} {f.file}:{f.line} ({f.check})")
        if f.code:
            print(f"    `{f.code}`")
        print(f"    {f.message}")
    print()


def _print_reporting(result):
    print("## Reporting check\n")
    print(f"Scanned {result['files_scanned']} file(s).")
    for key, files in result["found"].items():
        print(f"- {key.replace('_', ' ')}: {'found' if files else 'not found'}")
    print()
    for w in result["warnings"]:
        print(f"- {ICON[w['severity']]} {w['check']}: {w['message']}")
    if not result["warnings"]:
        print("No reporting gaps found.")
    print()


def _print_metrics(r):
    print("## Metrics check\n")
    print(f"Test rows: {r['n']}   Class counts: {r['class_counts']}")
    lo, hi = r["accuracy_ci95"]
    print(f"Accuracy: {r['accuracy']:.1%} (95% CI {lo:.1%} to {hi:.1%})")
    print(f"Always predicting '{r['majority_class']}' would score: {r['majority_baseline']:.1%}")
    print(f"Balanced accuracy: {r['balanced_accuracy']:.1%}   Macro F1: {r['macro_f1']:.3f}\n")
    print("| class | precision | recall | f1 | support |")
    print("|---|---|---|---|---|")
    for cls, s in r["per_class"].items():
        print(f"| {cls} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['support']} |")
    lo, hi = r["minority_recall_ci95"]
    print(f"\nRecall on the rarest class '{r['minority_class']}': 95% CI {lo:.1%} to {hi:.1%}\n")
    for w in r["warnings"]:
        print(f"- {ICON[w['severity']]} {w['check']}: {w['message']}")
    if not r["warnings"]:
        print("No metric warnings.")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evalguard", description="Check ML evaluation for common mistakes.")
    parser.add_argument("--version", action="version", version=f"eval-guard {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "leakage"):
        p = sub.add_parser(name)
        p.add_argument("path")
        p.add_argument("--json", action="store_true")
    m = sub.add_parser("metrics")
    m.add_argument("csv")
    m.add_argument("--true", default="y_true", dest="true_col")
    m.add_argument("--pred", default="y_pred", dest="pred_col")
    m.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "metrics":
        try:
            y_true, y_pred = load_labels(args.csv, args.true_col, args.pred_col)
            result = evaluate(y_true, y_pred)
        except (OSError, ValueError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2)) if args.json else _print_metrics(result)
        return 0

    findings = scan_path(args.path)
    reporting = scan_reporting(args.path) if args.command == "audit" else None
    if args.json:
        out = {"leakage": [f.to_dict() for f in findings]}
        if reporting is not None:
            out["reporting"] = reporting
        print(json.dumps(out, indent=2))
        return 0
    print(f"# eval-guard report for {args.path}\n")
    _print_leakage(findings)
    if reporting is not None:
        _print_reporting(reporting)
    print("These are heuristic checks that read the code without running it. Confirm each finding by reading the line.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
