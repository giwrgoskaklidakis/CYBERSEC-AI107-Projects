from __future__ import annotations

# ---------------------------------------------------------------------------
# compare_models.py  — Task 3: Before vs After comparison
#
# Run this AFTER you have trained both the baseline and the enhanced model:
#
#   Step 1 — train baseline (with original feature_extraction.py):
#     python train_model.py --label baseline
#
#   Step 2 — replace feature_extraction.py with the enhanced version,
#             then retrain:
#     python train_model.py --label enhanced
#
#   Step 3 — compare:
#     python compare_models.py
#
# The script reads model/metrics_baseline.json and model/metrics_enhanced.json
# and prints a side-by-side table.
# ---------------------------------------------------------------------------

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"


def load(label: str) -> dict:
    path = MODEL_DIR / f"metrics_{label}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing: {path}\n"
            f"Run: python train_model.py --label {label}"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def delta(new: float, old: float) -> str:
    """Return a coloured +/- delta string."""
    d = new - old
    if abs(d) < 0.0001:
        return "  (=)"
    sign = "+" if d > 0 else ""
    return f"  ({sign}{d:+.4f})"


def main() -> None:
    baseline = load("baseline")
    enhanced = load("enhanced")

    b = baseline["report"]
    e = enhanced["report"]

    print("\n" + "="*70)
    print("  MODEL COMPARISON  —  Baseline  vs  Enhanced (new features)")
    print("="*70)
    print(
        f"  {'Metric':<30} {'Baseline':>10} {'Enhanced':>10} {'Change':>14}"
    )
    print("  " + "-"*66)

    metrics = [
        ("Legitimate  — precision",  "legitimate", "precision"),
        ("Legitimate  — recall",     "legitimate", "recall"),
        ("Legitimate  — F1",         "legitimate", "f1-score"),
        ("Phishing    — precision",  "phishing",   "precision"),
        ("Phishing    — recall",     "phishing",   "recall"),
        ("Phishing    — F1",         "phishing",   "f1-score"),
    ]

    for label, cls, metric in metrics:
        bv = b[cls][metric]
        ev = e[cls][metric]
        print(
            f"  {label:<30} {bv:>10.4f} {ev:>10.4f} {delta(ev, bv):>14}"
        )

    print("  " + "-"*66)
    print(
        f"  {'Overall Accuracy':<30} {b['accuracy']:>10.4f} "
        f"{e['accuracy']:>10.4f} {delta(e['accuracy'], b['accuracy']):>14}"
    )
    print("="*70)

    # Confusion matrices if available
    for run_label, run_data in [("Baseline", baseline), ("Enhanced", enhanced)]:
        if "confusion_matrix" in run_data:
            cm = run_data["confusion_matrix"]
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            print(f"\n  Confusion matrix — {run_label}")
            print(f"    True Negatives  (legit  → legit)   : {tn}")
            print(f"    False Positives (legit  → phishing) : {fp}  ← false alarms")
            print(f"    False Negatives (phish  → legit)    : {fn}  ← missed attacks")
            print(f"    True Positives  (phish  → phishing) : {tp}")

    print("\n  Interpretation guide:")
    print("  · Recall for phishing = proportion of real attacks caught.")
    print("    Higher is better — a missed attack is dangerous.")
    print("  · Precision for legitimate = how often 'legit' is actually legit.")
    print("    Lower means more innocent emails flagged (false positives).")
    print("  · A good enhancement raises recall without hurting precision.\n")


if __name__ == "__main__":
    main()
