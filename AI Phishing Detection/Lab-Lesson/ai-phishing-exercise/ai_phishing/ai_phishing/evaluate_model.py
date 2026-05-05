from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from feature_extraction import build_numeric_feature_frame

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset_homework.csv"


def build_pipeline(model_name: str) -> Pipeline:
    text_features = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")
    numeric_features = FunctionTransformer(build_numeric_feature_frame, validate=False)
    preprocessor = ColumnTransformer(transformers=[
        ("text", text_features, "text"),
        ("numeric", numeric_features, "text"),
    ])
    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=1200, class_weight="balanced")
    else:
        model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def print_errors(out: pd.DataFrame, model_name: str) -> None:
    false_positives = out[
        (out["true_label"] == "legitimate") &
        (out["predicted_label"] == "phishing")
    ]
    false_negatives = out[
        (out["true_label"] == "phishing") &
        (out["predicted_label"] == "legitimate")
    ]

    print(f"\n{'='*60}")
    print(f"  ERROR ANALYSIS — {model_name}")
    print(f"{'='*60}")

    print(f"\n  FALSE POSITIVES: {len(false_positives)}")
    print("  (Legitimate emails incorrectly flagged as phishing)")
    print(f"  {'-'*56}")
    if false_positives.empty:
        print("  None found.")
    else:
        for i, row in false_positives.iterrows():
            print(f"\n  [FP #{i}] Probability: {row['phishing_probability']}")
            print(f"  Text: {row['text'][:300]}")
            print(f"  >> Why flagged: likely contains action/verification words")
            print(f"     that appear in phishing training data out of context.")

    print(f"\n  FALSE NEGATIVES: {len(false_negatives)}")
    print("  (Phishing emails missed by the model)")
    print(f"  {'-'*56}")
    if false_negatives.empty:
        print("  None found.")
    else:
        for i, row in false_negatives.iterrows():
            print(f"\n  [FN #{i}] Probability: {row['phishing_probability']}")
            print(f"  Text: {row['text'][:300]}")
            print(f"  >> Why missed: likely uses polite/neutral tone without")
            print(f"     classic urgency keywords, relying on a suspicious URL")
            print(f"     or subtle pressure that the linear model underweighted.")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[["text"]]
    y = (df["label"] == "phishing").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"{'='*60}")
    print(f"  TASK 5 — ERROR ANALYSIS")
    print(f"  Dataset: {DATA_PATH.name}  |  Total: {len(df)}")
    print(f"{'='*60}")

    all_results = {}

    for model_name, label in [
        ("logistic_regression", "Logistic Regression"),
        ("random_forest", "Random Forest"),
    ]:
        pipeline = build_pipeline(model_name)
        pipeline.fit(X_train, y_train)

        # Evaluate on full dataset to surface all errors
        preds = pipeline.predict(X)
        probs = pipeline.predict_proba(X)[:, 1]

        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()

        print(f"\n{'='*60}")
        print(f"  Model: {label} — Full dataset ({len(df)} samples)")
        print(f"{'='*60}")
        print(f"  Confusion Matrix: TN={tn}  FP={fp}  FN={fn}  TP={tp}")
        print(f"  Accuracy: {round(accuracy_score(y, preds), 4)}")
        print()
        print(classification_report(y, preds, target_names=["legitimate", "phishing"]))

        out = pd.DataFrame({
            "text": df["text"],
            "true_label": df["label"],
            "predicted_label": ["phishing" if p == 1 else "legitimate" for p in preds],
            "phishing_probability": probs.round(4),
        })

        print_errors(out, label)
        all_results[model_name] = out

    # ── Save Logistic Regression predictions (has the errors) ─────────────
    out_path = ROOT / "logs" / "evaluation_predictions.csv"
    out_path.parent.mkdir(exist_ok=True)
    all_results["logistic_regression"].to_csv(out_path, index=False)
    print(f"\nDetailed predictions (Logistic Regression) saved to {out_path}")


if __name__ == "__main__":
    main()
