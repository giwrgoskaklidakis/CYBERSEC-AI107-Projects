from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from feature_extraction import build_numeric_feature_frame

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_DATASET = DATA_DIR / "dataset_large.csv"
MODEL_DIR = ROOT / "model"


def build_pipeline(model_name: str = "random_forest") -> Pipeline:
    text_features = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")
    numeric_features = FunctionTransformer(build_numeric_feature_frame, validate=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_features, "text"),
            ("numeric", numeric_features, "text"),
        ]
    )

    # ── Task 4: Model Replacement ────────────────────────────────────────
    # We compare two classifiers:
    #
    # 1. LogisticRegression (baseline)
    #    - Fast to train, highly interpretable, works well on sparse
    #      TF-IDF features. Good default choice for text classification.
    #    - Limitation: assumes a linear decision boundary, which may miss
    #      complex feature interactions (e.g., urgency language AND a
    #      suspicious domain together being more dangerous than either alone).
    #
    # 2. RandomForestClassifier (replacement)
    #    - An ensemble of decision trees that captures non-linear interactions
    #      between features automatically.
    #    - Naturally handles our hybrid feature space (TF-IDF sparse vectors
    #      combined with numeric handcrafted features) without requiring
    #      feature scaling.
    #    - More robust to noise and outliers than a single linear model.
    #    - Provides feature importances, which helps explain which signals
    #      (urgency, IP URLs, financial pressure, etc.) drive predictions.
    #    - Trade-off: slower to train and less interpretable than Logistic
    #      Regression, but better suited for catching subtle phishing patterns
    #      that involve combinations of weak signals.

    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=1200, class_weight="balanced")
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


def evaluate(pipeline, X, y, label: str) -> dict:
    """Evaluate pipeline on a given dataset split and print results."""
    preds = pipeline.predict(X)
    report = classification_report(
        y, preds,
        target_names=["legitimate", "phishing"],
        output_dict=True,
    )
    cm = confusion_matrix(y, preds)
    print(f"\n  [{label} — {len(y)} samples]")
    print(f"  Confusion Matrix: TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")
    print(classification_report(y, preds, target_names=["legitimate", "phishing"]))
    return report, cm.tolist()


def main() -> None:
    dataset_name = os.environ.get("PHISHING_DATASET", "dataset_large.csv")
    data_path = DATA_DIR / dataset_name
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    X = df[["text"]]
    y = (df["label"] == "phishing").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Dataset: {data_path}")
    print(f"Rows: {len(df)}  |  Train: {len(X_train)}  |  Test: {len(X_test)}")

    results = {}
    for model_name in ["logistic_regression", "random_forest"]:
        print(f"\n{'='*55}")
        print(f"  Model: {model_name.replace('_', ' ').title()}")
        print(f"{'='*55}")

        pipeline = build_pipeline(model_name)
        pipeline.fit(X_train, y_train)

        # Evaluate on test set
        test_report, test_cm = evaluate(pipeline, X_test, y_test, "Test set")

        # Evaluate on full dataset (to detect overfitting)
        full_report, full_cm = evaluate(pipeline, X, y, "Full dataset")

        results[model_name] = {
            "test": {"report": test_report, "confusion_matrix": test_cm},
            "full": {"report": full_report, "confusion_matrix": full_cm},
        }

    # ── Save the Random Forest pipeline as the final model ───────────────
    MODEL_DIR.mkdir(exist_ok=True)
    final_pipeline = build_pipeline("random_forest")
    final_pipeline.fit(X_train, y_train)
    joblib.dump(final_pipeline, MODEL_DIR / "phishing_pipeline.joblib")
    print(f"\nRandom Forest model saved to {MODEL_DIR / 'phishing_pipeline.joblib'}")

    # ── Save all comparison metrics to JSON ──────────────────────────────
    with open(MODEL_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": dataset_name,
            "rows": len(df),
            "results": results,
        }, f, indent=2)
    print(f"Detailed results saved to {MODEL_DIR / 'model_comparison.json'}")

    # ── Side-by-side summary ─────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  SUMMARY COMPARISON (test set)")
    print(f"{'='*55}")
    print(f"{'Metric':<25} {'Logistic Regression':>20} {'Random Forest':>14}")
    print("-" * 61)
    for metric in ["precision", "recall", "f1-score"]:
        lr = results["logistic_regression"]["test"]["report"]["phishing"][metric]
        rf = results["random_forest"]["test"]["report"]["phishing"][metric]
        print(f"{'Phishing ' + metric:<25} {lr:>20.4f} {rf:>14.4f}")
    lr_acc = results["logistic_regression"]["test"]["report"]["accuracy"]
    rf_acc = results["random_forest"]["test"]["report"]["accuracy"]
    print(f"{'Accuracy':<25} {lr_acc:>20.4f} {rf_acc:>14.4f}")

    print(f"\n{'='*55}")
    print("  SUMMARY COMPARISON (full dataset)")
    print(f"{'='*55}")
    print(f"{'Metric':<25} {'Logistic Regression':>20} {'Random Forest':>14}")
    print("-" * 61)
    for metric in ["precision", "recall", "f1-score"]:
        lr = results["logistic_regression"]["full"]["report"]["phishing"][metric]
        rf = results["random_forest"]["full"]["report"]["phishing"][metric]
        print(f"{'Phishing ' + metric:<25} {lr:>20.4f} {rf:>14.4f}")
    lr_acc = results["logistic_regression"]["full"]["report"]["accuracy"]
    rf_acc = results["random_forest"]["full"]["report"]["accuracy"]
    print(f"{'Accuracy':<25} {lr_acc:>20.4f} {rf_acc:>14.4f}")


if __name__ == "__main__":
    main()
