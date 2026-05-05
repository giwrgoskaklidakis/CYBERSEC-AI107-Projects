from __future__ import annotations

# ---------------------------------------------------------------------------
# train_model.py  — Task 3: Model Retraining and Evaluation
#
# Usage:
#   # Train baseline (before new features):
#   python train_model.py
#
#   # Train enhanced (after new features in feature_extraction.py):
#   python train_model.py --label enhanced
#
#   # Use a specific dataset:
#   $env:PHISHING_DATASET = "dataset_homework.csv"   (Windows PowerShell)
#   export PHISHING_DATASET=dataset_homework.csv       (Linux/Mac)
#   python train_model.py
# ---------------------------------------------------------------------------

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from feature_extraction import build_numeric_feature_frame

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"


def build_pipeline() -> Pipeline:
    """
    Build the hybrid ML pipeline.

    Two branches are combined:
      - TF-IDF (1-gram and 2-gram) on the raw text column
      - Handcrafted numeric features from feature_extraction.py

    WHY RANDOM FOREST (Task 4):
      Handles non-linear relationships between features, produces feature
      importance scores, and works well with mixed sparse and dense inputs.
    """
    text_features = TfidfVectorizer(
        ngram_range=(1, 2),   # captures single words AND two-word phrases
        min_df=2,             # ignores terms that appear in fewer than 2 docs
        stop_words="english", # removes common words (the, a, is...)
    )
    numeric_features = FunctionTransformer(
        build_numeric_feature_frame, validate=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text",    text_features,    "text"),
            ("numeric", numeric_features, "text"),
        ]
    )
    model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   model),
    ])


def print_comparison_table(report: dict, label: str) -> None:
    """Print a readable metrics table to the terminal."""
    print(f"\n{'='*55}")
    print(f"  Results — {label}")
    print(f"{'='*55}")
    print(f"  {'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'-'*45}")
    for cls in ["legitimate", "phishing"]:
        r = report[cls]
        print(
            f"  {cls:<15} "
            f"{r['precision']:>10.4f} "
            f"{r['recall']:>10.4f} "
            f"{r['f1-score']:>10.4f}"
        )
    print(f"  {'-'*45}")
    acc = report["accuracy"]
    print(f"  {'Accuracy':<15} {acc:>10.4f}")
    print(f"{'='*55}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the phishing detection model.")
    parser.add_argument(
        "--label",
        default="baseline",
        help="Tag for this run: 'baseline' or 'enhanced' (default: baseline)",
    )
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # 1. Load dataset
    # -------------------------------------------------------------------------
    dataset_name = os.environ.get("PHISHING_DATASET", "dataset_large.csv")
    data_path = DATA_DIR / dataset_name
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    X = df[["text"]]
    y = (df["label"] == "phishing").astype(int)

    print(f"\nDataset : {data_path}")
    print(f"Rows    : {len(df)}  "
          f"(phishing: {y.sum()}, legitimate: {(y==0).sum()})")

    # -------------------------------------------------------------------------
    # 2. Train / test split  (80 % train, 20 % test, same seed for fair compare)
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # -------------------------------------------------------------------------
    # 3. Build and fit pipeline
    # -------------------------------------------------------------------------
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # -------------------------------------------------------------------------
    # 4. Evaluate on held-out test set
    # -------------------------------------------------------------------------
    preds = pipeline.predict(X_test)
    report = classification_report(
        y_test, preds,
        target_names=["legitimate", "phishing"],
        output_dict=True,
    )
    cm = confusion_matrix(y_test, preds)

    print_comparison_table(report, args.label)

    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    
    # -------------------------------------------------------------------------
    # --- Feature importance (Random Forest only) ---
    # Extract feature names from both branches of the pipeline, combine them in order, then zip with importance scores.
    # -------------------------------------------------------------------------
    # --- Feature importance (Random Forest only) ---
    if hasattr(pipeline.named_steps["classifier"], "feature_importances_"):
        tfidf_names = list(
            pipeline.named_steps["preprocessor"]
            .named_transformers_["text"]
            .get_feature_names_out()
        )
        numeric_names = list(
            build_numeric_feature_frame(pd.Series(["test"])).columns
        )
        all_names = tfidf_names + numeric_names
        importances = pipeline.named_steps["classifier"].feature_importances_

        importance_df = pd.DataFrame({
            "feature":    all_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        print("\nTop 20 most important features:")
        print(importance_df.head(20).to_string(index=False))

        imp_path = MODEL_DIR / f"feature_importance_{args.label}.csv"
        importance_df.to_csv(imp_path, index=False)
        print(f"Feature importances saved → {imp_path}")
    else:
        print("\nFeature importance not available for this classifier.")


    # -------------------------------------------------------------------------
    # --- 5. Save model and metrics ---
    # The model is always saved as phishing_pipeline.joblib (app.py loads it).
    # Metrics are saved under a label-specific filename for comparison.
    # -------------------------------------------------------------------------
    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(pipeline, MODEL_DIR / "phishing_pipeline.joblib")
    joblib.dump(pipeline, MODEL_DIR / f"phishing_pipeline_{args.label}.joblib")
    print(f"\nModel saved → {MODEL_DIR / 'phishing_pipeline.joblib'}")

    metrics_path = MODEL_DIR / f"metrics_{args.label}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label":   args.label,
                "dataset": dataset_name,
                "rows":    len(df),
                "confusion_matrix": cm.tolist(),
                "report":  report,
            },
            f,
            indent=2,
        )
    print(f"Metrics saved → {metrics_path}")

    # Also keep the original metrics.json so app.py and evaluate_model.py
    # continue to work without modification.
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"dataset": dataset_name, "rows": len(df), "report": report},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
