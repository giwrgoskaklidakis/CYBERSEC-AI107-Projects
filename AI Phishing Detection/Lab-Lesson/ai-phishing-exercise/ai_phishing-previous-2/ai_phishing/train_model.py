from __future__ import annotations

"""
train_model.py — Task 3: Model Retraining and Evaluation
=========================================================
Trains TWO versions of the pipeline on the same dataset split:

  1. Baseline  — LogisticRegression + TF-IDF + original 15 numeric features
  2. Enhanced  — LogisticRegression + TF-IDF + all 21 numeric features

Both models are evaluated on the same held-out test set so the comparison
is fair (identical random seed and stratified split).

The enhanced model is saved as the active model used by app.py.
A side-by-side metrics report is written to model/comparison_report.json.
"""

import json
import os
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Enhanced feature builder (21 features) — from our updated feature_extraction.py
from feature_extraction import build_numeric_feature_frame

ROOT      = Path(__file__).resolve().parent
DATA_DIR  = ROOT / "data"
MODEL_DIR = ROOT / "model"

# ── Baseline feature builder (original 15 features only) ─────────────────────
# Reproduced inline so we can train a true baseline without touching
# feature_extraction.py. This mirrors exactly what the original code did.
_BASELINE_URGENCY   = [r"\burgent\b", r"\bimmediately\b", r"\basap\b", r"\baction required\b",
                        r"\bfinal warning\b", r"\bwithin \d+ hours?\b", r"\bnow\b", r"\btoday\b"]
_BASELINE_SENSITIVE = [r"\bpassword\b", r"\bcredentials\b", r"\bcredit card\b",
                        r"\bbank(ing)? information\b", r"\bssn\b", r"\blogin details\b",
                        r"\bverification code\b", r"\baccount number\b"]
_BASELINE_ACTION    = [r"\bclick here\b", r"\bverify\b", r"\bconfirm\b", r"\breset\b",
                        r"\blog in\b", r"\bsign in\b", r"\bupdate\b", r"\bunlock\b", r"\benroll\b"]
_BASELINE_THREAT    = [r"\bsuspended\b", r"\blocked\b", r"\bdeactivated\b", r"\bterminated\b",
                        r"\bdisabled\b", r"\block(ed|out)\b", r"\bunauthorized\b", r"\bcompromised\b"]
_BASELINE_GREETING  = [r"\bdear customer\b", r"\bdear user\b", r"\bdear valued customer\b",
                        r"\bhello\b", r"\battention\b"]
_BASELINE_EMOTIONAL = [r"\bprotect your information\b", r"\bfor your safety\b",
                        r"\bsecurity alert\b", r"\brisk\b", r"\bthreat\b", r"\bfraud\b",
                        r"\bunauthorized\b"]
_URL_RE   = re.compile(r"https?://[^\s'\">)]+|www\.[^\s'\">)]+", re.I)
_IP_RE    = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|\b)", re.I)
_SUSP_RE  = re.compile(
    r"(?:paypa1|micr0soft|secure-|verify-|account-|billing-|auth-update|transaction-review)", re.I)
_SHORTS   = ["bit.ly", "tinyurl.com", "t.co", "rb.gy"]


def _cnt(text: str, patterns: list[str]) -> float:
    return float(sum(1 for p in patterns if re.search(p, text, re.I)))


def _baseline_row(text: str) -> dict:
    low   = text.lower()
    words = re.findall(r"\b\w+\b", low)
    urls  = _URL_RE.findall(text)
    return {
        "char_count":              float(len(text)),
        "word_count":              float(len(words)),
        "url_count":               float(len(urls)),
        "ip_url_count":            float(sum(1 for u in urls if _IP_RE.search(u))),
        "suspicious_domain_count": float(sum(1 for u in urls if _SUSP_RE.search(u))),
        "url_shortener_count":     float(sum(1 for u in urls if any(s in u for s in _SHORTS))),
        "urgency_count":           _cnt(low, _BASELINE_URGENCY),
        "sensitive_count":         _cnt(low, _BASELINE_SENSITIVE),
        "action_count":            _cnt(low, _BASELINE_ACTION),
        "threat_count":            _cnt(low, _BASELINE_THREAT),
        "generic_greeting_count":  _cnt(low, _BASELINE_GREETING),
        "emotional_tone_count":    _cnt(low, _BASELINE_EMOTIONAL),
        "exclamation_count":       float(text.count("!")),
        "uppercase_ratio":         round(sum(1 for c in text if c.isupper()) / max(len(text), 1), 5),
        "header_anomaly_count":    0.0,
    }


def _build_baseline_frame(series) -> pd.DataFrame:
    return pd.DataFrame([_baseline_row(str(t)) for t in series])


# ── Pipeline factory ──────────────────────────────────────────────────────────

def _make_pipeline(numeric_fn) -> Pipeline:
    """Identical structure for both models — only the numeric features differ."""
    preprocessor = ColumnTransformer([
        ("text",    TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"), "text"),
        ("numeric", FunctionTransformer(numeric_fn, validate=False), "text"),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   LogisticRegression(max_iter=1200, class_weight="balanced")),
    ])


# ── Evaluation helper ─────────────────────────────────────────────────────────

def _train_and_evaluate(pipeline, X_train, X_test, y_train, y_test, label: str) -> dict:
    pipeline.fit(X_train, y_train)
    preds  = pipeline.predict(X_test)
    report = classification_report(
        y_test, preds, target_names=["legitimate", "phishing"], output_dict=True
    )
    cm = confusion_matrix(y_test, preds).tolist()

    print(f"\n{'='*58}")
    print(f"  {label}")
    print(f"{'='*58}")
    print(classification_report(y_test, preds, target_names=["legitimate", "phishing"]))
    print(f"Confusion matrix:")
    print(f"                  Predicted LEG  Predicted PHI")
    print(f"  Actual LEG         {cm[0][0]:>4}           {cm[0][1]:>4}    (FP={cm[0][1]})")
    print(f"  Actual PHI         {cm[1][0]:>4}           {cm[1][1]:>4}    (FN={cm[1][0]})")
    return {"report": report, "confusion_matrix": cm}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    dataset_name = os.environ.get("PHISHING_DATASET", "dataset_homework.csv")
    data_path    = DATA_DIR / dataset_name
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    X  = df[["text"]]
    y  = (df["label"] == "phishing").astype(int)

    # Same split for both → fair head-to-head comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nDataset : {data_path.name}  ({len(df)} rows total)")
    print(f"Train   : {len(X_train)} samples   |   Test: {len(X_test)} samples")

    # 1. Baseline (original 15 features)
    baseline_pipeline = _make_pipeline(_build_baseline_frame)
    baseline_results  = _train_and_evaluate(
        baseline_pipeline, X_train, X_test, y_train, y_test,
        "BASELINE — LogisticRegression + 15 features"
    )

    # 2. Enhanced (21 features)
    enhanced_pipeline = _make_pipeline(build_numeric_feature_frame)
    enhanced_results  = _train_and_evaluate(
        enhanced_pipeline, X_train, X_test, y_train, y_test,
        "ENHANCED — LogisticRegression + 21 features"
    )

    # Delta summary
    print(f"\n{'='*58}")
    print("  DELTA SUMMARY  (Enhanced − Baseline)")
    print(f"{'='*58}")
    print(f"  {'Class':<12} {'Metric':<12} {'Baseline':>9} {'Enhanced':>9} {'Delta':>9}")
    print(f"  {'-'*54}")
    for cls in ["legitimate", "phishing"]:
        for metric in ["precision", "recall", "f1-score"]:
            b = baseline_results["report"][cls][metric]
            e = enhanced_results["report"][cls][metric]
            d = e - b
            print(f"  {cls:<12} {metric:<12} {b:>9.4f} {e:>9.4f} {d:>+9.4f}")

    # Save enhanced model as the active model
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(enhanced_pipeline, MODEL_DIR / "phishing_pipeline.joblib")
    print(f"\n✓ Enhanced model saved → {MODEL_DIR / 'phishing_pipeline.joblib'}")

    # Write full comparison report
    report_path = MODEL_DIR / "comparison_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset":    dataset_name,
            "rows":       len(df),
            "train_size": len(X_train),
            "test_size":  len(X_test),
            "baseline":   baseline_results,
            "enhanced":   enhanced_results,
        }, f, indent=2)
    print(f"✓ Comparison report   → {report_path}")

    # Overwrite metrics.json (used by app.py) with enhanced metrics
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": dataset_name,
            "rows":    len(df),
            "report":  enhanced_results["report"],
        }, f, indent=2)
    print(f"✓ metrics.json updated → {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
