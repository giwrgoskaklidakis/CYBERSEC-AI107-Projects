from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from feature_extraction import (
    compute_handcrafted_features,
    extract_content,
    get_header_anomalies,
    log_result,
    phishing_cues,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
MODEL_PATH = BASE_DIR / "model" / "phishing_pipeline.joblib"
LOG_PATH = BASE_DIR / "logs" / "analysis_log.csv"
ALLOWED_EXTENSIONS = {"html", "docx", "eml"}

app = Flask(__name__)
UPLOAD_FOLDER.mkdir(exist_ok=True)

pipeline = joblib.load(MODEL_PATH)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Optional Advanced Task: Adaptive Risk Scoring ────────────────────────
#
# Rationale: A static weighting scheme (e.g. always 68% ML + 32% heuristic)
# treats every file type identically. In practice, different file types carry
# different risk signals:
#
#   .eml  — Email headers are available and highly informative. A mismatched
#            Reply-To or a free-email-provider From address are strong phishing
#            indicators that deserve extra weight. The ML model is slightly
#            down-weighted because email body text is often short and noisy.
#
#   .html — HTML files are most likely web-based phishing lures. URL signals
#            (suspicious domains, IP-based URLs, shorteners) are the strongest
#            indicators and receive a higher heuristic weight. The ML model
#            weight is also increased since HTML content is rich in TF-IDF
#            features.
#
#   .docx — Word documents rarely carry URL or header signals. Text and
#            language patterns (urgency, financial pressure, reward bait) are
#            the primary signals. The heuristic weight is increased to give
#            the language-pattern layer more influence.
#
# The adaptive weights are chosen so that ml_weight + heuristic_weight = 1.0
# in all cases, keeping the combined score in [0, 1].

ADAPTIVE_WEIGHTS = {
    "eml":  {"ml": 0.60, "heuristic": 0.40, "header_bonus": 0.12, "url_bonus": 0.00},
    "html": {"ml": 0.72, "heuristic": 0.28, "header_bonus": 0.00, "url_bonus": 0.05},
    "docx": {"ml": 0.65, "heuristic": 0.35, "header_bonus": 0.00, "url_bonus": 0.00},
}
DEFAULT_WEIGHTS = {"ml": 0.68, "heuristic": 0.32, "header_bonus": 0.00, "url_bonus": 0.00}


def calculate_risk(
    model_probability: float,
    cues: list[str],
    header_anomalies: list[str],
    feature_map: dict[str, float],
    file_ext: str = "",
) -> tuple[float, dict]:
    """
    Compute an adaptive combined risk score and return a breakdown dict
    that explains how each component contributed.

    Returns:
        risk_score  — float in [0, 1]
        breakdown   — dict with per-component contributions for UI display
    """
    w = ADAPTIVE_WEIGHTS.get(file_ext.lstrip(".").lower(), DEFAULT_WEIGHTS)

    # Base heuristic components (shared across all file types)
    cue_contrib          = len(cues) * 0.07
    header_contrib       = len(header_anomalies) * (0.09 + w["header_bonus"])
    susp_domain_contrib  = feature_map.get("suspicious_domain_count", 0) * 0.12
    ip_url_contrib       = feature_map.get("ip_url_count", 0) * (0.15 + w["url_bonus"])
    urgency_contrib      = feature_map.get("urgency_count", 0) * 0.04
    sensitive_contrib    = feature_map.get("sensitive_count", 0) * 0.05
    shortener_contrib    = feature_map.get("url_shortener_count", 0) * 0.08
    financial_contrib    = feature_map.get("financial_pressure_count", 0) * 0.06
    deadline_contrib     = feature_map.get("deadline_pressure_count", 0) * 0.05
    reward_contrib       = feature_map.get("reward_bait_count", 0) * 0.06

    heuristic_score = min(1.0,
        cue_contrib + header_contrib + susp_domain_contrib + ip_url_contrib
        + urgency_contrib + sensitive_contrib + shortener_contrib
        + financial_contrib + deadline_contrib + reward_contrib
    )

    ml_component        = w["ml"] * float(model_probability)
    heuristic_component = w["heuristic"] * heuristic_score
    risk_score          = round(min(1.0, ml_component + heuristic_component), 4)

    breakdown = {
        "file_type":            file_ext.lstrip(".").upper() or "UNKNOWN",
        "ml_weight":            round(w["ml"], 2),
        "heuristic_weight":     round(w["heuristic"], 2),
        "ml_component":         round(ml_component, 4),
        "heuristic_component":  round(heuristic_component, 4),
        "top_contributors": {
            "Triggered cues":           round(cue_contrib, 4),
            "Header anomalies":         round(header_contrib, 4),
            "Suspicious domain":        round(susp_domain_contrib, 4),
            "IP-based URL":             round(ip_url_contrib, 4),
            "Urgency language":         round(urgency_contrib, 4),
            "Sensitive words":          round(sensitive_contrib, 4),
            "URL shortener":            round(shortener_contrib, 4),
            "Financial pressure":       round(financial_contrib, 4),
            "Deadline pressure":        round(deadline_contrib, 4),
            "Reward bait":              round(reward_contrib, 4),
        },
    }
    return risk_score, breakdown


def label_from_risk(risk: float) -> str:
    if risk >= 0.72:
        return "Likely phishing"
    if risk >= 0.45:
        return "Suspicious / needs review"
    return "Likely legitimate"


def risk_band(risk: float) -> str:
    if risk >= 0.72:
        return "high"
    if risk >= 0.45:
        return "medium"
    return "low"


def risk_explanation(risk: float, result: str) -> dict:
    if risk >= 0.72:
        return {
            "summary": (
                "This message shows multiple strong indicators of a phishing attempt. "
                "The ML model assigned a high phishing probability, and the rule-based "
                "layer detected several suspicious patterns such as urgency language, "
                "suspicious domains, or header anomalies."
            ),
            "action": (
                "Do NOT click any links or download attachments. "
                "Do NOT enter any credentials or personal information. "
                "Report this message to your IT or security team immediately."
            ),
            "action_class": "action-danger",
        }
    elif risk >= 0.45:
        return {
            "summary": (
                "This message contains some characteristics associated with phishing, "
                "but the evidence is not conclusive. It may be a legitimate email that "
                "uses formal or action-oriented language, or it could be a carefully "
                "crafted phishing attempt that avoids obvious red flags."
            ),
            "action": (
                "Treat this message with caution. Verify the sender's identity through "
                "a separate channel before clicking links or providing information. "
                "Contact your IT team if you are unsure."
            ),
            "action_class": "action-warn",
        }
    else:
        return {
            "summary": (
                "This message shows no significant phishing indicators. "
                "The ML model assigned a low phishing probability and the rule-based "
                "layer detected no suspicious patterns."
            ),
            "action": (
                "This message appears safe. However, always exercise caution: "
                "no automated system is perfect. If something feels off, verify "
                "the sender before acting."
            ),
            "action_class": "action-safe",
        }


def group_features(feature_map: dict[str, float]) -> dict[str, dict[str, float]]:
    url_keys = {"url_count", "ip_url_count", "suspicious_domain_count",
                "url_shortener_count", "url_to_text_ratio"}
    text_keys = {"urgency_count", "sensitive_count", "action_count", "threat_count",
                 "generic_greeting_count", "emotional_tone_count", "exclamation_count",
                 "uppercase_ratio", "financial_pressure_count", "deadline_pressure_count",
                 "reward_bait_count"}
    header_keys = {"header_anomaly_count"}
    meta_keys = {"char_count", "word_count"}

    groups = {
        "URL Signals": {},
        "Text & Language Signals": {},
        "Header Signals": {},
        "Message Metadata": {},
    }
    for k, v in feature_map.items():
        if k in url_keys:
            groups["URL Signals"][k] = v
        elif k in text_keys:
            groups["Text & Language Signals"][k] = v
        elif k in header_keys:
            groups["Header Signals"][k] = v
        else:
            groups["Message Metadata"][k] = v
    return groups


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "result": None,
        "risk_score": None,
        "model_probability": None,
        "cues": None,
        "header_anomalies": None,
        "features": None,
        "grouped_features": None,
        "filename": None,
        "risk_percent": None,
        "risk_band": None,
        "explanation": None,
        "scoring_breakdown": None,
    }
    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename:
            context["result"] = "No file was selected."
            return render_template("upload.html", **context)
        if not allowed_file(file.filename):
            context["result"] = "Unsupported file type. Use .html, .docx, or .eml"
            return render_template("upload.html", **context)

        filename = secure_filename(file.filename)
        file_ext = Path(filename).suffix  # e.g. ".eml"
        path = UPLOAD_FOLDER / filename
        file.save(path)

        parsed = extract_content(str(path))
        text = parsed["text"]
        urls = parsed["urls"]
        headers = parsed["headers"]

        model_probability = float(pipeline.predict_proba(pd.DataFrame({"text": [text]}))[0][1])
        feature_map = compute_handcrafted_features(text, urls, headers)
        cues = phishing_cues(text, urls, headers)
        header_anomalies = get_header_anomalies(headers)

        # ── Adaptive risk scoring ─────────────────────────────────────────
        risk_score, scoring_breakdown = calculate_risk(
            model_probability, cues, header_anomalies, feature_map, file_ext
        )
        result = label_from_risk(risk_score)

        log_result(
            str(LOG_PATH),
            {
                "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "filename": filename,
                "prediction": result,
                "risk_score": risk_score,
                "model_probability": round(model_probability, 4),
                "cue_count": len(cues),
                "header_anomaly_count": len(header_anomalies),
                "triggered_cues": "; ".join(cues),
            },
        )

        context.update(
            {
                "filename": filename,
                "result": result,
                "risk_score": risk_score,
                "risk_percent": int(round(risk_score * 100)),
                "risk_band": risk_band(risk_score),
                "model_probability": round(model_probability, 4),
                "cues": cues or ["No obvious phishing cues detected"],
                "header_anomalies": header_anomalies or ["No header anomalies detected"],
                "features": feature_map,
                "grouped_features": group_features(feature_map),
                "explanation": risk_explanation(risk_score, result),
                "scoring_breakdown": scoring_breakdown,
            }
        )
    return render_template("upload.html", **context)


if __name__ == "__main__":
    app.run(debug=True)
