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


def calculate_risk(model_probability: float, cues: list[str], header_anomalies: list[str], feature_map: dict[str, float]) -> float:
    heuristic_score = min(
        1.0,
        (len(cues) * 0.07)
        + (len(header_anomalies) * 0.09)
        + (feature_map.get("suspicious_domain_count", 0) * 0.12)
        + (feature_map.get("ip_url_count", 0) * 0.15)
        + (feature_map.get("urgency_count", 0) * 0.04)
        + (feature_map.get("sensitive_count", 0) * 0.05)
        + (feature_map.get("url_shortener_count", 0) * 0.08),
    )
    return round(min(1.0, 0.68 * float(model_probability) + 0.32 * heuristic_score), 4)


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

def generate_explanation(
    cues: list[str],
    risk_band: str,
    feature_map: dict[str, float],
) -> dict:
    """
    Generate three user-facing outputs:
      - explanation : plain-language summary of why the email was flagged
      - severity_cues : each cue tagged with high / medium / low severity
      - recommended_action : what the user should do next
    """

    # --- Severity classification of cues ---
    HIGH = {
        "IP-based URL detected",
        "Potential spoofed or suspicious domain detected",
        "Impersonation of a trusted organisation or service detected",
        "Suspicious action keyword found in URL path",
        "Threat or punishment language detected",
        "High-risk top-level domain (TLD) detected",
    }
    MEDIUM = {
        "Urgency language detected",
        "Fear or emotional manipulation language detected",
        "Financial pressure or reward language detected",
        "Action-oriented request detected",
        "Sensitive information request detected",
    }

    severity_cues = []
    for cue in cues:
        if cue in HIGH:
            severity_cues.append({"text": cue, "severity": "high"})
        elif cue in MEDIUM:
            severity_cues.append({"text": cue, "severity": "medium"})
        else:
            severity_cues.append({"text": cue, "severity": "low"})

    # --- Recommended action based on risk band ---
    if risk_band == "high":
        recommended_action = (
            "Do not click any links or download attachments. "
            "Report this email to your IT or security team immediately. "
            "Do not reply to the sender."
        )
    elif risk_band == "medium":
        recommended_action = (
            "Treat this email with caution. Verify the sender through "
            "official channels before taking any action. "
            "Do not enter credentials via any link in this email."
        )
    else:
        recommended_action = (
            "This email appears legitimate. No immediate action is required. "
            "Always remain cautious with unexpected requests."
        )

    # --- Plain-language explanation ---
    reasons = []

    high_cues = [c for c in severity_cues if c["severity"] == "high"]
    medium_cues = [c for c in severity_cues if c["severity"] == "medium"]

    if any("IP-based URL" in c["text"] for c in high_cues):
        reasons.append(
            "it contains a URL pointing directly to an IP address, "
            "which is a strong indicator of a malicious link"
        )
    if any("spoofed" in c["text"] for c in high_cues):
        reasons.append(
            "the domain name appears to impersonate a legitimate service"
        )
    if any("Impersonation" in c["text"] for c in high_cues):
        reasons.append(
            "the message claims to be from a trusted organisation or service"
        )
    if any("URL path" in c["text"] for c in high_cues):
        reasons.append(
            "the URL contains keywords commonly used in phishing login pages"
        )
    if any("Threat" in c["text"] for c in high_cues):
        reasons.append(
            "it uses threatening language such as account suspension or termination"
        )
    if any("Urgency" in c["text"] for c in medium_cues):
        reasons.append(
            "it creates a sense of urgency to pressure the recipient into acting quickly"
        )
    if any("Financial" in c["text"] for c in medium_cues):
        reasons.append(
            "it contains financial pressure language such as invoices, "
            "payments, or prize notifications"
        )
    if any("emotional" in c["text"].lower() for c in medium_cues):
        reasons.append(
            "it uses fear or emotional manipulation to influence the recipient"
        )
    if any("Sensitive" in c["text"] for c in medium_cues):
        reasons.append(
            "it requests sensitive information such as passwords or credentials"
        )

    if reasons:
        reason_text = "; ".join(reasons[:3])  # cap at 3 for readability
        explanation = (
            f"This email was flagged as suspicious primarily because {reason_text}. "
            f"These are common tactics used in phishing attacks to deceive recipients."
        )
    else:
        if risk_band == "low":
            explanation = (
                "No strong phishing indicators were detected. "
                "The email appears legitimate based on its content and structure."
            )
        else:
            explanation = (
                "The machine learning model detected patterns consistent with "
                "phishing based on the overall structure and wording of the email, "
                "even though no single obvious indicator was found."
            )

    return {
        "explanation":        explanation,
        "severity_cues":      severity_cues,
        "recommended_action": recommended_action,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "result": None,
        "risk_score": None,
        "model_probability": None,
        "cues": None,
        "header_anomalies": None,
        "features": None,
        "filename": None,
        "risk_percent": None,
        "risk_band": None,
        "explanation":        None,
        "severity_cues":      None,
        "recommended_action": None,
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
        risk_score = calculate_risk(model_probability, cues, header_anomalies, feature_map)
        result = label_from_risk(risk_score)
        explanation_data = generate_explanation(cues, risk_band(risk_score), feature_map)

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
                # --- new Task 6 additions ---
                "explanation":        explanation_data["explanation"],
                "severity_cues":      explanation_data["severity_cues"],
                "recommended_action": explanation_data["recommended_action"],
            }
        )
    return render_template("upload.html", **context)


if __name__ == "__main__":
    app.run(debug=True)
