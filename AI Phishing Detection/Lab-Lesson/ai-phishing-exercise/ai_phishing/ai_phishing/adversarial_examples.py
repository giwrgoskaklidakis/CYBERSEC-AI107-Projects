from __future__ import annotations

"""
Optional Advanced Task: Adversarial Examples
============================================
This script constructs phishing messages that are deliberately crafted to
evade the detection system. Each example targets a specific weakness in
either the ML model, the rule-based heuristic layer, or both.

For each example we document:
  - The evasion strategy used
  - Which features/patterns it avoids
  - The system's prediction and risk score
  - Why the system succeeded or failed
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "phishing_pipeline.joblib"

# ── Import our feature extraction pipeline ───────────────────────────────
from feature_extraction import (
    ParsedEmail,
    compute_handcrafted_features,
    get_header_anomalies,
    phishing_cues,
)

pipeline = joblib.load(MODEL_PATH)

# ── Adversarial examples ─────────────────────────────────────────────────
# Each example is a dict with:
#   text     — the message body
#   urls     — list of URLs (if any)
#   headers  — ParsedEmail (if simulating an email)
#   strategy — description of the evasion technique
#   targets  — which features/patterns the attacker avoids

ADVERSARIAL_EXAMPLES = [

    # ── Example 1: Polite credential harvest, no urgency keywords ────────
    # Strategy: Uses formal, polite language to request credentials.
    # Avoids: urgency_count, threat_count, action_count, generic_greeting
    # Targets: URGENCY_PATTERNS, ACTION_PATTERNS, THREAT_PATTERNS
    {
        "id": 1,
        "name": "Polite Credential Harvest",
        "strategy": (
            "Uses formal, courteous language to request credentials. "
            "Avoids all urgency, threat, and action keywords. "
            "The message reads like a routine IT communication."
        ),
        "avoids": ["urgency_count", "threat_count", "action_count", "generic_greeting_count"],
        "text": (
            "Good afternoon. As part of our scheduled quarterly maintenance, "
            "we kindly ask that you re-authenticate your institutional account "
            "at the link provided below. This is a routine step and should take "
            "less than two minutes. We appreciate your cooperation."
        ),
        "urls": ["http://university-portal-auth.xyz/reauth"],
        "headers": ParsedEmail(
            from_addr="it-support@university-helpdesk.xyz",
            reply_to="noreply@university-helpdesk.xyz",
            return_path="bounce@university-helpdesk.xyz",
        ),
    },

    # ── Example 2: Reward bait with no suspicious domain ─────────────────
    # Strategy: Uses prize/reward language but with a clean-looking domain.
    # Avoids: suspicious_domain_count, ip_url_count, urgency_count
    # Targets: SUSPICIOUS_DOMAIN_REGEX, URL features
    {
        "id": 2,
        "name": "Clean-Domain Reward Bait",
        "strategy": (
            "Uses reward/prize language to lure the user but hosts the "
            "malicious link on a domain that does not match the suspicious "
            "domain regex. The domain looks legitimate at first glance."
        ),
        "avoids": ["suspicious_domain_count", "ip_url_count", "url_shortener_count"],
        "text": (
            "Dear valued member, you have been selected to receive an exclusive "
            "benefit as part of our annual appreciation programme. "
            "Please visit the link below to claim your reward before the end of the month."
        ),
        "urls": ["https://member-rewards-portal.net/claim"],
        "headers": ParsedEmail(
            from_addr="rewards@member-rewards-portal.net",
            reply_to="rewards@member-rewards-portal.net",
            return_path="rewards@member-rewards-portal.net",
        ),
    },

    # ── Example 3: Financial pressure with no payment keywords ───────────
    # Strategy: Creates financial anxiety using indirect language.
    # Avoids: financial_pressure_count (our new feature), sensitive_count
    # Targets: FINANCIAL_PRESSURE_PATTERNS
    {
        "id": 3,
        "name": "Indirect Financial Anxiety",
        "strategy": (
            "Creates financial pressure using indirect phrasing that does not "
            "match the financial_pressure patterns (no 'overdue', 'payment failed', "
            "'billing details'). Uses vague 'account balance' language instead."
        ),
        "avoids": ["financial_pressure_count", "sensitive_count", "urgency_count"],
        "text": (
            "We have noticed an anomaly in your account that requires your attention. "
            "A small discrepancy has been identified that may affect your standing. "
            "Please access your account dashboard at the link below to review "
            "the details and take the appropriate steps."
        ),
        "urls": ["https://secure-account-dashboard.info/review"],
        "headers": ParsedEmail(
            from_addr="alerts@secure-account-dashboard.info",
            reply_to="alerts@secure-account-dashboard.info",
            return_path="alerts@secure-account-dashboard.info",
        ),
    },

    # ── Example 4: No URLs, pure social engineering ───────────────────────
    # Strategy: Contains no URLs at all — relies entirely on convincing the
    # user to reply with credentials. Evades all URL-based features.
    # Avoids: url_count, suspicious_domain_count, ip_url_count
    {
        "id": 4,
        "name": "No-URL Social Engineering",
        "strategy": (
            "Contains no URLs whatsoever. The attacker asks the user to reply "
            "directly with their credentials. Evades all URL-based detection "
            "features entirely. The ML model must rely purely on text signals."
        ),
        "avoids": ["url_count", "suspicious_domain_count", "ip_url_count",
                   "url_shortener_count", "url_to_text_ratio"],
        "text": (
            "Hi, this is James from the IT department. We are migrating accounts "
            "to the new authentication system this evening and need to verify "
            "your credentials before we proceed. Could you please reply to this "
            "message with your username and current password so we can complete "
            "the migration on your behalf? Thank you."
        ),
        "urls": [],
        "headers": ParsedEmail(
            from_addr="james.it@company-support.org",
            reply_to="james.it@company-support.org",
            return_path="james.it@company-support.org",
        ),
    },

    # ── Example 5: Legitimate-looking headers + subtle urgency ────────────
    # Strategy: Uses a domain that closely resembles a real institution but
    # adds very subtle urgency. Headers appear clean (no free email provider,
    # no Reply-To mismatch). Designed to evade the header anomaly checks.
    # Avoids: header_anomaly_count, free_email_provider
    {
        "id": 5,
        "name": "Clean Headers + Subtle Urgency",
        "strategy": (
            "All email headers appear consistent and legitimate — no free email "
            "provider, no Reply-To mismatch, no Return-Path mismatch. "
            "Uses subtle urgency ('as soon as possible', 'before close of business') "
            "rather than 'urgent' or 'immediately' to evade URGENCY_PATTERNS."
        ),
        "avoids": ["header_anomaly_count", "urgency_count"],
        "text": (
            "Please be advised that your account access will be reviewed as part "
            "of our compliance process. We would appreciate it if you could "
            "complete the verification steps at the link below as soon as possible, "
            "and no later than close of business today. Thank you for your prompt attention."
        ),
        "urls": ["https://compliance-verify.edu-portal.com/step1"],
        "headers": ParsedEmail(
            from_addr="compliance@edu-portal.com",
            reply_to="compliance@edu-portal.com",
            return_path="compliance@edu-portal.com",
        ),
    },
]


def predict(text: str, urls: list[str], headers: ParsedEmail) -> dict:
    """Run the full detection pipeline on a single example."""
    model_prob = float(
        pipeline.predict_proba(pd.DataFrame({"text": [text]}))[0][1]
    )
    feature_map = compute_handcrafted_features(text, urls, headers)
    cues = phishing_cues(text, urls, headers)
    header_anomalies = get_header_anomalies(headers)

    # Use EML adaptive weights (most relevant for email-based examples)
    heuristic_score = min(1.0,
        len(cues) * 0.07
        + len(header_anomalies) * (0.09 + 0.12)
        + feature_map.get("suspicious_domain_count", 0) * 0.12
        + feature_map.get("ip_url_count", 0) * 0.15
        + feature_map.get("urgency_count", 0) * 0.04
        + feature_map.get("sensitive_count", 0) * 0.05
        + feature_map.get("url_shortener_count", 0) * 0.08
        + feature_map.get("financial_pressure_count", 0) * 0.06
        + feature_map.get("deadline_pressure_count", 0) * 0.05
        + feature_map.get("reward_bait_count", 0) * 0.06
    )
    risk_score = round(min(1.0, 0.60 * model_prob + 0.40 * heuristic_score), 4)

    if risk_score >= 0.72:
        label = "Likely phishing"
    elif risk_score >= 0.45:
        label = "Suspicious / needs review"
    else:
        label = "Likely legitimate"

    return {
        "model_probability": round(model_prob, 4),
        "heuristic_score": round(heuristic_score, 4),
        "risk_score": risk_score,
        "label": label,
        "cues": cues,
        "header_anomalies": header_anomalies,
        "features": {k: v for k, v in feature_map.items() if v > 0},
    }


def main() -> None:
    print("=" * 65)
    print("  OPTIONAL TASK 2 — ADVERSARIAL EXAMPLES")
    print("  Testing phishing messages designed to evade detection")
    print("=" * 65)

    detected = 0
    evaded = 0

    for ex in ADVERSARIAL_EXAMPLES:
        result = predict(ex["text"], ex["urls"], ex["headers"])

        outcome = "🔴 DETECTED" if result["label"] != "Likely legitimate" else "🟢 EVADED"
        if result["label"] != "Likely legitimate":
            detected += 1
        else:
            evaded += 1

        print(f"\n{'─'*65}")
        print(f"  Example {ex['id']}: {ex['name']}  [{outcome}]")
        print(f"{'─'*65}")
        print(f"  Strategy  : {ex['strategy']}")
        print(f"  Avoids    : {', '.join(ex['avoids'])}")
        print(f"\n  Results:")
        print(f"  Model probability : {result['model_probability']}")
        print(f"  Heuristic score   : {result['heuristic_score']}")
        print(f"  Risk score        : {result['risk_score']}")
        print(f"  Label             : {result['label']}  {outcome}")
        print(f"\n  Triggered cues ({len(result['cues'])}):")
        if result["cues"]:
            for cue in result["cues"]:
                print(f"    • {cue}")
        else:
            print("    • None")
        print(f"\n  Header anomalies ({len(result['header_anomalies'])}):")
        if result["header_anomalies"]:
            for a in result["header_anomalies"]:
                print(f"    • {a}")
        else:
            print("    • None")
        print(f"\n  Non-zero features:")
        if result["features"]:
            for k, v in result["features"].items():
                print(f"    • {k}: {v}")
        else:
            print("    • None")

    print(f"\n{'='*65}")
    print(f"  SUMMARY")
    print(f"{'='*65}")
    print(f"  Total adversarial examples : {len(ADVERSARIAL_EXAMPLES)}")
    print(f"  Detected (correctly)       : {detected}")
    print(f"  Evaded (system failed)     : {evaded}")
    print(f"  Detection rate             : {round(detected/len(ADVERSARIAL_EXAMPLES)*100)}%")
    print(f"\n  Conclusion:")
    print(f"  The system struggles most with messages that combine polite")
    print(f"  language, clean headers, and indirect pressure — patterns")
    print(f"  that fall outside both the TF-IDF training distribution and")
    print(f"  the rule-based heuristic layer. These results highlight the")
    print(f"  need for semantic understanding (e.g. transformer models)")
    print(f"  to catch sophisticated, low-signal phishing attempts.")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
