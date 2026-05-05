from __future__ import annotations

import csv
import email
import os
import re
import unicodedata
from dataclasses import dataclass
from email import policy
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from docx import Document

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com",
    "aol.com", "proton.me", "protonmail.com"
}

# ── Original pattern sets (unchanged) ─────────────────────────────────────────
URGENCY_PATTERNS = [
    r"\burgent\b", r"\bimmediately\b", r"\basap\b", r"\baction required\b",
    r"\bfinal warning\b", r"\bwithin \d+ hours?\b", r"\bnow\b", r"\btoday\b"
]
SENSITIVE_PATTERNS = [
    r"\bpassword\b", r"\bcredentials\b", r"\bcredit card\b",
    r"\bbank(ing)? information\b", r"\bssn\b", r"\blogin details\b",
    r"\bverification code\b", r"\baccount number\b"
]
ACTION_PATTERNS = [
    r"\bclick here\b", r"\bverify\b", r"\bconfirm\b", r"\breset\b",
    r"\blog in\b", r"\bsign in\b", r"\bupdate\b", r"\bunlock\b", r"\benroll\b"
]
THREAT_PATTERNS = [
    r"\bsuspended\b", r"\blocked\b", r"\bdeactivated\b", r"\bterminated\b",
    r"\bdisabled\b", r"\block(ed|out)\b", r"\bunauthorized\b", r"\bcompromised\b"
]
GENERIC_GREETING_PATTERNS = [
    r"\bdear customer\b", r"\bdear user\b", r"\bdear valued customer\b",
    r"\bhello\b", r"\battention\b"
]
EMOTIONAL_PATTERNS = [
    r"\bprotect your information\b", r"\bfor your safety\b",
    r"\bsecurity alert\b", r"\brisk\b", r"\bthreat\b", r"\bfraud\b",
    r"\bunauthorized\b"
]

# ── NEW Feature 1: Credential request patterns (from classmate) ───────────────
# Rationale: The original SENSITIVE_PATTERNS only check if credential-related
# words are *mentioned*. This set catches emails that actively *ask* the user
# to submit credentials — a much stronger phishing signal. This directly
# addresses false negatives where polite phishing emails avoid alarm words
# but still request login input (e.g. "please re-enter your password").
CREDENTIAL_REQUEST_PATTERNS = [
    r"\b(?:re-?enter|enter|provide|submit|input|type)\s+(?:your\s+)?(?:\w+\s+)?(?:credentials|password|login|username|passcode)\b",
    r"\b(?:sign|log)\s*in\s+(?:to\s+)?(?:verify|confirm|validate|continue)\b",
    r"\bverify\s+your\s+(?:identity|account|email|information)\b",
    r"\bvalidat(?:e|ion)\s+(?:your\s+)?(?:account|identity|email|access)\b",
    r"\bconfirm\s+your\s+(?:identity|account|details|ownership)\b",
]

# ── NEW Feature 2: Service-disruption / consequence patterns (from classmate) ──
# Rationale: Many phishing emails avoid explicit threat words like "suspended"
# (already caught by THREAT_PATTERNS) and instead use softer consequence
# language: "prevent service disruption", "lose access", "failure to comply".
# This set catches that subtler pressure tactic.
SERVICE_DISRUPTION_PATTERNS = [
    r"\bprevent\s+(?:service\s+)?disruption\b",
    r"\blose\s+access\b",
    r"\baccount\s+(?:remains?|stay)\s+(?:synced|active|open|secure)\b",
    r"\bservice\s+(?:will\s+be\s+)?(?:interrupted|disrupted|stopped|terminated)\b",
    r"\baccess\s+(?:will\s+be\s+)?(?:revoked|removed|restricted|limited)\b",
    r"\bfailure\s+to\s+(?:comply|respond|verify|complete|act)\b",
    r"\bkeep\s+(?:your\s+)?access\b",
    r"\bmailbox\s+(?:will\s+be\s+)?(?:deactivated|locked|closed|disabled)\b",
]

# ── NEW Feature 3: Financial pressure / bait language (ours) ──────────────────
# Rationale: Lottery, prize, and advance-fee scams rely on financial bait
# vocabulary that is almost entirely absent from legitimate emails.
# Catches a completely different attack vector than credential phishing.
FINANCIAL_PRESSURE_PATTERNS = [
    r"\bfree\b", r"\bprize\b", r"\bwinner\b", r"\breward\b", r"\blottery\b",
    r"\bgift card\b", r"\byou (have |'ve )?won\b", r"\bclaim (your|now)\b",
    r"\bspecial offer\b", r"\bcongratulations\b", r"\bcash\b", r"\bbonus\b",
    r"\bno cost\b", r"\brisk.?free\b"
]

# ── NEW Feature 4: Merged impersonation patterns (both files combined) ─────────
# Rationale: Our version caught brand names (Apple, PayPal, Microsoft).
# The classmate's version caught technical authority language (IT department,
# automated system, no-reply). Together they cover both social-engineering
# attack styles: brand spoofing AND institutional authority abuse.
IMPERSONATION_PATTERNS = [
    # Brand-name spoofing (ours)
    r"\bapple\s+(support|team|security|id)\b",
    r"\bpaypal\s+(team|support|security|service)\b",
    r"\bmicrosoft\s+(support|team|account|security)\b",
    r"\byour (bank|provider|service) (team|support)\b",
    r"\bofficial\s+(notice|message|alert|communication)\b",
    r"\bon behalf of\b",
    # Institutional authority language (classmate)
    r"\b(?:IT\s+department|IT\s+support|helpdesk|system\s+admin(?:istrator)?)\b",
    r"\bportal\s+migration\b",
    r"\b(?:security|account|identity)\s+(?:team|department|office|center|service)\b",
    r"\bautomat(?:ed|ic)\s+(?:system|notification|message|alert)\b",
    r"\b(?:institutional|corporate|organizational)\s+(?:policy|requirement|compliance)\b",
    r"\bno[\s-]?reply\b",
]

# ── Cue-only pattern sets ──────────────────────────────────────────────────────
# Attachment-lure language (ours) — used only in phishing_cues()
ATTACHMENT_PATTERNS = [
    r"\bopen (the )?attachment\b", r"\bsee attached\b",
    r"\bdownload (the )?file\b",
    r"\bview (the )?(document|invoice|receipt|statement)\b",
    r"\bfind (the )?(attached|enclosed)\b",
    r"\bplease (review|open|check) (the )?(attached|document|file)\b"
]

# Fake reward / prize pressure (ours) — used only in phishing_cues()
REWARD_PRESSURE_PATTERNS = [
    r"\byou('ve| have) (been selected|won|qualified)\b",
    r"\bclaim (your )?(prize|reward|gift|money|cash)\b",
    r"\bdo not (miss|ignore|delete)\b",
    r"\blimited time (offer|only)\b",
    r"\bact (now|fast|immediately|today)\b",
    r"\boffer (expires?|ends?)\b",
    r"\bexclusive (deal|access|offer)\b"
]

URL_REGEX = re.compile(r"https?://[^\s'\">)]+|www\.[^\s'\">)]+", re.I)
IP_URL_REGEX = re.compile(
    r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|\b)", re.I
)
SUSPICIOUS_DOMAIN_REGEX = re.compile(
    r"(?:paypa1|micr0soft|secure-|verify-|account-|billing-|auth-update|transaction-review)",
    re.I,
)


@dataclass
class ParsedEmail:
    subject: str = ""
    from_addr: str = ""
    to_addr: str = ""
    reply_to: str = ""
    return_path: str = ""


def sanitize_text(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text)
        .encode("utf-8", "ignore")
        .decode("utf-8", "ignore")
    )


def _read_html(path: str) -> tuple[str, list[str]]:
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(" ", strip=True)
    urls = [a["href"].strip() for a in soup.find_all("a", href=True)]
    urls.extend(URL_REGEX.findall(raw))
    return text, sorted(set(urls))


def _read_docx(path: str) -> tuple[str, list[str]]:
    text = "\n".join(p.text for p in Document(path).paragraphs)
    return text, URL_REGEX.findall(text)


def _read_eml(path: str) -> tuple[str, list[str], ParsedEmail]:
    with open(path, "rb") as f:
        msg = email.message_from_binary_file(f, policy=policy.default)

    body_parts: list[str] = []
    urls: list[str] = []
    for part in msg.walk():
        ct = part.get_content_type()
        if ct == "text/plain":
            try:
                body_parts.append(part.get_content())
            except Exception:
                pass
        elif ct == "text/html":
            try:
                txt, found = _read_html_from_string(part.get_content())
                body_parts.append(txt)
                urls.extend(found)
            except Exception:
                pass

    if not body_parts:
        try:
            payload = msg.get_body(preferencelist=("plain", "html"))
            if payload:
                content = payload.get_content()
                if payload.get_content_type() == "text/html":
                    txt, found = _read_html_from_string(content)
                    body_parts.append(txt)
                    urls.extend(found)
                else:
                    body_parts.append(content)
        except Exception:
            pass

    parsed = ParsedEmail(
        subject=str(msg.get("Subject", "") or ""),
        from_addr=str(msg.get("From", "") or ""),
        to_addr=str(msg.get("To", "") or ""),
        reply_to=str(msg.get("Reply-To", "") or ""),
        return_path=str(msg.get("Return-Path", "") or ""),
    )
    full_text = "\n".join(filter(None, [parsed.subject, *body_parts]))
    urls.extend(URL_REGEX.findall(full_text))
    return full_text, sorted(set(urls)), parsed


def _read_html_from_string(raw: str) -> tuple[str, list[str]]:
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(" ", strip=True)
    urls = [a["href"].strip() for a in soup.find_all("a", href=True)]
    urls.extend(URL_REGEX.findall(raw))
    return text, sorted(set(urls))


def extract_content(path: str) -> dict[str, Any]:
    ext = Path(path).suffix.lower()
    if ext == ".html":
        text, urls = _read_html(path)
        headers = ParsedEmail()
    elif ext == ".docx":
        text, urls = _read_docx(path)
        headers = ParsedEmail()
    elif ext == ".eml":
        text, urls, headers = _read_eml(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    text = sanitize_text(text)
    return {"text": text, "urls": urls, "headers": headers}


def _count_matches(text: str, patterns: list[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text, re.I))


def get_header_anomalies(headers: ParsedEmail) -> list[str]:
    anomalies: list[str] = []
    from_domain = extract_domain(headers.from_addr)
    reply_domain = extract_domain(headers.reply_to)
    return_domain = extract_domain(headers.return_path)
    if from_domain and from_domain in FREE_EMAIL_DOMAINS:
        anomalies.append("From address uses a free email provider")
    if from_domain and reply_domain and from_domain != reply_domain:
        anomalies.append("Reply-To domain differs from From domain")
    if from_domain and return_domain and from_domain != return_domain:
        anomalies.append("Return-Path domain differs from From domain")
    return anomalies


def extract_domain(value: str) -> str:
    if not value:
        return ""
    match = re.search(r"@([A-Za-z0-9.-]+)", value)
    return match.group(1).lower() if match else ""


def _max_subdomain_depth(urls: list[str]) -> float:
    """
    Feature 5 (ours): Returns the maximum subdomain nesting depth across
    all URLs. Legitimate services rarely exceed depth 1 (e.g. mail.google.com).
    Phishing URLs abuse deep nesting to appear credible
    (e.g. login.verify.paypal.attacker.ru → depth 3).
    """
    max_depth = 0
    for url in urls:
        if not url.startswith("http"):
            url = "http://" + url
        host = urlparse(url).netloc.split(":")[0]
        if not host:
            continue
        depth = max(0, len(host.split(".")) - 2)
        max_depth = max(max_depth, depth)
    return float(max_depth)


def compute_handcrafted_features(
    text: str,
    urls: list[str] | None = None,
    headers: ParsedEmail | None = None,
) -> dict[str, float]:
    urls = urls or []
    headers = headers or ParsedEmail()
    lowered = text.lower()
    words = re.findall(r"\b\w+\b", lowered)
    exclamations = text.count("!")
    uppercase_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

    suspicious_domains = 0
    ip_urls = 0
    shorteners = 0
    for url in urls:
        parsed = urlparse(url if url.startswith("http") else f"http://{url}")
        host = (parsed.netloc or parsed.path).lower()
        if IP_URL_REGEX.search(url):
            ip_urls += 1
        if SUSPICIOUS_DOMAIN_REGEX.search(host):
            suspicious_domains += 1
        if any(s in host for s in ["bit.ly", "tinyurl.com", "t.co", "rb.gy"]):
            shorteners += 1

    header_anomalies = len(get_header_anomalies(headers))

    return {
        # ── Original 15 features ───────────────────────────────────────────
        "char_count":             float(len(text)),
        "word_count":             float(len(words)),
        "url_count":              float(len(urls)),
        "ip_url_count":           float(ip_urls),
        "suspicious_domain_count": float(suspicious_domains),
        "url_shortener_count":    float(shorteners),
        "urgency_count":          float(_count_matches(lowered, URGENCY_PATTERNS)),
        "sensitive_count":        float(_count_matches(lowered, SENSITIVE_PATTERNS)),
        "action_count":           float(_count_matches(lowered, ACTION_PATTERNS)),
        "threat_count":           float(_count_matches(lowered, THREAT_PATTERNS)),
        "generic_greeting_count": float(_count_matches(lowered, GENERIC_GREETING_PATTERNS)),
        "emotional_tone_count":   float(_count_matches(lowered, EMOTIONAL_PATTERNS)),
        "exclamation_count":      float(exclamations),
        "uppercase_ratio":        float(round(uppercase_ratio, 5)),
        "header_anomaly_count":   float(header_anomalies),
        # ── NEW Feature 1: credential_request_count (classmate) ────────────
        # Detects active requests to submit credentials, not just mentions.
        "credential_request_count": float(_count_matches(lowered, CREDENTIAL_REQUEST_PATTERNS)),
        # ── NEW Feature 2: service_disruption_count (classmate) ────────────
        # Catches soft consequence threats absent from THREAT_PATTERNS.
        "service_disruption_count": float(_count_matches(lowered, SERVICE_DISRUPTION_PATTERNS)),
        # ── NEW Feature 3: financial_pressure_count (ours) ─────────────────
        # Detects lottery/prize/bait vocabulary for advance-fee scams.
        "financial_pressure_count": float(_count_matches(lowered, FINANCIAL_PRESSURE_PATTERNS)),
        # ── NEW Feature 4: impersonation_count (merged) ────────────────────
        # Brand spoofing + institutional authority abuse combined.
        "impersonation_count":    float(_count_matches(lowered, IMPERSONATION_PATTERNS)),
        # ── NEW Feature 5: max_subdomain_depth (ours) ──────────────────────
        # URL structural analysis — deep nesting signals domain spoofing.
        "max_subdomain_depth":    _max_subdomain_depth(urls),
        # ── NEW Feature 6: text_url_density (ours) ─────────────────────────
        # High link-to-word ratio signals short phishing emails packed with URLs.
        "text_url_density":       float(round(len(urls) / max(len(words), 1), 5)),
    }


def phishing_cues(
    text: str,
    urls: list[str] | None = None,
    headers: ParsedEmail | None = None,
) -> list[str]:
    urls = urls or []
    headers = headers or ParsedEmail()
    cues: list[str] = []
    lowered = text.lower()

    # ── Original cues ──────────────────────────────────────────────────────────
    if _count_matches(text, URGENCY_PATTERNS):
        cues.append("Urgency language detected")
    if _count_matches(text, ACTION_PATTERNS):
        cues.append("Action-oriented request detected")
    if _count_matches(text, SENSITIVE_PATTERNS):
        cues.append("Sensitive information request detected")
    if _count_matches(text, THREAT_PATTERNS):
        cues.append("Threat or punishment language detected")
    if _count_matches(text, GENERIC_GREETING_PATTERNS):
        cues.append("Generic greeting detected")
    if _count_matches(text, EMOTIONAL_PATTERNS):
        cues.append("Fear or emotional manipulation language detected")
    if any(IP_URL_REGEX.search(u) for u in urls):
        cues.append("IP-based URL detected")
    if any(SUSPICIOUS_DOMAIN_REGEX.search(u) for u in urls):
        cues.append("Potential spoofed or suspicious domain detected")

    # ── NEW Cue A: Credential submission request (classmate) ──────────────────
    # More precise than "sensitive info detected" — actively asks for login input.
    if _count_matches(lowered, CREDENTIAL_REQUEST_PATTERNS):
        cues.append(
            "Credential submission request detected "
            "(e.g. re-enter password / verify identity)"
        )

    # ── NEW Cue B: Service-disruption threat (classmate) ──────────────────────
    # Softer consequence language that bypasses THREAT_PATTERNS.
    if _count_matches(lowered, SERVICE_DISRUPTION_PATTERNS):
        cues.append(
            "Service-disruption threat detected "
            "(e.g. lose access / prevent disruption / failure to comply)"
        )

    # ── NEW Cue C: Authority impersonation (merged) ────────────────────────────
    # Covers brand spoofing (Apple, PayPal) and institutional authority (IT dept).
    if _count_matches(lowered, IMPERSONATION_PATTERNS):
        cues.append(
            "Authority impersonation detected "
            "(e.g. IT department / Apple Support / automated system)"
        )

    # ── NEW Cue D: Attachment-lure language (ours) ────────────────────────────
    # Directs recipient to open a potentially malicious file.
    if _count_matches(lowered, ATTACHMENT_PATTERNS):
        cues.append(
            "Attachment-lure language detected "
            "(e.g. see attached / download the file / open the invoice)"
        )

    # ── NEW Cue E: Fake reward / prize pressure (ours) ────────────────────────
    # Lottery and advance-fee scam vocabulary.
    if _count_matches(lowered, REWARD_PRESSURE_PATTERNS):
        cues.append(
            "Fake reward or prize pressure detected "
            "(e.g. you've won / claim your prize / limited time offer)"
        )

    cues.extend(get_header_anomalies(headers))
    return cues


def build_numeric_feature_frame(series):
    rows = []
    for text in series:
        rows.append(compute_handcrafted_features(str(text), urls=[], headers=None))
    return __import__("pandas").DataFrame(rows)


def log_result(log_path: str, row: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp", "filename", "prediction", "risk_score",
                "model_probability", "cue_count", "header_anomaly_count",
                "triggered_cues",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
