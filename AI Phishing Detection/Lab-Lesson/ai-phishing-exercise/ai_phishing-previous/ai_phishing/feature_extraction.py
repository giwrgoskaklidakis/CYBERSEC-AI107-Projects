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

# ---------------------------------------------------------------------------
# Known free / consumer email domains used to flag suspicious senders
# ---------------------------------------------------------------------------
FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com",
    "aol.com", "proton.me", "protonmail.com"
}

# ---------------------------------------------------------------------------
# ORIGINAL pattern lists (unchanged)
# ---------------------------------------------------------------------------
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
    r"\bsecurity alert\b", r"\brisk\b", r"\bthreat\b",
    r"\bfraud\b", r"\bunauthorized\b"
]

# ---------------------------------------------------------------------------
# NEW pattern list 1 — Financial pressure language  (Task 2, cue category A)
#
# WHY: A large category of phishing emails impersonate finance departments,
# delivery services, or prize notifications. None of the original patterns
# cover words like "invoice", "payment", "wire transfer", or "prize".
# Attackers exploit financial anxiety just as much as account-suspension fear.
# ---------------------------------------------------------------------------
FINANCIAL_PATTERNS = [
    r"\binvoice\b", r"\bpayment due\b", r"\bwire transfer\b",
    r"\bbank transfer\b", r"\brefund\b", r"\bprize\b", r"\breward\b",
    r"\bclaim your\b", r"\byou have won\b", r"\boutstanding balance\b",
    r"\bpayroll\b", r"\breimbursement\b", r"\btax refund\b",
    r"\bunclaimed funds\b"
]

# ---------------------------------------------------------------------------
# NEW pattern list 2 — Impersonation of trusted organisations  (Task 2, cue B)
#
# WHY: Phishers routinely pretend to be IT helpdesks, HR departments, banks,
# or well-known tech companies. The original code has no detection for this.
# These patterns flag messages that name trusted entities while asking for
# action — a classic social-engineering combination.
# ---------------------------------------------------------------------------
IMPERSONATION_PATTERNS = [
    r"\bit (department|helpdesk|support|team)\b",
    r"\bhr (department|team|portal)\b",
    r"\byour (bank|financial institution)\b",
    r"\bmicrosoft (support|account|team)\b",
    r"\bpaypal\b", r"\bamazon (support|account|prime)\b",
    r"\bapple (id|support|account)\b",
    r"\bnetflix\b", r"\byour (university|institution|employer)\b",
    r"\bsystem administrator\b", r"\bservice desk\b",
    r"\bcourse coordinator\b"
]

# ---------------------------------------------------------------------------
# NEW pattern list 3 — Suspicious keywords inside URL paths  (Task 2, cue C)
#
# WHY: Legitimate sites like banks or universities rarely put words like
# /verify, /login-confirm, or /secure-update in their URL paths.
# Phishing pages do this to look credible. Checking the URL *path* (not
# just the domain) adds a signal the original code completely missed.
# ---------------------------------------------------------------------------
SUSPICIOUS_URL_PATH_PATTERNS = [
    r"/login", r"/verify", r"/secure", r"/confirm", r"/update",
    r"/authenticate", r"/account", r"/signin", r"/auth",
    r"/reset", r"/validate", r"/access"
]

# ---------------------------------------------------------------------------
# High-risk top-level domains frequently abused in phishing campaigns
# ---------------------------------------------------------------------------
HIGH_RISK_TLDS = {
    ".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".click", ".link", ".online", ".site", ".work", ".loan", ".win"
}

# ---------------------------------------------------------------------------
# Original regex constants
# ---------------------------------------------------------------------------
URL_REGEX = re.compile(r"https?://[^\s'\">)]+|www\.[^\s'\">)]+", re.I)
IP_URL_REGEX = re.compile(
    r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|\b)", re.I
)
SUSPICIOUS_DOMAIN_REGEX = re.compile(
    r"(?:paypa1|micr0soft|secure-|verify-|account-|billing-|"
    r"auth-update|transaction-review)",
    re.I
)


# ---------------------------------------------------------------------------
# Data class for parsed email headers
# ---------------------------------------------------------------------------
@dataclass
class ParsedEmail:
    subject: str = ""
    from_addr: str = ""
    to_addr: str = ""
    reply_to: str = ""
    return_path: str = ""


# ---------------------------------------------------------------------------
# Text sanitisation
# ---------------------------------------------------------------------------
def sanitize_text(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text)
        .encode("utf-8", "ignore")
        .decode("utf-8", "ignore")
    )


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------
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
        content_type = part.get_content_type()
        if content_type == "text/plain":
            try:
                body_parts.append(part.get_content())
            except Exception:
                pass
        elif content_type == "text/html":
            try:
                html = part.get_content()
                txt, found = _read_html_from_string(html)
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


# ---------------------------------------------------------------------------
# Helper: count how many patterns match in a text
# ---------------------------------------------------------------------------
def _count_matches(text: str, patterns: list[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text, re.I))


# ---------------------------------------------------------------------------
# Header anomaly checks (unchanged)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING — compute_handcrafted_features()
#
# Original: 15 features
# New total: 19 features  (+4 new ones explained inline)
# ---------------------------------------------------------------------------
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
    suspicious_path_count = 0
    high_risk_tld_count = 0

    for url in urls:
        parsed_url = urlparse(url if url.startswith("http") else f"http://{url}")
        host = (parsed_url.netloc or parsed_url.path).lower()
        path = parsed_url.path.lower()

        if IP_URL_REGEX.search(url):
            ip_urls += 1
        if SUSPICIOUS_DOMAIN_REGEX.search(host):
            suspicious_domains += 1
        if any(short in host for short in ["bit.ly", "tinyurl.com", "t.co", "rb.gy"]):
            shorteners += 1

        # NEW FEATURE 1: suspicious keywords in URL path
        if any(re.search(p, path, re.I) for p in SUSPICIOUS_URL_PATH_PATTERNS):
            suspicious_path_count += 1

        # NEW FEATURE 2: high-risk TLD detection
        tld_match = re.search(r"(\.[a-z]{2,6})(?:[:/]|$)", host)
        if tld_match and tld_match.group(1) in HIGH_RISK_TLDS:
            high_risk_tld_count += 1

    header_anomalies = len(get_header_anomalies(headers))

    # NEW FEATURE 3: phishing word density (normalised suspicious hit ratio)
    total_suspicious_hits = (
        _count_matches(lowered, URGENCY_PATTERNS)
        + _count_matches(lowered, SENSITIVE_PATTERNS)
        + _count_matches(lowered, ACTION_PATTERNS)
        + _count_matches(lowered, THREAT_PATTERNS)
        + _count_matches(lowered, FINANCIAL_PATTERNS)
        + _count_matches(lowered, IMPERSONATION_PATTERNS)
    )
    phishing_word_density = round(total_suspicious_hits / max(len(words), 1), 5)

    # NEW FEATURE 4: financial pressure count
    financial_count = float(_count_matches(lowered, FINANCIAL_PATTERNS))

    return {
        # original 15
        "char_count":               float(len(text)),
        "word_count":               float(len(words)),
        "url_count":                float(len(urls)),
        "ip_url_count":             float(ip_urls),
        "suspicious_domain_count":  float(suspicious_domains),
        "url_shortener_count":      float(shorteners),
        "urgency_count":            float(_count_matches(lowered, URGENCY_PATTERNS)),
        "sensitive_count":          float(_count_matches(lowered, SENSITIVE_PATTERNS)),
        "action_count":             float(_count_matches(lowered, ACTION_PATTERNS)),
        "threat_count":             float(_count_matches(lowered, THREAT_PATTERNS)),
        "generic_greeting_count":   float(_count_matches(lowered, GENERIC_GREETING_PATTERNS)),
        "emotional_tone_count":     float(_count_matches(lowered, EMOTIONAL_PATTERNS)),
        "exclamation_count":        float(exclamations),
        "uppercase_ratio":          float(round(uppercase_ratio, 5)),
        "header_anomaly_count":     float(header_anomalies),
        # 4 new features
        "suspicious_url_path_count": float(suspicious_path_count),
        "high_risk_tld_count":       float(high_risk_tld_count),
        "phishing_word_density":     float(phishing_word_density),
        "financial_count":           float(financial_count),
    }


# ---------------------------------------------------------------------------
# PHISHING CUES — phishing_cues()
#
# Original: 8 cue types
# New total: 12 cue types  (+4 new ones explained inline)
# ---------------------------------------------------------------------------
def phishing_cues(
    text: str,
    urls: list[str] | None = None,
    headers: ParsedEmail | None = None,
) -> list[str]:
    urls = urls or []
    headers = headers or ParsedEmail()
    cues: list[str] = []

    # original 8 cues (unchanged)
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

    # NEW CUE 1: financial pressure language
    if _count_matches(text, FINANCIAL_PATTERNS):
        cues.append("Financial pressure or reward language detected")

    # NEW CUE 2: impersonation of trusted organisation
    if _count_matches(text, IMPERSONATION_PATTERNS):
        cues.append("Impersonation of a trusted organisation or service detected")

    # NEW CUE 3: suspicious keywords in URL path
    if any(
        re.search(p, urlparse(u if u.startswith("http") else f"http://{u}").path, re.I)
        for u in urls
        for p in SUSPICIOUS_URL_PATH_PATTERNS
    ):
        cues.append("Suspicious action keyword found in URL path")

    # NEW CUE 4: high-risk TLD
    for u in urls:
        host = urlparse(u if u.startswith("http") else f"http://{u}").netloc.lower()
        tld_match = re.search(r"(\.[a-z]{2,6})(?:[:/]|$)", host)
        if tld_match and tld_match.group(1) in HIGH_RISK_TLDS:
            cues.append("High-risk top-level domain (TLD) detected")
            break

    cues.extend(get_header_anomalies(headers))
    return cues


# ---------------------------------------------------------------------------
# Adapter used by train_model.py
# ---------------------------------------------------------------------------
def build_numeric_feature_frame(series):
    rows = []
    for text in series:
        rows.append(compute_handcrafted_features(str(text), urls=[], headers=None))
    return __import__("pandas").DataFrame(rows)


# ---------------------------------------------------------------------------
# Result logger
# ---------------------------------------------------------------------------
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
