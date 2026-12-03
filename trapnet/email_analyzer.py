"""Email Fraud, Phishing & Brand Impersonation Analyzer for TrapNet."""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from trapnet.image_forensics import extract_image_forensics, inspect_email_headers_and_dns
from trapnet.nlp_engine import handle_similarity, normalize_homoglyphs, text_stylometry
from trapnet.pipeline import TrapNetModel
from trapnet.vision_ocr import parse_screenshot

ROOT = Path(__file__).resolve().parent.parent

# Trusted consumer & enterprise domains for homoglyph / spoofing checks
TRUSTED_BRANDS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com",),
    "amazon": ("amazon.com", "amazon.in", "amazon.co.uk"),
    "google": ("google.com", "gmail.com", "accounts.google.com"),
    "microsoft": ("microsoft.com", "outlook.com", "live.com", "office.com"),
    "apple": ("apple.com", "icloud.com"),
    "meta": ("facebook.com", "instagram.com", "whatsapp.com", "fb.com"),
    "linkedin": ("linkedin.com",),
    "github": ("github.com",),
    "netflix": ("netflix.com",),
    "hdfc": ("hdfcbank.com",),
    "sbi": ("sbi.co.in", "onlinesbi.sbi"),
    "icici": ("icicibank.com",),
    "chase": ("chase.com",),
    "binance": ("binance.com",),
    "coinbase": ("coinbase.com",),
    "stripe": ("stripe.com",),
}

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com",
    "proton.me", "protonmail.com", "icloud.com", "aol.com", "mail.com", "yandex.com",
}

DISPOSABLE_DOMAINS = {
    "mailinator.com", "tempmail.com", "guerrillamail.com", "10minutemail.com",
    "yopmail.com", "throwawaymail.com", "trashmail.com", "sharklasers.com",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "tk", "ml", "ga", "cf", "gq", "work", "support",
    "verify", "security", "zip", "mov", "buzz", "icu", "rest",
}

URGENCY_PATTERNS = (
    r"\burgent\b", r"\bimmediate(?:ly)?\b", r"\bwithin\s+\d+\s+hours?\b",
    r"\baccount\s+(?:suspended|locked|restricted|disabled|compromised)\b",
    r"\bverify\s+(?:your|account|identity|kyc)\b", r"\bconfirm\s+(?:your|password|details|pin)\b",
    r"\bsecurity\s+alert\b", r"\bunauthorized\s+(?:login|access|transaction)\b",
    r"\bfinal\s+warning\b", r"\baction\s+required\b",
)

FINANCIAL_BAIT_PATTERNS = (
    r"\bwire\s+transfer\b", r"\bgift\s+card\b", r"\bcrypto\b", r"\bairdrop\b",
    r"\bseed\s+phrase\b", r"\bprivate\s+key\b", r"\blottery\b", r"\bprize\b",
    r"\bcongratulations\b", r"\byou\s+(?:have\s+)?won\b", r"\bclaim\s+(?:now|free|bonus|reward)\b",
    r"\bguaranteed\s+(?:job|income|profit)\b", r"\boverdue\s+invoice\b",
    r"\brefund\s+pending\b", r"\bkyc\s+update\b", r"\botp\b", r"\bcvv\b",
)

SHORTENER_HOSTS = {"bit.ly", "tinyurl.com", "t.co", "rb.gy", "ow.ly", "cutt.ly", "is.gd", "shorturl.at"}


def _check_domain_dns(domain: str) -> bool:
    if not domain or "." not in domain:
        return False
    try:
        socket.getaddrinfo(domain, None)
        return True
    except Exception:
        return False


def _audit_email_urls(text: str, sender_domain: str) -> list[dict[str, Any]]:
    urls = re.findall(r"https?://[^\s<>\"')\]]+", text, re.I)
    audited: list[dict[str, Any]] = []
    seen = set()
    for raw in urls:
        clean = raw.rstrip(".,;:!")
        if clean in seen:
            continue
        seen.add(clean)
        p = urlparse(clean)
        host = (p.hostname or "").lower()
        flags: list[str] = []
        risk = 0.0

        if p.scheme == "http":
            flags.append("Insecure HTTP link")
            risk += 0.20
        if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", host):
            flags.append("Raw IP-address link")
            risk += 0.55
        if host in SHORTENER_HOSTS:
            flags.append("URL shortener hides destination")
            risk += 0.35
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        if tld in SUSPICIOUS_TLDS:
            flags.append(f"High-risk TLD (.{tld})")
            risk += 0.30
        if "@" in clean:
            flags.append("Embedded @ credential obfuscation")
            risk += 0.45

        # Brand impersonation inside URL host (e.g., paypa1-verify.com or paypal.com.login-check.xyz)
        host_base = host.split(":")[0]
        for brand, official_domains in TRUSTED_BRANDS.items():
            if host_base in official_domains or any(host_base.endswith("." + d) for d in official_domains):
                continue
            norm_host = normalize_homoglyphs(host_base.replace("-", "").replace(".", ""))
            if brand in host_base or brand in norm_host or handle_similarity(host_base.split(".")[0], brand) >= 0.84:
                flags.append(f"URL spoofs '{brand}' brand domain")
                risk += 0.55
                break

        if sender_domain and host_base and sender_domain not in host_base and host_base not in sender_domain:
            if not any(host_base.endswith("." + d) for d in sum(TRUSTED_BRANDS.values(), ())):
                flags.append("Link host mismatches sender domain")
                risk += 0.15

        audited.append({
            "url": clean,
            "host": host_base or host,
            "risk_score": round(min(1.0, risk), 3),
            "flags": flags,
            "suspicious": risk >= 0.35,
        })
    return audited


def _check_sender_brand_spoof(sender_email: str, display_name: str, subject: str, body: str) -> dict[str, Any]:
    email_clean = sender_email.strip().lower()
    local, _, domain = email_clean.partition("@")
    domain = domain.strip()
    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""

    spoofed_brand = None
    spoof_reason = ""
    sender_risk = 0.0

    if not domain or "." not in domain:
        sender_risk += 0.35
        spoof_reason = "Invalid or missing sender domain."
    else:
        if domain in DISPOSABLE_DOMAINS:
            sender_risk += 0.65
            spoof_reason = f"Disposable email provider ({domain})."
        if tld in SUSPICIOUS_TLDS:
            sender_risk += 0.30
            spoof_reason = (spoof_reason + f" High-risk TLD (.{tld}).").strip()

        # Check domain lookalike against trusted brands
        dom_sld = domain.split(".")[0]
        dom_norm = normalize_homoglyphs(domain.replace("-", "").replace(".", ""))
        for brand, official_domains in TRUSTED_BRANDS.items():
            is_official = domain in official_domains or any(domain.endswith("." + od) for od in official_domains)
            if is_official:
                continue
            # Case A: Brand name / homoglyph in untrusted domain (e.g., paypa1-support.com, amazon-kyc.xyz)
            if brand in domain or brand in dom_norm or handle_similarity(dom_sld, brand) >= 0.84:
                spoofed_brand = brand
                sender_risk = max(sender_risk, 0.82)
                spoof_reason = f"Sender domain '{domain}' impersonates trusted brand '{brand}'."
                break
            # Case B: Free Gmail/Yahoo pretending to be corporate brand in display_name or subject
            combined_claim = f"{display_name} {subject}".lower()
            if domain in FREE_EMAIL_DOMAINS and re.search(rf"\b{re.escape(brand)}\b", combined_claim):
                spoofed_brand = brand
                sender_risk = max(sender_risk, 0.72)
                spoof_reason = f"Free webmail ({domain}) claims to represent '{brand}'."
                break

    return {
        "local_part": local,
        "domain": domain,
        "is_free_provider": domain in FREE_EMAIL_DOMAINS,
        "is_disposable": domain in DISPOSABLE_DOMAINS,
        "dns_resolves": _check_domain_dns(domain) if domain else False,
        "spoofed_brand": spoofed_brand,
        "spoof_reason": spoof_reason,
        "sender_risk": round(min(1.0, sender_risk), 4),
    }


def analyze_email(
    model: TrapNetModel,
    sender_email: str = "",
    display_name: str = "",
    subject: str = "",
    body: str = "",
    raw_headers: str = "",
    screenshot_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Analyze an email (metadata/text + optional screenshot OCR) for phishing, fraud & spoofing."""
    ocr_lines: list[str] = []
    ocr_layouts: list[str] = []
    if screenshot_paths:
        for sp in screenshot_paths:
            parsed = parse_screenshot(sp, avatar_encoder=model.avatar_encoder)
            ocr_layouts.append(parsed.layout_type)
            raw_txt = [ln["text"] for ln in parsed.raw_ocr_lines if ln.get("text")]
            ocr_lines.extend(raw_txt)
            # Extract sender / subject hints if omitted by user
            joined_ocr = "\n".join(raw_txt)
            if not sender_email:
                em = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined_ocr)
                if em:
                    sender_email = em.group(0)
            if not subject:
                sm = re.search(r"(?:subject|re:|fwd:)\s*[:\-]?\s*(.+)", joined_ocr, re.I)
                if sm:
                    subject = sm.group(1).strip()[:120]
            if not body:
                body = "\n".join(raw_txt)

    full_text = "\n".join(p for p in (subject, body) if p).strip()
    sender_audit = _check_sender_brand_spoof(sender_email, display_name, subject, full_text)
    header_network_audit = inspect_email_headers_and_dns(raw_headers, sender_audit["domain"])
    image_forensics = extract_image_forensics(
        screenshot_paths or [],
        ocr_texts=[sender_email, display_name, full_text] + ocr_lines,
    )
    url_audits = _audit_email_urls(full_text, sender_audit["domain"])

    low = full_text.lower()
    urgency_hits = [pat for pat in URGENCY_PATTERNS if re.search(pat, low)]
    financial_hits = [pat for pat in FINANCIAL_BAIT_PATTERNS if re.search(pat, low)]

    urgency_score = min(1.0, len(urgency_hits) * 0.28)
    financial_score = min(1.0, len(financial_hits) * 0.30)

    # NLP / stylometry scoring using TrapNet's Sentence-BERT + stylometry
    stylo = text_stylometry(full_text) if full_text else np.zeros(10, dtype=np.float32)
    promo_stylo = float(min(1.0, stylo[7] * 1.3))
    nlp_bot_score = 0.0
    if full_text:
        sents = [s.strip() for s in re.split(r"[\r\n.!?]+", full_text) if len(s.strip()) >= 8][:10]
        if sents:
            pred = model.nlp.predict_comments(sents, [sender_audit["local_part"] or "sender"] * len(sents), ["e"] * len(sents), ["email"] * len(sents))
            nlp_bot_score = float(np.mean(pred["scores"]))

    max_url_risk = max((u["risk_score"] for u in url_audits), default=0.0)
    content_fraud_score = float(np.clip(0.42 * urgency_score + 0.38 * financial_score + 0.20 * max(promo_stylo, nlp_bot_score), 0.0, 1.0))

    overall_risk = float(
        np.clip(
            0.36 * sender_audit["sender_risk"]
            + 0.34 * content_fraud_score
            + 0.30 * max_url_risk,
            0.0,
            1.0,
        )
    )
    # Escalate clearly when strong single-signal phishing is present
    if sender_audit["spoofed_brand"] and (urgency_hits or financial_hits or max_url_risk >= 0.45):
        overall_risk = max(overall_risk, 0.88)
    elif len(urgency_hits) >= 2 and max_url_risk >= 0.45:
        overall_risk = max(overall_risk, 0.82)
    elif len(financial_hits) >= 2 and (sender_audit["is_free_provider"] or max_url_risk >= 0.30):
        overall_risk = max(overall_risk, 0.78)

    insufficient = not (sender_email.strip() or subject.strip() or body.strip() or screenshot_paths)
    if insufficient:
        safety = "UNVERIFIED"
        quality = "INSUFFICIENT DATA"
        threat_type = "UNKNOWN"
    elif overall_risk >= 0.65:
        safety = "UNSAFE"
        quality = "FRAUD / PHISHING"
        if sender_audit["spoofed_brand"]:
            threat_type = f"BRAND IMPERSONATOR ({sender_audit['spoofed_brand'].upper()})"
        elif financial_hits:
            threat_type = "FINANCIAL / BEC SCAM"
        else:
            threat_type = "CREDENTIAL PHISHING"
    elif overall_risk >= 0.35:
        safety = "CAUTION"
        quality = "SUSPICIOUS"
        threat_type = "POSSIBLE PHISH / SPAM"
    else:
        safety = "SAFE"
        quality = "LEGITIMATE"
        threat_type = "VERIFIED / BENIGN SENDER"

    findings: list[str] = []
    if sender_audit["spoof_reason"]:
        findings.append(sender_audit["spoof_reason"])
    elif sender_audit["domain"]:
        findings.append(f"Sender domain '{sender_audit['domain']}' has no brand lookalike match (DNS active: {sender_audit['dns_resolves']}).")
    if header_network_audit["auth_results"].get("spf") == "fail" or header_network_audit["auth_results"].get("dmarc") == "fail":
        findings.append("Email authentication FAILED (SPF/DMARC fail in pasted headers — likely spoofed sender).")
    if header_network_audit["relay_ips"]:
        findings.append(f"Extracted {len(header_network_audit['relay_ips'])} SMTP relay IP(s) from pasted headers.")
    if urgency_hits:
        findings.append(f"Detected {len(urgency_hits)} urgency/account-lock coercion signal(s) in subject/body.")
    if financial_hits:
        findings.append(f"Detected {len(financial_hits)} financial/prize/crypto bait signal(s).")
    if url_audits:
        susp_urls = sum(1 for u in url_audits if u["suspicious"])
        findings.append(f"Audited {len(url_audits)} embedded link(s): {susp_urls} flagged suspicious.")
    if not findings:
        findings.append("No phishing urgency, brand spoofing, or suspicious URLs detected.")

    return {
        "sender_email": sender_email or "(extracted / none)",
        "display_name": display_name or sender_audit["local_part"] or "Unknown Sender",
        "subject": subject or "(No subject)",
        "verdict": {
            "safety": safety,
            "quality": quality,
            "threat_type": threat_type,
            "risk_score": round(overall_risk, 4),
        },
        "sender_audit": sender_audit,
        "header_network_audit": header_network_audit,
        "image_forensics": image_forensics,
        "content_signals": {
            "urgency_hits": len(urgency_hits),
            "financial_bait_hits": len(financial_hits),
            "content_fraud_score": round(content_fraud_score, 4),
            "nlp_template_score": round(nlp_bot_score, 4),
        },
        "urls_audited": url_audits,
        "ocr_layouts_used": ocr_layouts,
        "findings": findings,
    }


def list_email_presets() -> list[dict[str, Any]]:
    """Curated phishing, BEC scam, and legitimate email test cases (plus synthetic dataset rows)."""
    presets = [
        {
            "label": "PayPal Lookalike Phish",
            "tag": "UNSAFE / BRAND SPOOF",
            "sender_email": "security-alert@paypa1-verify.xyz",
            "display_name": "PayPal Security Team",
            "subject": "URGENT: Your account is suspended within 24 hours",
            "body": "Action required immediately. Unauthorized login detected. Verify your identity and confirm your password at http://paypa1-verify.xyz/login to prevent account lock.",
        },
        {
            "label": "Fake Bank KYC Scam",
            "tag": "UNSAFE / FINANCIAL SCAM",
            "sender_email": "hdfc.kyc.update99@gmail.com",
            "display_name": "HDFC KYC Verification Desk",
            "subject": "Final Warning: Verify your KYC & OTP now",
            "body": "Your banking access will be suspended in 24 hours. Click http://bit.ly/hdfc-kyc-claim and submit your OTP and CVV immediately.",
        },
        {
            "label": "Crypto Airdrop Fraud",
            "tag": "UNSAFE / CRYPTO PHISH",
            "sender_email": "rewards@binance-airdrop-bonus.top",
            "display_name": "Binance Rewards",
            "subject": "Congratulations! Claim free crypto airdrop bonus",
            "body": "You won 2.5 ETH bonus! Connect your wallet seed phrase at http://192.168.45.10/claim to withdraw reward today.",
        },
        {
            "label": "Legitimate GitHub Notice",
            "tag": "SAFE / LEGITIMATE",
            "sender_email": "notifications@github.com",
            "display_name": "GitHub",
            "subject": "[LobhasKul/TrapNet] Docker & Pytest CI Run Passed",
            "body": "All checks have passed for commit 9b9d9c5 on branch main. View full logs at https://github.com/LobhasKul/TrapNet/actions",
        },
    ]
    em_csv = ROOT / "TrapNet_CrossPlatform" / "email" / "emails.csv"
    if em_csv.exists():
        df = pd.read_csv(em_csv, keep_default_na=False)
        for _, row in df.head(1).iterrows():
            presets.append({
                "label": f"Dataset Email ({row['email_id']})",
                "tag": "FRAUD SAMPLE" if int(row["is_fraud"]) == 1 else "SAFE SAMPLE",
                "sender_email": str(row["sender_email"]),
                "display_name": str(row["display_name"]),
                "subject": str(row["subject"]),
                "body": str(row["body"]),
            })
    return presets
