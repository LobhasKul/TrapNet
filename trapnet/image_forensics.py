"""Forensic metadata, EXIF, locale/timezone, and email-header network inspection utilities for TrapNet.

Design boundaries (honest technical and privacy guarantees):
- Screenshots never embed a user's MAC address, and social platforms strip client IPs & EXIF GPS on CDN upload.
- When analyzing raw image uploads, this module extracts any genuinely present EXIF camera/software/GPS tags,
  SHA-256 & perceptual dHash fingerprints, and OCR locale/currency/timestamp clues.
- When analyzing raw email headers, this module parses SMTP Received relay hop IPs, SPF/DKIM/DMARC auth tags,
  and live public DNS mail-host IP resolution (never attempting covert client tracking).
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
from pathlib import Path
from typing import Any

import httpx
from PIL import ExifTags, Image

_EXIF_TAGS = ExifTags.TAGS
_GPS_TAGS = ExifTags.GPSTAGS

_COUNTRY_PREFIXES: tuple[tuple[str, str], ...] = (
    (r"(?<!\d)\+91[-\s]?\d{5,10}", "+91 (India)"),
    (r"(?<!\d)\+1[-\s]?\(?\d{3}\)?[-\s]?\d{3}[-\s]?\d{4}", "+1 (US/Canada)"),
    (r"(?<!\d)\+44[-\s]?\d{7,10}", "+44 (UK)"),
    (r"(?<!\d)\+971[-\s]?\d{6,9}", "+971 (UAE)"),
    (r"(?<!\d)\+65[-\s]?\d{7,8}", "+65 (Singapore)"),
    (r"(?<!\d)\+61[-\s]?\d{7,9}", "+61 (Australia)"),
)

_CURRENCY_CLUES: tuple[tuple[str, str], ...] = (
    (r"₹|\bINR\b|\bRs\.?\s*\d|\bUPI\b|\bPaytm\b|\bHDFC\b|\bSBI\b|\bICICI\b", "INR / UPI / Banking"),
    (r"\$\s*\d|\bUSD\b", "USD / $"),
    (r"€\s*\d|\bEUR\b", "Europe (EUR / €)"),
    (r"£\s*\d|\bGBP\b", "UK (GBP / £)"),
    (r"\bAED\b", "UAE (AED)"),
)

_PLACE_CLUES: tuple[tuple[str, str, str], ...] = (
    (r"\b(?:mumbai|bombay|pune|delhi|new delhi|bengaluru|bangalore|hyderabad|chennai|kolkata|ahmedabad|jaipur|india)\b", "India", "City/Country mention"),
    (r"\b(?:new york|nyc|los angeles|san francisco|chicago|seattle|austin|usa|united states)\b", "United States", "City/Country mention"),
    (r"\b(?:london|manchester|birmingham|uk|united kingdom)\b", "United Kingdom", "City/Country mention"),
    (r"\b(?:dubai|abu dhabi|uae)\b", "UAE", "City/Country mention"),
    (r"\b(?:singapore|toronto|vancouver|sydney|melbourne|berlin|paris|tokyo)\b", "International hub", "City mention"),
)

_TZ_CLUES: tuple[tuple[str, str], ...] = (
    (r"\b(?:IST|UTC\+0?5:?30)\b", "IST (UTC+05:30)"),
    (r"\b(?:EST|EDT|PST|PDT|CST)\b", "North America TZ"),
    (r"\b(?:GMT|BST|UTC|CET)\b", "Europe / UTC TZ"),
    (r"\bGST\b", "Gulf TZ (UTC+04:00)"),
)

PRIVACY_AND_NETWORK_BOUNDS: list[dict[str, str]] = [
    {
        "signal": "IP Address",
        "extractable": "Email headers & domains only",
        "detail": "Social screenshots never contain the poster's IP (platforms serve via CDN). Pasted SMTP headers and suspicious links CAN expose relay server IPs & DNS hosts.",
    },
    {
        "signal": "MAC Address",
        "extractable": "No (never over web/images)",
        "detail": "Hardware MAC addresses stay on the sender's local Wi-Fi/LAN hop and are never present in screenshots, profile URLs, or emails.",
    },
    {
        "signal": "GPS / Device Origin",
        "extractable": "Raw EXIF + Locale clues",
        "detail": "EXIF Camera/Software/GPS is extracted if intact on raw files (otherwise scrubbed by social apps). OCR phone codes (+91/+1), currencies & timestamps still reveal region/timezone.",
    },
]


def _compute_dhash(img: Image.Image) -> str:
    """Compute a 64-bit perceptual difference hash (16-char hex) for near-duplicate matching."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for row in range(8):
        off = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
    return f"{bits:016x}"


def _rat_to_float(val: Any) -> float:
    """Convert a Pillow EXIF rational or numeric tuple element into float."""
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            return float(val.numerator) / float(val.denominator or 1)
        if isinstance(val, (tuple, list)) and len(val) == 2:
            return float(val[0]) / float(val[1] or 1)
        return float(val)
    except Exception:
        return 0.0


def _parse_gps_ifd(gps_ifd: Any) -> dict[str, float] | None:
    """Decode EXIF GPSInfo IFD dictionary into decimal latitude/longitude if valid."""
    if not isinstance(gps_ifd, dict):
        return None
    named = {_GPS_TAGS.get(k, str(k)): v for k, v in gps_ifd.items()}
    lat_dms = named.get("GPSLatitude")
    lon_dms = named.get("GPSLongitude")
    if not lat_dms or not lon_dms or len(lat_dms) < 3 or len(lon_dms) < 3:
        return None

    lat = _rat_to_float(lat_dms[0]) + _rat_to_float(lat_dms[1]) / 60.0 + _rat_to_float(lat_dms[2]) / 3600.0
    lon = _rat_to_float(lon_dms[0]) + _rat_to_float(lon_dms[1]) / 60.0 + _rat_to_float(lon_dms[2]) / 3600.0
    if str(named.get("GPSLatitudeRef", "N")).upper().startswith("S"):
        lat = -lat
    if str(named.get("GPSLongitudeRef", "E")).upper().startswith("W"):
        lon = -lon
    if abs(lat) > 90.0 or abs(lon) > 180.0 or (lat == 0.0 and lon == 0.0):
        return None
    return {"lat": round(lat, 6), "lon": round(lon, 6)}


def inspect_single_image(path: Path, display_name: str | None = None) -> dict[str, Any]:
    """Inspect a single image file for hashes, dimensions, EXIF software/device tags, and GPS."""
    raw_bytes = path.read_bytes()
    sha256_short = hashlib.sha256(raw_bytes).hexdigest()[:16]

    with Image.open(path) as img:
        width, height = img.size
        fmt = str(img.format or path.suffix.lstrip(".")).upper()
        dhash = _compute_dhash(img)
        exif = img.getexif()

        tag_map: dict[str, Any] = {}
        gps_coords: dict[str, float] | None = None
        if exif:
            for tid, val in exif.items():
                name = _EXIF_TAGS.get(tid, str(tid))
                if name == "GPSInfo":
                    gps_coords = _parse_gps_ifd(val)
                elif isinstance(val, (str, int, float)):
                    tag_map[name] = str(val).strip()
            try:
                gps_sub = exif.get_ifd(0x8825)
                if gps_sub and gps_coords is None:
                    gps_coords = _parse_gps_ifd(gps_sub)
            except Exception:
                pass

    make = tag_map.get("Make", "")
    model = tag_map.get("Model", "")
    device = f"{make} {model}".strip() or None
    software = tag_map.get("Software") or None
    captured_at = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime") or None
    exif_present = bool(device or software or captured_at or gps_coords)

    return {
        "filename": display_name or path.name,
        "format": fmt,
        "dimensions": f"{width}x{height}",
        "bytes": len(raw_bytes),
        "sha256_short": sha256_short,
        "dhash": dhash,
        "exif_present": exif_present,
        "device": device,
        "software": software,
        "captured_at": captured_at,
        "gps_coordinates": gps_coords,
        "gps_status": (
            f"GPS found: {gps_coords['lat']}, {gps_coords['lon']}"
            if gps_coords
            else "No EXIF GPS embedded (stripped by social platform / OS screenshot)"
        ),
    }


def extract_locale_clues(ocr_texts: list[str]) -> dict[str, Any]:
    """Extract location mentions, phone prefixes, currencies, scripts, timezones, and timestamps."""
    combined = "\n".join(t for t in ocr_texts if t)
    phones = [label for pat, label in _COUNTRY_PREFIXES if re.search(pat, combined, re.I)]
    currencies = [label for pat, label in _CURRENCY_CLUES if re.search(pat, combined, re.I)]
    times = sorted(set(re.findall(r"\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?\b", combined)))[:12]

    location_clues: list[str] = []
    inferred_countries: list[str] = []
    for pat, country, kind in _PLACE_CLUES:
        hits = sorted({m.group(0).strip() for m in re.finditer(pat, combined, re.I)})
        if hits:
            location_clues.append(f"{', '.join(hits[:4])} ({country} · {kind})")
            if country not in inferred_countries:
                inferred_countries.append(country)

    tz_hits = [label for pat, label in _TZ_CLUES if re.search(pat, combined)]
    if re.search(r"[\u0900-\u097F]", combined):
        location_clues.append("Devanagari / Hindi script")
        if "India" not in inferred_countries:
            inferred_countries.append("India")
    if re.search(r"[\u0600-\u06FF]", combined):
        location_clues.append("Arabic script")

    for p in phones:
        location_clues.append(f"Phone code {p}")
    for c in currencies:
        if "INR" in c or "UPI" in c or "Banking" in c:
            location_clues.append(c)
            if "India" not in inferred_countries:
                inferred_countries.append("India")
        elif "UK" in c and "United Kingdom" not in inferred_countries:
            inferred_countries.append("United Kingdom")
        elif "UAE" in c and "UAE" not in inferred_countries:
            inferred_countries.append("UAE")
    for tz in tz_hits:
        location_clues.append(f"Timezone: {tz}")

    inferred_region = (
        f"{', '.join(inferred_countries[:3])} (via {', '.join(location_clues[:2] or currencies[:2])})"
        if inferred_countries
        else ("Region clues: " + ", ".join(location_clues[:3]) if location_clues else "No explicit city, country, GPS, or phone locale found")
    )
    return {
        "phone_country_clues": phones,
        "currency_locale_clues": currencies,
        "timestamp_clues": times,
        "location_clues": location_clues,
        "inferred_region": inferred_region,
    }


def extract_image_forensics(
    paths: list[Path],
    filenames: list[str] | None = None,
    ocr_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Build combined EXIF, cryptographic/perceptual hash, locale, and privacy-scope report."""
    files_info: list[dict[str, Any]] = []
    for i, p in enumerate(paths):
        if not p.exists():
            continue
        disp = filenames[i] if filenames and i < len(filenames) else p.name
        try:
            files_info.append(inspect_single_image(p, display_name=disp))
        except Exception as exc:
            files_info.append({"filename": disp, "error": str(exc), "exif_present": False})

    locale = extract_locale_clues(ocr_texts or [])
    return {
        "files": files_info,
        "locale_clues": locale,
        "privacy_bounds": PRIVACY_AND_NETWORK_BOUNDS,
    }


def inspect_email_headers_and_dns(raw_headers: str, sender_domain: str) -> dict[str, Any]:
    """Parse SMTP Received relay IPs & SPF/DKIM/DMARC auth tags plus sender domain DNS A records."""
    hdr = raw_headers or ""
    found_ips: list[dict[str, Any]] = []
    seen_ip: set[str] = set()

    for m in re.finditer(r"\b((?:\d{1,3}\.){3}\d{1,3})\b", hdr):
        ip_str = m.group(1)
        if ip_str in seen_ip:
            continue
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        seen_ip.add(ip_str)
        scope = "private/internal" if (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved) else "public_relay"
        found_ips.append({"ip": ip_str, "scope": scope})

    auth: dict[str, str] = {}
    for proto in ("spf", "dkim", "dmarc"):
        am = re.search(rf"\b{proto}=(pass|fail|softfail|neutral|temperror|permerror|none)\b", hdr, re.I)
        auth[proto] = am.group(1).lower() if am else "not_provided"

    ret_m = re.search(r"^Return-Path:\s*<?([^\s<>]+)>?", hdr, re.I | re.M)
    return_path = ret_m.group(1) if ret_m else ""
    orig_m = re.search(r"^X-Originating-IP:\s*\[?([0-9a-fA-F.:]+)\]?", hdr, re.I | re.M)
    x_orig_ip = orig_m.group(1) if orig_m else ""

    resolved_ips: list[str] = []
    if sender_domain and "." in sender_domain:
        try:
            infos = socket.getaddrinfo(sender_domain, None, proto=socket.IPPROTO_TCP)
            resolved_ips = sorted({str(info[4][0]) for info in infos})[:6]
        except Exception:
            resolved_ips = []

    server_geolocation: list[dict[str, str]] = []
    candidate_geo_ips = [ip for ip in resolved_ips if ":" not in ip][:1] + [
        r["ip"] for r in found_ips if r["scope"] == "public_relay"
    ][:2]
    for gip in dict.fromkeys(candidate_geo_ips):
        try:
            ip_obj = ipaddress.ip_address(gip)
            if not ip_obj.is_global:
                continue
            resp = httpx.get(f"https://ipwho.is/{gip}", timeout=2.0)
            if resp.status_code == 200:
                gj = resp.json()
                if gj.get("success", True):
                    loc = ", ".join(p for p in (gj.get("city"), gj.get("region"), gj.get("country")) if p)
                    isp = str((gj.get("connection") or {}).get("isp") or gj.get("org") or "")
                    if loc or isp:
                        server_geolocation.append({"ip": gip, "location": loc or "Unknown", "isp": isp or "—"})
        except Exception:
            continue

    return {
        "headers_provided": bool(hdr.strip()),
        "relay_ips": found_ips[:12],
        "x_originating_ip": x_orig_ip,
        "return_path": return_path,
        "auth_results": auth,
        "sender_domain_resolved_ips": resolved_ips,
        "server_geolocation": server_geolocation,
    }
