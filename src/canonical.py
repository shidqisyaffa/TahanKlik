"""Canonical URL representation and v2 feature extraction shared by training and runtime.

Ensures training data (Common Crawl SURT keys, CrUX origins, Phishing.Database, PhiUSIIL)
and runtime inputs produce the exact same lowercase, schemeless, www-stripped, fragment-free,
trailing-slash-stripped, query-sorted form, with only &amp; unescaped to &.

For Group C public hosting hosts, platform names are masked to "hosting" so the model does
not memorize individual hosting platform suffixes (C4).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import tldextract

from src.features import BRAND_KEYWORDS, RISKY_EXTENSIONS, SUSPICIOUS_KEYWORDS, url_parts
from src.rules import GROUP_C_DOMAINS, GROUP_C_HOSTS, classify_host

_EXTRACT_PRIV = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)
_AMP_ENTITY_RE = re.compile(r"&amp;", re.IGNORECASE)
_PCT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_HEX_RUN_RE = re.compile(r"(?:0x)?[0-9a-fA-F]{16,}")
_LOGIN_RE = re.compile(
    r"(?:^|[/?#&._\-])(login|signin|sign-in|log-in|masuk|akun|account|accounts|sso|oauth|auth|daftar|register|signup|myaccount)(?:[/?#&._\-]|$)",
    re.IGNORECASE,
)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _sort_query(q: str) -> str:
    if not q:
        return ""
    parts = [tok.lower() for tok in q.split("&") if tok]
    parts.sort()
    return "&".join(parts)


def mask_hosting_platform(host_nowww: str, p_suffix: str, p_rd: str) -> tuple[str, str]:
    """Return (masked_host, platform_name) for Group C public hosting hosts."""
    h = host_nowww.lower()
    # Check explicit Group C hosts first (e.g., storage.googleapis.com, storage.cloud.google.com).
    for gh in GROUP_C_HOSTS:
        if h == gh:
            return "hosting", gh
        if h.endswith("." + gh):
            return h[: -(len(gh) + 1)] + ".hosting", gh
    # Check explicit Group C domain suffixes (longest first for specificity).
    for gd in sorted(GROUP_C_DOMAINS, key=len, reverse=True):
        if h == gd:
            return "hosting", gd
        if h.endswith("." + gd):
            return h[: -(len(gd) + 1)] + ".hosting", gd
    # Private PSL suffix fallback.
    ext_p = _EXTRACT_PRIV(h)
    priv = (ext_p.suffix or "").lower()
    if priv and priv != (p_suffix or "").lower():
        if h == priv:
            return "hosting", priv
        if h.endswith("." + priv):
            return h[: -(len(priv) + 1)] + ".hosting", priv
    plat = (p_rd or p_suffix or h).lower()
    if h == plat:
        return "hosting", plat
    if h.endswith("." + plat):
        return h[: -(len(plat) + 1)] + ".hosting", plat
    return "hosting", plat


def canonicalize_url(raw_url: str) -> dict | None:
    """Parse and canonicalize one URL string identically for training and runtime."""
    if not isinstance(raw_url, str):
        return None
    # Only unescape &amp; -> & (avoid html.unescape mangling semicolon-less params like &region=, &copy=, &lang=, &sect=).
    unescaped = _AMP_ENTITY_RE.sub("&", raw_url.strip())
    if not unescaped:
        return None
    p = url_parts(unescaped)
    if p.parse_error or not p.host_nowww:
        return None
    host = p.host_nowww.lower()
    path = (p.path or "").lower().rstrip("/")
    query = _sort_query(p.query)
    canon = host + path + (f"?{query}" if query else "")
    grp = classify_host(p)
    is_c = int(grp == "C")
    raw_tld = (p.suffix or "").lower()
    if is_c:
        masked_host, platform = mask_hosting_platform(host, raw_tld, p.registered_domain)
        tld_model = "hosting"
        group_key = f"C:{host}"
        # Count subdomains relative to user site root (e.g. "user.hosting" -> 0 sub, "a.user.hosting" -> 1 sub)
        mh_labels = [x for x in masked_host.split(".") if x]
        sub_count = max(0, len(mh_labels) - 2) if masked_host != "hosting" else 0
        domain_len = len(mh_labels[-2]) if len(mh_labels) >= 2 else len(masked_host)
    else:
        masked_host = host
        platform = ""
        tld_model = raw_tld
        group_key = f"D:{(p.registered_domain or host).lower()}"
        sub_count = len([x for x in p.subdomain.split(".") if x]) if p.subdomain else 0
        domain_len = len(p.domain)

    is_id_tld = int(raw_tld == "id" or raw_tld.endswith(".id"))
    is_login = int(bool(_LOGIN_RE.search(canon)))
    has_path = int(bool(path))
    path_depth = len([seg for seg in path.split("/") if seg]) if path else 0
    has_query = int(bool(query))
    norm_len = len(canon)
    return {
        "url": unescaped,
        "canon": canon,
        "host_nowww": host,
        "masked_host": masked_host,
        "path": path,
        "query": query,
        "group": grp,
        "is_c": is_c,
        "platform": platform,
        "group_key": group_key,
        "registered_domain": (p.registered_domain or "").lower(),
        "raw_tld": raw_tld,
        "tld_model": tld_model,
        "is_id_tld": is_id_tld,
        "is_login": is_login,
        "has_path": has_path,
        "path_depth": path_depth,
        "has_query": has_query,
        "has_sub": int(sub_count >= 1),
        "host_num_subdomains": sub_count,
        "domain_len": domain_len,
        "is_ip": int(p.is_ip),
        "is_ipv6": int(p.is_ipv6),
        "is_obfuscated_ip": int(p.is_obfuscated_ip),
        "norm_len": norm_len,
        "host_for_ngram": masked_host,
        "path_for_ngram": path + (f"?{query}" if query else ""),
    }


def extract_v2_features(c: dict) -> dict:
    """Extract canonical host-only AND full-URL features (NO scheme, NO www., NO trailing /, NO platform name)."""
    mh = c["masked_host"]
    path = c["path"]
    query = c["query"]
    canon = c["masked_host"] + path + (f"?{query}" if query else "")
    mhl = max(len(mh), 1)
    cl = max(len(canon), 1)
    mh_digits = sum(ch.isdigit() for ch in mh)
    c_digits = sum(ch.isdigit() for ch in canon)
    c_special = sum(not ch.isalnum() for ch in canon)
    path_segs = [s for s in path.split("/") if s]
    max_seg = max((len(s) for s in path_segs), default=0)
    rest = path + (f"?{query}" if query else "")
    return {
        # Host features (platform-masked for Group C)
        "host_length": len(mh),
        "host_num_dots": mh.count("."),
        "host_num_hyphens": mh.count("-"),
        "host_num_digits": mh_digits,
        "host_digit_ratio": mh_digits / mhl,
        "host_entropy": _entropy(mh),
        "host_num_subdomains": c["host_num_subdomains"],
        "host_max_label_length": max((len(x) for x in mh.split(".")), default=0),
        "host_is_ip": c["is_ip"],
        "host_is_ipv6": c["is_ipv6"],
        "host_is_obfuscated_ip": c["is_obfuscated_ip"],
        "host_has_punycode": int("xn--" in mh),
        "host_non_ascii": int(not mh.isascii()),
        "host_domain_length": c["domain_len"],
        "host_suspicious_keyword_count": sum(1 for w in SUSPICIOUS_KEYWORDS if w in mh),
        "host_brand_keyword_count": sum(1 for w in BRAND_KEYWORDS if w in mh),
        # Full-URL canonical features (no scheme, no www, no trailing slash, sorted query)
        "url_length": len(canon),
        "url_num_dots": canon.count("."),
        "url_num_hyphens": canon.count("-"),
        "url_num_underscores": canon.count("_"),
        "url_num_slashes": canon.count("/"),
        "url_num_question": canon.count("?"),
        "url_num_equals": canon.count("="),
        "url_num_ampersand": canon.count("&"),
        "url_num_at": canon.count("@"),
        "url_num_percent": canon.count("%"),
        "url_num_digits": c_digits,
        "url_digit_ratio": c_digits / cl,
        "url_num_special": c_special,
        "url_special_ratio": c_special / cl,
        "url_entropy": _entropy(canon),
        "url_num_pct_encoded": len(_PCT_RE.findall(canon)),
        "url_has_hex_run": int(bool(_HEX_RUN_RE.search(canon))),
        "path_length": len(path),
        "path_depth": c["path_depth"],
        "path_max_seg_length": max_seg,
        "path_query_length": len(query),
        "path_num_params": len([x for x in query.split("&") if x]) if query else 0,
        "path_has_risky_extension": int(path.endswith(RISKY_EXTENSIONS)),
        "path_suspicious_keyword_count": sum(1 for w in SUSPICIOUS_KEYWORDS if w in rest),
        "path_brand_keyword_count": sum(1 for w in BRAND_KEYWORDS if w in rest),
        # Categorical TLD (Group C -> "hosting")
        "tld": c["tld_model"],
    }


V2_HOST_NUMERIC: tuple[str, ...] = (
    "host_length", "host_num_dots", "host_num_hyphens", "host_num_digits",
    "host_digit_ratio", "host_entropy", "host_num_subdomains",
    "host_max_label_length", "host_is_ip", "host_is_ipv6",
    "host_is_obfuscated_ip", "host_has_punycode", "host_non_ascii",
    "host_domain_length", "host_suspicious_keyword_count",
    "host_brand_keyword_count",
)
V2_FULL_NUMERIC: tuple[str, ...] = V2_HOST_NUMERIC + (
    "url_length", "url_num_dots", "url_num_hyphens", "url_num_underscores",
    "url_num_slashes", "url_num_question", "url_num_equals", "url_num_ampersand",
    "url_num_at", "url_num_percent", "url_num_digits", "url_digit_ratio",
    "url_num_special", "url_special_ratio", "url_entropy",
    "url_num_pct_encoded", "url_has_hex_run",
    "path_length", "path_depth", "path_max_seg_length",
    "path_query_length", "path_num_params", "path_has_risky_extension",
    "path_suspicious_keyword_count", "path_brand_keyword_count",
)


def threshold_group(c: dict) -> str:
    """Exact same 3-way partition used during v3 training: group_c, group_d_homepage, group_d_path."""
    if c["is_c"]:
        return "group_c"
    if c["has_path"] == 0 and c["has_query"] == 0:
        return "group_d_homepage"
    return "group_d_path"
