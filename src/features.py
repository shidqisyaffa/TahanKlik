"""M3 - URL feature extraction.

One function, `extract_features(url) -> dict`, used by BOTH training and the app.
It only inspects the URL string: it never resolves, fetches or visits anything,
and it never logs or stores the input.

Feature groups (prefix = group):
    url_*   computed on the whole URL string
    host_*  computed on the hostname with a leading "www." removed (reason:
            the training data's legitimate URLs are all https://www.<host>, so the
            ML model is restricted to host features and the "www." prefix is dropped
            to avoid that shortcut)
    path_*  computed on path / query / fragment
    tld     public suffix as a string (categorical; encoded later by the model)
    parse_error  1 if the string could not be parsed; all other features are then
                 best-effort (string-level counts still filled in)

`url_parts(url)` exposes the parsed pieces (host, registered domain, path, ...) that
`extract_features` is computed from, so the rule engine reuses the exact same parsing.

Malformed input never raises.
"""
from __future__ import annotations

import ipaddress
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

# Costly checks run on at most this many characters; url_length always reports the
# true length. Keeps a 1 MB pasted string from slowing the app down.
MAX_ANALYZE_LEN = 4096

# Offline: bundled Public Suffix List snapshot, never fetched (no network at all).
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

SUSPICIOUS_KEYWORDS = (
    "login", "log-in", "signin", "sign-in", "logon", "verify", "verification",
    "account", "update", "secure", "security", "banking", "confirm", "password",
    "passwd", "credential", "webscr", "wallet", "billing", "suspend", "unlock",
    "authenticate", "auth", "recover", "restore", "invoice", "support", "alert",
    "bonus", "free", "gift", "prize", "claim", "validation", "authorize",
)
BRAND_KEYWORDS = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "onedrive",
    "google", "gmail", "amazon", "netflix", "facebook", "instagram", "whatsapp",
    "linkedin", "dropbox", "docusign", "adobe", "chase", "wellsfargo", "bankofamerica",
    "dhl", "fedex", "usps", "ebay", "steam", "binance", "coinbase", "metamask",
)
RISKY_EXTENSIONS = (".php", ".html", ".htm", ".asp", ".aspx", ".jsp", ".cgi",
                    ".exe", ".zip", ".apk", ".scr", ".js")

_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_UNSUPPORTED_SCHEME_NO_SLASH_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+\-]*):(?!\d+(?:[/?#]|$))")
_DEFANG_SCHEME_RE = re.compile(r"(?i)\bhxxp(s?)(://)")
_BAD_LABEL_CHARS_RE = re.compile(r"[\s<>\"'\\;!?*,\[\]{}()^`|~$@:&=+]")
_INVISIBLE_HOST_RE = re.compile(r"[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_PCT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_HEX_RUN_RE = re.compile(r"(?:0x)?[0-9a-fA-F]{16,}")
_HEX_ESCAPE_RE = re.compile(r"\\x[0-9a-fA-F]{2}|&#x?[0-9a-fA-F]+;")

# Actual private, loopback, link-local, unspecified, CGNAT, multicast, reserved ranges.
# RFC 5737 / RFC 3849 documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24,
# 2001:db8::/32) are intentionally NOT listed here so built-in ethical example URLs remain testable.
_NON_PUBLIC_V4 = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
    "172.16.0.0/12", "192.168.0.0/16", "224.0.0.0/4", "240.0.0.0/4",
))
_NON_PUBLIC_V6 = tuple(ipaddress.ip_network(n) for n in (
    "::/128", "::1/128", "fc00::/7", "fe80::/10", "ff00::/8",
))
_RESERVED_EXAMPLE_TLDS = frozenset({"example"})
_COMMON_EMAIL_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.id", "outlook.com", "hotmail.com",
    "live.com", "icloud.com", "ymail.com", "proton.me", "protonmail.com", "rocketmail.com",
    "mail.com", "aol.com", "zoho.com", "gmx.com",
})
_BRAND_DOMAINS_CACHE: frozenset[str] = frozenset(
    d.lower()
    for doms in json.loads(Path(__file__).with_name("brands.json").read_text(encoding="utf-8"))["brands"].values()
    for d in doms
)

FEATURE_DEFAULTS: dict[str, float | int | str] = {
    # whole URL
    "url_length": 0, "url_has_scheme": 0, "url_is_https": 0,
    "url_num_dots": 0, "url_num_hyphens": 0, "url_num_underscores": 0,
    "url_num_slashes": 0, "url_num_question": 0, "url_num_equals": 0,
    "url_num_ampersand": 0, "url_num_at": 0, "url_num_percent": 0,
    "url_num_tilde": 0, "url_num_digits": 0, "url_digit_ratio": 0.0,
    "url_num_special": 0, "url_special_ratio": 0.0, "url_entropy": 0.0,
    "url_has_whitespace": 0, "url_has_at_in_netloc": 0, "url_num_pct_encoded": 0,
    "url_has_hex_run": 0, "url_has_hex_escape": 0, "url_has_double_slash_redirect": 0,
    "url_suspicious_keyword_count": 0, "url_brand_keyword_count": 0,
    "url_has_port": 0, "url_is_truncated": 0,
    # host (leading "www." removed)
    "host_length": 0, "host_num_dots": 0, "host_num_hyphens": 0, "host_num_digits": 0,
    "host_digit_ratio": 0.0, "host_entropy": 0.0, "host_num_subdomains": 0,
    "host_max_label_length": 0, "host_is_ip": 0, "host_is_ipv6": 0,
    "host_is_obfuscated_ip": 0, "host_has_punycode": 0, "host_non_ascii": 0,
    "host_domain_length": 0, "host_tld_length": 0, "host_tld_known": 0,
    "host_suspicious_keyword_count": 0, "host_brand_keyword_count": 0,
    # path / query / fragment
    "path_length": 0, "path_depth": 0, "path_query_length": 0, "path_num_params": 0,
    "path_fragment_length": 0, "path_has_risky_extension": 0,
    "path_suspicious_keyword_count": 0, "path_brand_keyword_count": 0,
    # categorical + status
    "tld": "", "parse_error": 0,
}
FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_DEFAULTS)
HOST_FEATURES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n.startswith("host_")) + ("tld",)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _count_keywords(text: str, words: tuple[str, ...]) -> int:
    """Number of distinct keywords occurring in text (case-insensitive substring)."""
    t = text.lower()
    return sum(1 for w in words if w in t)


def normalize_input(raw: str) -> str:
    """Refang safe text forms (hxxp(s)://, [.]), normalize '\\' to '/' before '?' or '#',
    and strip invisible characters (zero-width, soft hyphen, bidi controls) from the host."""
    s = _DEFANG_SCHEME_RE.sub(r"http\1\2", raw.strip())
    s = s.replace("[.]", ".")
    # Browsers treat backslash as forward slash in http/https URL authority/path (before ? or #).
    cut = len(s)
    for sep in ("?", "#"):
        idx = s.find(sep)
        if idx != -1 and idx < cut:
            cut = idx
    s = s[:cut].replace("\\", "/") + s[cut:]
    # Strip invisible characters from the authority/host span only.
    m = _SCHEME_RE.match(s)
    start = m.end() if m else (2 if s.startswith("//") else 0)
    end = len(s)
    for sep in ("/", "?", "#"):
        idx = s.find(sep, start)
        if idx != -1 and idx < end:
            end = idx
    return s[:start] + _INVISIBLE_HOST_RE.sub("", s[start:end]) + s[end:]


def _parse_obfuscated_ipv4_addr(host: str) -> ipaddress.IPv4Address | None:
    """Return IPv4Address for non-dotted-decimal forms (3232235521, 0xC0A80001, 0300.0250.1.1, 127.1)."""
    labels = host.split(".")
    if not 1 <= len(labels) <= 4 or not all(labels):
        return None
    vals = []
    for lab in labels:
        try:
            if lab.lower().startswith("0x"):
                vals.append(int(lab, 16))
            elif len(lab) > 1 and lab.startswith("0"):
                vals.append(int(lab, 8))
            else:
                vals.append(int(lab, 10))
        except ValueError:
            return None
    if any(v < 0 for v in vals) or vals[-1] >= 256 ** (5 - len(vals)) or any(v > 255 for v in vals[:-1]):
        return None
    # plain dotted-decimal (a.b.c.d with no leading zeros/hex) is a normal IP, not obfuscated
    if len(labels) == 4 and all(lab.isdigit() and (lab == "0" or not lab.startswith("0")) for lab in labels):
        return None
    addr = vals[-1]
    for idx, v in enumerate(vals[:-1]):
        addr += v << (8 * (3 - idx))
    return ipaddress.IPv4Address(addr)


def _parse_obfuscated_ipv4(host: str) -> bool:
    """True for IPv4 written in non-dotted-decimal form: 3232235521, 0xC0A80001, 0300.0250.1.1, 127.1."""
    return _parse_obfuscated_ipv4_addr(host) is not None


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    nets = _NON_PUBLIC_V4 if ip.version == 4 else _NON_PUBLIC_V6
    return any(ip in net for net in nets)


def _is_valid_hostname(host: str, ext) -> bool:
    if not host or ".." in host:
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    for lab in labels:
        if not lab or lab.startswith("-") or (lab.endswith("-") and not lab.startswith("xn--")):
            return False
        if _BAD_LABEL_CHARS_RE.search(lab):
            return False
    if ext.suffix and ext.domain:
        return True
    # Allow bare multi-label public suffixes present in the PSL (e.g. gov.uk, nhs.uk, sa.gov.au, bydgoszcz.pl).
    if ext.suffix and not ext.domain and len(ext.suffix.split(".")) >= 2 and host == ext.suffix.lower():
        return True
    return labels[-1] in _RESERVED_EXAMPLE_TLDS and bool(labels[-2])


def _string_features(f: dict, s: str, raw_len: int) -> None:
    """Character-level features that need no parsing."""
    n = max(len(s), 1)
    f["url_length"] = raw_len
    f["url_is_truncated"] = int(raw_len > MAX_ANALYZE_LEN)
    f["url_has_scheme"] = int(bool(_SCHEME_RE.match(s)))
    f["url_is_https"] = int(s.lower().startswith("https://"))
    for key, ch in (("dots", "."), ("hyphens", "-"), ("underscores", "_"), ("slashes", "/"),
                    ("question", "?"), ("equals", "="), ("ampersand", "&"), ("at", "@"),
                    ("percent", "%"), ("tilde", "~")):
        f[f"url_num_{key}"] = s.count(ch)
    digits = sum(c.isdigit() for c in s)
    special = sum(not c.isalnum() for c in s)
    f["url_num_digits"] = digits
    f["url_digit_ratio"] = digits / n
    f["url_num_special"] = special
    f["url_special_ratio"] = special / n
    f["url_entropy"] = _entropy(s)
    f["url_has_whitespace"] = int(any(c.isspace() for c in s))
    f["url_num_pct_encoded"] = len(_PCT_RE.findall(s))
    f["url_has_hex_run"] = int(bool(_HEX_RUN_RE.search(s)))
    f["url_has_hex_escape"] = int(bool(_HEX_ESCAPE_RE.search(s)))
    f["url_suspicious_keyword_count"] = _count_keywords(s, SUSPICIOUS_KEYWORDS)
    f["url_brand_keyword_count"] = _count_keywords(s, BRAND_KEYWORDS)


@dataclass(frozen=True)
class URLParts:
    """Parsed pieces of a URL string. Produced by `url_parts`; never raises."""
    text: str = ""               # stripped input, truncated to MAX_ANALYZE_LEN
    raw_length: int = 0          # length of the stripped input before truncation
    is_string: bool = True       # False for non-string input (None counts as "")
    has_scheme: bool = False     # input itself started with "<scheme>://"
    split_ok: bool = False       # urlsplit succeeded
    scheme: str = ""             # "http" is assumed when the input had no scheme
    netloc: str = ""
    host: str = ""               # lowercase hostname, trailing dot removed, "www." kept
    host_nowww: str = ""         # host with a leading "www." removed
    port: int | None = None
    port_invalid: bool = False
    path: str = ""
    query: str = ""
    fragment: str = ""
    is_ip: bool = False
    is_ipv6: bool = False
    is_obfuscated_ip: bool = False
    subdomain: str = ""          # from host_nowww, e.g. "a.b" for a.b.example.co.uk
    domain: str = ""             # "example"
    suffix: str = ""             # "co.uk"
    registered_domain: str = ""  # "example.co.uk" ("" for IP hosts / unknown suffix)
    reject_reason: str = ""      # non-empty when input is rejected (non-URL, non-public IP, email, etc.)

    @property
    def parse_error(self) -> bool:
        return ((not self.is_string) or (not self.text) or (not self.split_ok)
                or (not self.host) or self.port_invalid or bool(self.reject_reason))


def url_parts(url: object) -> URLParts:
    if url is None:
        url = ""
    if not isinstance(url, str):
        return URLParts(is_string=False, reject_reason="Input bukan alamat web.")
    raw = url.strip()
    norm = normalize_input(raw)
    s = norm[:MAX_ANALYZE_LEN]
    has_scheme = bool(_SCHEME_RE.match(s))
    if not s:
        return URLParts(text=s, raw_length=len(raw), has_scheme=has_scheme,
                        reject_reason="Input kosong. Masukkan alamat web seperti https://example.com.")
    if any(c.isspace() for c in s):
        return URLParts(text=s, raw_length=len(raw), has_scheme=has_scheme,
                        reject_reason="Input bukan alamat web yang valid.")

    # Reject non-http/https schemes explicitly (javascript:, data:, file:, ftp:, mailto:, etc.).
    m_full = _SCHEME_RE.match(s)
    if m_full:
        if m_full.group(1).lower() not in ("http", "https"):
            return URLParts(text=s, raw_length=len(raw), has_scheme=True,
                            reject_reason="Skema tautan tidak didukung (hanya http atau https).")
    elif not s.startswith("//"):
        m_no_slash = _UNSUPPORTED_SCHEME_NO_SLASH_RE.match(s)
        if m_no_slash:
            return URLParts(text=s, raw_length=len(raw), has_scheme=False,
                            reject_reason="Skema tautan tidak didukung (hanya http atau https).")
        # Reject plain email addresses (nama@gmail.com, budi.santoso@gmail.com, budi.id@gmail.com),
        # while still allowing schemeless @-tricks whose left side is a brand/non-mail domain (paypal.com@evil.com).
        if "@" in s and not any(ch in s for ch in "/?#") and s.count("@") == 1:
            left, right = s.split("@", 1)
            if ":" not in left and left and right:
                left_low = left.lower().rstrip(".")
                left_bare = left_low[4:] if left_low.startswith("www.") else left_low
                left_is_brand = any(left_bare == d or left_bare.endswith("." + d) for d in _BRAND_DOMAINS_CACHE)
                if not _EXTRACT(left_low).suffix:
                    return URLParts(text=s, raw_length=len(raw), has_scheme=False,
                                    reject_reason="Ini alamat email, bukan alamat web.")
                if right.lower().rstrip(".") in _COMMON_EMAIL_DOMAINS and not left_is_brand:
                    return URLParts(text=s, raw_length=len(raw), has_scheme=False,
                                    reject_reason="Ini alamat email, bukan alamat web.")

    if s.startswith("//"):
        to_parse = "http:" + s
    elif has_scheme:
        to_parse = s
    else:
        to_parse = "http://" + s
    try:
        sp = urlsplit(to_parse)
        host = (sp.hostname or "").rstrip(".")
    except ValueError:  # e.g. unbalanced IPv6 brackets
        return URLParts(text=s, raw_length=len(raw), has_scheme=has_scheme,
                        reject_reason="Input bukan alamat web yang valid.")
    try:
        port, port_invalid = sp.port, False
    except ValueError:  # non-numeric or out-of-range port
        port, port_invalid = None, True

    h = host[4:] if host.startswith("www.") else host
    ip_info: dict = {}
    dom: dict = {}
    reject_reason = ""
    if port_invalid:
        reject_reason = "Port pada alamat web tidak valid."
    elif not host:
        reject_reason = "Input bukan alamat web yang valid."
    elif h == "localhost" or h.endswith(".localhost"):
        reject_reason = "Alamat mengarah ke localhost, bukan alamat publik."
    elif h:
        ip_obj = None
        try:
            ip_obj = ipaddress.ip_address(h)
            ip_info = {"is_ip": True, "is_ipv6": ip_obj.version == 6}
        except ValueError:
            obf_ip = _parse_obfuscated_ipv4_addr(h)
            if obf_ip is not None:
                ip_obj = obf_ip
                ip_info = {"is_ip": True, "is_obfuscated_ip": True}
        if ip_obj is not None:
            if _is_non_public_ip(ip_obj):
                reject_reason = "Alamat mengarah ke IP privat atau loopback, bukan alamat publik."
        else:
            ext = _EXTRACT(h)
            dom = {"subdomain": ext.subdomain, "domain": ext.domain, "suffix": ext.suffix,
                   "registered_domain": (ext.top_domain_under_public_suffix or "").lower()}
            if not _is_valid_hostname(h, ext):
                reject_reason = "Input bukan alamat web yang valid."
    return URLParts(text=s, raw_length=len(raw), has_scheme=has_scheme, split_ok=True,
                    scheme=sp.scheme.lower(), netloc=sp.netloc, host=host, host_nowww=h,
                    port=port, port_invalid=port_invalid, path=sp.path, query=sp.query,
                    fragment=sp.fragment, reject_reason=reject_reason, **ip_info, **dom)


def _host_features(f: dict, p: URLParts) -> None:
    h = p.host_nowww
    f["host_length"] = len(h)
    f["host_num_dots"] = h.count(".")
    f["host_num_hyphens"] = h.count("-")
    digits = sum(c.isdigit() for c in h)
    f["host_num_digits"] = digits
    f["host_digit_ratio"] = digits / max(len(h), 1)
    f["host_entropy"] = _entropy(h)
    f["host_max_label_length"] = max((len(lab) for lab in h.split(".")), default=0)
    f["host_has_punycode"] = int("xn--" in h)
    f["host_non_ascii"] = int(not h.isascii())
    f["host_suspicious_keyword_count"] = _count_keywords(h, SUSPICIOUS_KEYWORDS)
    f["host_brand_keyword_count"] = _count_keywords(h, BRAND_KEYWORDS)
    if p.is_ip:
        f["host_is_ip"] = 1
        f["host_is_ipv6"] = int(p.is_ipv6)
        f["host_is_obfuscated_ip"] = int(p.is_obfuscated_ip)
        return
    sub_labels = [lab for lab in p.subdomain.split(".") if lab] if p.subdomain else []
    f["host_num_subdomains"] = len(sub_labels)
    f["host_domain_length"] = len(p.domain)
    f["tld"] = p.suffix
    f["host_tld_length"] = len(p.suffix)
    f["host_tld_known"] = int(bool(p.suffix))


def _path_features(f: dict, path: str, query: str, fragment: str) -> None:
    f["path_length"] = len(path)
    f["path_depth"] = len([seg for seg in path.split("/") if seg])
    f["path_query_length"] = len(query)
    f["path_num_params"] = len([p for p in query.split("&") if p]) if query else 0
    f["path_fragment_length"] = len(fragment)
    f["path_has_risky_extension"] = int(path.lower().endswith(RISKY_EXTENSIONS))
    rest = f"{path}?{query}#{fragment}"
    f["path_suspicious_keyword_count"] = _count_keywords(rest, SUSPICIOUS_KEYWORDS)
    f["path_brand_keyword_count"] = _count_keywords(rest, BRAND_KEYWORDS)
    # "//" inside the path (not the scheme) is a classic open-redirect / obfuscation trick
    f["url_has_double_slash_redirect"] = int("//" in path)


def features_from_parts(p: URLParts) -> dict:
    """Feature dict for already-parsed parts (same result as extract_features)."""
    f = dict(FEATURE_DEFAULTS)
    if not p.is_string:
        f["parse_error"] = 1
        return f
    _string_features(f, p.text, p.raw_length)
    if not p.text or not p.split_ok:
        f["parse_error"] = 1
        return f
    f["url_has_at_in_netloc"] = int("@" in p.netloc)
    f["url_has_port"] = int(p.port is not None or p.port_invalid)
    if p.host:
        _host_features(f, p)
    _path_features(f, p.path, p.query, p.fragment)
    f["parse_error"] = int(p.parse_error)
    return f


def extract_features(url: object) -> dict:
    """Return a dict with exactly FEATURE_NAMES as keys, for any input. Never raises."""
    return features_from_parts(url_parts(url))


def analyze(url: object) -> tuple[URLParts, dict]:
    """Parse once, return (parts, features). Used by the rule engine and the app."""
    p = url_parts(url)
    return p, features_from_parts(p)
