"""M5 - rule-based URL analysis.

Each rule has a name, a strength (strong / weak / info), a weight and a human-readable reason.
Rules read the SAME parsed URL as the ML model (`src.features.analyze`), only inspect the
string, never fetch anything, and never log or store the URL.

    evaluate_rules(url) -> RuleReport(hits, score, strong, weak, info, parse_error)

Weights: strong = 3, weak = 1, info = 0 (shown to the user, adds nothing to the score).
How the hybrid uses strong/weak hits is defined in src/hybrid.py (M6), not here.

Thresholds below were FROZEN on 2026-11-19 (user decision) and are not tuned on the test set.

CLI (train split only):
    python -m src.rules firing-report     -> reports/rule_firing_train.csv
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qsl, unquote, unquote_plus, urlsplit

import tldextract

from src.features import _EXTRACT, SUSPICIOUS_KEYWORDS, URLParts, analyze

# Separate offline extractor INCLUDING private PSL domains — used ONLY for Group C host
# classification so registered_domain, tld, and HOST_FEATURES remain unchanged.
_EXTRACT_PRIVATE = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- frozen thresholds
LONG_URL_CHARS = 100      # long_or_encoded: URL longer than this
MAX_PCT_ENCODED = 3       # long_or_encoded: more than this many %XX sequences
MIN_KEYWORDS = 2          # keywords: at least this many distinct suspicious keywords
DEEP_SUBDOMAINS = 3       # deep_subdomains: at least this many subdomain labels (www. excluded)
MANY_HYPHENS = 4          # deep_subdomains: at least this many hyphens in the host
STANDARD_PORTS = (80, 443)

WEIGHTS = {"strong": 3, "weak": 1, "info": 0}

# ---------------------------------------------------------------- reference lists
_BRAND_FILE = Path(__file__).with_name("brands.json")
_BRAND_DATA = json.loads(_BRAND_FILE.read_text(encoding="utf-8"))
BRANDS: dict[str, frozenset[str]] = {
    b: frozenset(d.lower() for d in doms)
    for b, doms in _BRAND_DATA["brands"].items()
}
ALL_OFFICIAL_DOMAINS: frozenset[str] = frozenset().union(*BRANDS.values())
AMBIGUOUS_BRANDS: frozenset[str] = frozenset(b.lower() for b in _BRAND_DATA.get("ambiguous_brands", ()))
BRAND_BAIT_EXCLUSIONS: dict[str, frozenset[str]] = {
    b.lower(): frozenset(w.lower() for w in words)
    for b, words in _BRAND_DATA.get("brand_bait_exclusions", {}).items()
}
BRAND_EXTRA_LURES: dict[str, frozenset[str]] = {
    b.lower(): frozenset(w.lower() for w in words)
    for b, words in _BRAND_DATA.get("brand_extra_lures", {}).items()
}
BRAND_LURE_LANG: dict[str, str] = {
    b.lower(): lang.lower() for b, lang in _BRAND_DATA.get("brand_lure_lang", {}).items()
}

# Dedicated lure keywords for brand_lure_host (kept separate from features.SUSPICIOUS_KEYWORDS
# so rf-host-v1 input features stay unchanged until Phase 2 retraining).
ID_LURE_KEYWORDS: frozenset[str] = frozenset({
    "verifikasi", "undian", "hadiah", "klaim", "blokir", "aktivasi",
    "bantuan", "bansos", "kurir", "resi", "tilang", "undangan",
    "poin", "tukar", "penukaran", "rekrutmen",
})
EN_LURE_KEYWORDS: frozenset[str] = frozenset({
    "login", "signin", "verify", "verification", "account", "secure", "security",
    "update", "confirm", "password", "unlock", "suspend", "billing", "claim", "reward",
})
LURE_KEYWORDS: frozenset[str] = ID_LURE_KEYWORDS | EN_LURE_KEYWORDS


def _base_lures_for_brand(brand: str) -> frozenset[str]:
    lang = BRAND_LURE_LANG.get(brand)
    base = ID_LURE_KEYWORDS if lang == "id" else (EN_LURE_KEYWORDS if lang == "en" else LURE_KEYWORDS)
    return (base | BRAND_EXTRA_LURES.get(brand, frozenset())) - BRAND_BAIT_EXCLUSIONS.get(brand, frozenset())


BRAND_LURE_SETS: dict[str, frozenset[str]] = {b: _base_lures_for_brand(b) for b in BRANDS}
_BRAND_LURE_MAX_LEN: dict[str, int] = {
    b: max((len(w) for w in ls), default=0) for b, ls in BRAND_LURE_SETS.items()
}
_BRAND_LURE_MIN_LEN: dict[str, int] = {
    b: min((len(w) for w in ls), default=99) for b, ls in BRAND_LURE_SETS.items()
}
# Exact concatenated token lookups: brand+lure and lure+brand (O(1) fast path per token).
_CONCAT_LURE_MAP: dict[str, tuple[str, str]] = {}
for _b, _lures in BRAND_LURE_SETS.items():
    for _l in _lures:
        _CONCAT_LURE_MAP.setdefault(_b + _l, (_b, _l))
        _CONCAT_LURE_MAP.setdefault(_l + _b, (_b, _l))

# Precomputed brand tables for fast rule evaluation across large splits.
_BRAND_LIST: tuple[tuple[str, frozenset[str]], ...] = tuple(BRANDS.items())
_NON_AMBIGUOUS_BRANDS_BY_LEN: dict[int, list[str]] = {}
for _b in BRANDS:
    if len(_b) >= 6 and _b not in AMBIGUOUS_BRANDS:
        _NON_AMBIGUOUS_BRANDS_BY_LEN.setdefault(len(_b), []).append(_b)
_LI_FOLD_BRANDS: dict[str, list[str]] = {}
for _b in BRANDS:
    if len(_b) >= 7:
        _LI_FOLD_BRANDS.setdefault(_b.replace("l", "i"), []).append(_b)
_OFFICIAL_LABEL_TUPLES: list[tuple[str, str, list[str]]] = [
    (b, dom, dom.split(".")) for b, doms in BRANDS.items() for dom in doms if "." in dom
]
_HYPHENATED_OFFICIAL: list[tuple[str, str, str]] = [
    (b, dom, dom.replace(".", "-")) for b, doms in BRANDS.items() for dom in doms if "." in dom
]
_DOMAIN_OWNING_BRANDS: dict[str, set[str]] = {}
for _b, _doms in BRANDS.items():
    for _d in _doms:
        _DOMAIN_OWNING_BRANDS.setdefault(_d, set()).add(_b)

# Government / education / military / village suffixes (Indonesia & global) where short/common
# ambiguous brand rules do not run.
_GOV_EDU_SUFFIX_RE = re.compile(
    r"(?:^|\.)(?:gov|gob|gouv|govt|go|edu|ac|sch|mil)(?:\.[a-z]{2,})?$", re.IGNORECASE
)
_EXTRA_GOV_SUFFIXES: frozenset[str] = frozenset({"desa.id"})

# Private PSL suffixes that belong to government, education, registries, cities, or official
# brand domains rather than public user hosting — excluded from automatic Group C classification.
_PSL_EXCLUDE_RE = re.compile(
    r"(?:^|\.)(?:gov|gob|gouv|govt|go|edu|ac|sch|mil|leg|ras)(?:\.[a-z]{2,})?$",
    re.IGNORECASE,
)
GROUP_C_PRIVATE_PSL_EXCLUDED: frozenset[str] = frozenset({
    # Government / public
    "service.gov.uk", "gov.scot", "gov.ru",
    # Commercial SLD registries
    "uk.com", "eu.com", "uk.net", "us.com", "us.org", "de.com", "cn.com", "ru.com",
    "br.com", "sa.com", "za.com", "gb.com", "gb.net", "se.net", "in.net", "qc.com",
    "hu.com", "kr.com", "no.com", "uy.com", "ae.org", "gr.com", "mex.com", "jpn.com",
    "africa.com", "jp.net", "ar.com", "co.com", "co.ua", "eu.org", "org.ru", "tuxfamily.org",
    # Regional / city / university / association suffixes (from PSL private section & TRAIN legit audit)
    "spb.ru", "wroc.pl", "krakow.pl", "gdansk.pl", "lodz.pl", "poznan.pl", "gda.pl",
    "torun.pl", "gdynia.pl", "sopot.pl", "art.pl", "aeroport.fr", "rs.ba", "iki.fi", "rub.de",
    # Official brand domains listed in PSL private section (specific storage hosts stay in GROUP_C_HOSTS)
    "googleapis.com", "withgoogle.com",
})

SHORTENERS = frozenset({
    "bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
    "cutt.ly", "shorturl.at", "rb.gy", "t.ly", "tiny.cc", "s.id", "shorte.st", "bl.ink",
})

# Host groups (C and B checked BEFORE A; D is fallback):
# Group C: public hosting / multi-tenant user storage (never treated as official brand domains).
# Plus any host under a PSL private suffix not excluded above.
GROUP_C_DOMAINS: frozenset[str] = frozenset({
    "github.io", "gitlab.io", "bitbucket.io", "pages.dev", "blogspot.com",
    "core.windows.net", "cloudapp.azure.com", "cloudapp.net",
    "azurewebsites.net", "azurestaticapps.net",
    "googleusercontent.com", "appspot.com", "web.app", "firebaseapp.com",
    "amazonaws.com", "dropboxusercontent.com",
    "vercel.app", "netlify.app", "workers.dev", "weebly.com", "wixsite.com",
    "wordpress.com", "notion.site", "canva.site", "linktr.ee", "carrd.co",
    "glitch.me", "replit.app", "surge.sh", "onrender.com", "herokuapp.com",
    "pythonanywhere.com", "000webhostapp.com", "trycloudflare.com",
    "ngrok-free.app", "ngrok.io",
    "translate.goog",
    # Verified additional public hosting / cloud storage / gateway platforms (Phase 1 A3)
    "weeblysite.com", "webwave.dev", "fleek.co", "ipfs.io", "pinata.cloud",
    "jimdosite.com", "usrfiles.com", "aliyuncs.com", "myqcloud.com",
    "myhuaweicloud.com", "oraclecloud.com", "webcindario.com", "rf.gd",
    "ic0.app", "cloudwaysapps.com", "codeanyapp.com",
})
GROUP_C_HOSTS: frozenset[str] = frozenset({
    "storage.googleapis.com", "firebasestorage.googleapis.com",
    "storage.cloud.google.com", "commondatastorage.googleapis.com",
})

# Group B: official brand service where content or target is user-created or hidden, plus shorteners.
GROUP_B_BRAND_DOMAINS: frozenset[str] = frozenset({
    "bca.id", "bni.id", "cimb.id", "tkp.me", "shp.ee", "forms.gle", "1drv.ms",
    "lnkd.in", "wa.me", "t.me", "telegram.me", "tiktoklinksafety.com",
    "sharepoint.com", "paypal.me",
})
GROUP_B_DOMAINS: frozenset[str] = GROUP_B_BRAND_DOMAINS | SHORTENERS
# Group B non-brand user-content / form / paste / file-share / link-in-bio services.
# Bare/www homepage (empty path & query) may stay Low; any path/query/subdomain is Group B (Medium).
GROUP_B_CONTENT_DOMAINS: frozenset[str] = frozenset({
    "jotform.com", "tumblr.com", "heylink.me", "lynk.id", "fliphtml5.com",
    "mediafire.com", "figma.com", "trello.com",
    # Similar user-content / form / paste / file-share / link-in-bio services from CrUX audit
    "alchemer.com", "surveymonkey.com", "tally.so", "heyzine.com", "padlet.com",
    "medium.com", "substack.com", "justpaste.it", "justpaste.id",
    "gofile.io", "mega.nz", "pixeldrain.com", "terabox.app", "1024tera.com", "sfile.co",
    "link.me", "ngl.link", "me-qr.com", "ouo.press", "shrinkme.click",
})
GROUP_B_HOSTS: frozenset[str] = frozenset({
    "sites.google.com", "docs.google.com", "drive.google.com",
    "script.google.com", "colab.research.google.com", "groups.google.com",
    "forms.office.com", "sway.office.com", "sway.cloud.microsoft", "onedrive.live.com",
    "customervoice.microsoft.com", "forms.cloud.microsoft",
    "express.adobe.com", "new.express.adobe.com", "acrobat.adobe.com",
    "documentcloud.adobe.com", "assets.adobe.com", "indd.adobe.com",
    "dropbox.com", "dl.dropbox.com",
    "chat.whatsapp.com",
    "vt.tiktok.com", "vm.tiktok.com",
    "buy.stripe.com", "docs.zoom.us",
})

# Only bare domain / www and verified official Polri service subdomains get Group A;
# other *.polri.go.id subdomains use the model score (without triggering polri/etle brand rules).
POLRI_OFFICIAL_HOSTS: frozenset[str] = frozenset({
    "polri.go.id",
    "konfirmasi-etle.polri.go.id",
    "etilang.polri.go.id",
    "skck-online.polri.go.id",
    "skck.polri.go.id",
    "korlantas.polri.go.id",
})

# Words that qualify ambiguous brands when appearing as separate tokens in Group C hosting subdomains (Langkah 0).
HOSTING_BRAND_KEYWORDS: frozenset[str] = frozenset({
    "layanan", "tarif", "cs", "promo", "nasabah", "online", "festival", "center", "resmi", "bantuan", "id",
})

# B2: Dynamic DNS & free-subdomain hosting services frequently abused for phishing (minimum Medium).
ABUSED_FREE_HOSTS: frozenset[str] = frozenset({
    "duckdns.org", "ddns.net", "ddns.me", "sytes.net", "hopto.org", "zapto.org",
    "no-ip.org", "no-ip.com", "no-ip.biz", "no-ip.info", "bounceme.net", "myftp.org",
    "servehttp.com", "serveftp.com", "dyndns.org", "dnsalias.com", "dynu.net",
    "freedns.afraid.org", "cloudns.net", "cloudns.asia", "dlinkddns.com",
    "000webhostapp.com", "rf.gd", "epizy.com", "infinityfreeapp.com",
    "webcindario.com", "weeblysite.com", "webwave.dev",
    "trycloudflare.com", "ngrok-free.app", "ngrok.io",
    "blob.core.windows.net", "web.core.windows.net", "cloudapp.azure.com",
})

# B5: Manually curated well-known global/Indonesian sites (NO user-content/form hosts).
_POPULAR_FILE = Path(__file__).with_name("popular_sites.json")
POPULAR_DOMAINS: frozenset[str] = frozenset(
    d.lower() for d in json.loads(_POPULAR_FILE.read_text(encoding="utf-8"))["domains"]
) if _POPULAR_FILE.exists() else frozenset()

# B6: Domains in BOTH CrUX global top-10k and CrUX Indonesia top-10k (model-only High capped at Medium).
_CRUX_BOTH_FILE = Path(__file__).with_name("crux_top10k_both.json")
CRUX_TOP10K_BOTH: frozenset[str] = frozenset(
    d.lower() for d in json.loads(_CRUX_BOTH_FILE.read_text(encoding="utf-8"))["domains"]
) if _CRUX_BOTH_FILE.exists() else frozenset()

# B1: APK lure words (if URL has .apk outside Group A AND any of these -> direct High).
APK_LURE_KEYWORDS: frozenset[str] = frozenset({
    "undangan", "tilang", "etilang", "etle", "surat", "paket", "resi", "kurir",
    "tagihan", "foto", "nikah", "pernikahan", "pdf", "slip", "gaji", "bansos",
    "bpjs", "pajak", "invoice", "bukti", "transfer", "lowongan",
})

# B3: Brandless lure words/phrases in the host.
HOST_LURE_SINGLE: frozenset[str] = frozenset({
    "viral", "bokep", "bansos", "tilang", "etilang", "gacor", "maxwin", "togel",
    "judol", "sbobet", "xnxx", "codashop", "grupwa", "joingrup", "gabunggrup",
    "eventff", "danakaget", "diamondgratis", "freefire",
})
HOST_LURE_PHRASES: tuple[tuple[str, str], ...] = (
    ("grup", "wa"), ("join", "grup"), ("gabung", "grup"), ("join", "wa"),
    ("diamond", "gratis"), ("free", "fire"), ("event", "ff"), ("claim", "ff"),
    ("klaim", "ff"), ("saldo", "gratis"), ("kuota", "gratis"), ("pulsa", "gratis"),
    ("e", "tilang"), ("cek", "tilang"), ("bayar", "tilang"), ("surat", "tilang"),
    ("cek", "bansos"), ("daftar", "bansos"),
)
_GOV_EXEMPT_HOST_LURES: frozenset[str] = frozenset({"bansos", "tilang", "etilang"})

# Common real words within edit distance 1 of a >=6-letter brand.
_TYPO_SAFE_WORDS: frozenset[str] = frozenset({
    "cloud", "clouds", "finance", "finances", "secepat", "shoppe", "goggle", "goggles", "arena",
})

# Unicode homoglyph / confusable characters mapped to ASCII lowercase skeletons.
_CONFUSABLES: dict[int, str] = str.maketrans({
    # Cyrillic
    "а": "a", "в": "b", "с": "c", "ԁ": "d", "е": "e", "ё": "e", "ɡ": "g",
    "һ": "h", "н": "h", "і": "i", "ї": "i", "ј": "j", "к": "k", "ӏ": "l",
    "Ӏ": "l", "м": "m", "о": "o", "р": "p", "ѕ": "s", "т": "t", "у": "y",
    "ѵ": "v", "х": "x", "ո": "n",
    # Greek
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "μ": "m",
    "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ω": "w",
    # Latin lookalikes
    "ı": "i", "ℓ": "l", "ſ": "s", "ɑ": "a", "ℯ": "e", "ℴ": "o",
})
# Archive / cache services whose normal URLs embed another site's full URL in the PATH
# (web.archive.org/web/2020/https://example.com). Narrow, documented exception: on these hosts
# embedded_url_in_path does not fire; the info rule archived_copy explains the URL instead.
ARCHIVE_DOMAINS = frozenset({
    "archive.org", "archive.today", "archive.ph", "archive.is", "archive.li", "archive.vn",
    "archive.md", "ghostarchive.org",
})
ARCHIVE_HOSTS = frozenset({"webcache.googleusercontent.com"})
RISKY_DOWNLOAD_EXTENSIONS = (
    ".exe", ".scr", ".msi", ".bat", ".cmd", ".pif", ".apk", ".jar", ".vbs", ".ps1",
    ".zip", ".rar", ".7z", ".iso", ".img", ".dll",
)

_TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")
_UNICODE_TOKEN_SPLIT = re.compile(r"[\W_]+", re.UNICODE)
_EMBEDDED_RE = re.compile(
    r"(?:https?:/{1,2}|//)((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z0-9-]{2,})", re.IGNORECASE)
_ABS_URL_RE = re.compile(r"^(?:https?:)?//[^/\s]", re.IGNORECASE)


# ---------------------------------------------------------------- helpers

def _matches_domain_or_sub(host: str, domains: frozenset[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _is_private_psl_hosting(host: str, icann_suffix: str) -> bool:
    """True when `host` sits under a PSL private suffix that is not excluded (gov/edu/registry/official)."""
    ext_priv = _EXTRACT_PRIVATE(host)
    priv_suf = (ext_priv.suffix or "").lower()
    if not priv_suf or priv_suf == (icann_suffix or "").lower():
        return False
    if priv_suf in GROUP_C_PRIVATE_PSL_EXCLUDED or _PSL_EXCLUDE_RE.search(priv_suf):
        return False
    return True


def is_group_b_content_homepage(p: URLParts) -> bool:
    """True when URL is bare or www homepage (no path/query) of a GROUP_B_CONTENT_DOMAINS service."""
    h = p.host_nowww.lower()
    if not h or p.is_ip:
        return False
    return h in GROUP_B_CONTENT_DOMAINS and (not p.path or p.path == "/") and not p.query


def classify_host(p: URLParts) -> str:
    """Classify a parsed host into group A (official), B (official user-content/shortlink),
    C (public hosting, never official), or D (other). Priority: C, then B, then A, then D."""
    h = p.host_nowww.lower()
    rd = p.registered_domain.lower()
    if not h or p.is_ip:
        return "D"
    if (_matches_domain_or_sub(h, GROUP_C_HOSTS)
            or _matches_domain_or_sub(h, GROUP_C_DOMAINS)
            or _is_private_psl_hosting(h, p.suffix)):
        return "C"
    if (_matches_domain_or_sub(h, GROUP_B_HOSTS)
            or (rd in GROUP_B_DOMAINS)
            or _matches_domain_or_sub(h, GROUP_B_DOMAINS)
            or (_matches_domain_or_sub(h, GROUP_B_CONTENT_DOMAINS) and not is_group_b_content_homepage(p))):
        return "B"
    if rd == "polri.go.id":
        return "A" if h in POLRI_OFFICIAL_HOSTS else "D"
    if rd and rd in ALL_OFFICIAL_DOMAINS:
        return "A"
    return "D"


def is_group_b_brand_host(p: URLParts) -> bool:
    """True for official brand Group B services (distinct from generic shorteners & third-party content hosts)."""
    h = p.host_nowww.lower()
    rd = p.registered_domain.lower()
    return (
        rd in GROUP_B_BRAND_DOMAINS
        or _matches_domain_or_sub(h, GROUP_B_BRAND_DOMAINS)
        or _matches_domain_or_sub(h, GROUP_B_HOSTS)
    )


def is_generic_shortener(p: URLParts) -> bool:
    """True for non-brand generic URL shorteners in SHORTENERS."""
    return p.registered_domain.lower() in SHORTENERS


def is_abused_free_host(p: URLParts) -> bool:
    """True for dynamic DNS / free-subdomain hosting services frequently abused for phishing (B2)."""
    h = p.host_nowww.lower()
    if not h or p.is_ip:
        return False
    return _matches_domain_or_sub(h, ABUSED_FREE_HOSTS)


# Registered domains that happen to share a brand token but belong to an unrelated entity
# (NOT official for that brand, NOT Group A — simply skipped by that brand's rules).
UNRELATED_BRAND_DOMAINS: dict[str, frozenset[str]] = {
    "telegram": frozenset({"telegram.com"}),  # Worcester Telegram & Gazette newspaper
}


def _is_unrelated_brand_domain(brand: str, p: URLParts) -> bool:
    rd = (p.registered_domain or "").lower()
    return bool(rd) and rd in UNRELATED_BRAND_DOMAINS.get(brand, frozenset())


def _is_official_for_brand(brand: str, p: URLParts, host_group: str | None = None) -> bool:
    """True if p is on an official domain for `brand` and NOT on a Group C public host."""
    grp = host_group if host_group is not None else classify_host(p)
    if grp == "C":
        return False
    return bool(p.registered_domain) and p.registered_domain in BRANDS.get(brand, frozenset())


def _is_gov_or_edu_suffix(p: URLParts) -> bool:
    suf = (p.suffix or "").lower()
    return suf in _EXTRA_GOV_SUFFIXES or bool(_GOV_EDU_SUFFIX_RE.search(suf))


def _skip_ambiguous_brand(brand: str, p: URLParts) -> bool:
    return brand in AMBIGUOUS_BRANDS and _is_gov_or_edu_suffix(p)


def _lure_tokens_for_brand(brand: str, tokens: list[str]) -> list[str]:
    lures = BRAND_LURE_SETS.get(brand, LURE_KEYWORDS)
    return [t for t in tokens if t in lures]


def _segment_lures(s: str, lures: frozenset[str], min_len: int, max_len: int) -> list[str] | None:
    """Return list of lure words that exactly partition `s` (empty list for ''), else None."""
    n = len(s)
    if n == 0:
        return []
    dp: list[list[str] | None] = [None] * (n + 1)
    dp[0] = []
    for i in range(n):
        cur = dp[i]
        if cur is None:
            continue
        hi = min(n, i + max_len)
        for j in range(i + min_len, hi + 1):
            if dp[j] is not None:
                continue
            w = s[i:j]
            if w in lures:
                dp[j] = cur + [w]
    return dp[n]


def official_redirect_reason(p: URLParts) -> str | None:
    """For Group A hosts, return a clear Indonesian reason when the URL is a known redirector,
    Google AMP viewer pointing to another domain, or query URL forwarding to another brand."""
    h = p.host_nowww.lower()
    rd = p.registered_domain.lower()
    path_low = p.path.lower()
    path = path_low.rstrip("/")
    allowed = {rd}
    for b in _DOMAIN_OWNING_BRANDS.get(rd, ()):
        allowed |= BRANDS[b]
    # Google AMP viewer pointing to an external domain: google.com/amp/(s/)<domain>/...
    if rd in BRANDS["google"] and h.startswith("google.") and path_low.startswith("/amp/"):
        rest = path_low[5:]
        if rest.startswith("s/"):
            rest = rest[2:]
        cand = rest.split("/", 1)[0].split(":", 1)[0].strip()
        if "." in cand:
            t_ext = _EXTRACT(cand)
            t_rd = (t_ext.top_domain_under_public_suffix or "").lower()
            if t_rd and t_rd not in allowed:
                return (f"Halaman Google AMP ini menampilkan konten dari domain lain ({t_rd}) "
                        "yang bukan milik Google.")
    # Known redirectors (even when target has no scheme or is an opaque code).
    if ((rd in BRANDS["google"] and h.startswith("google.") and path == "/url")
            or (h in ("l.facebook.com", "lm.facebook.com") and path == "/l.php")
            or (h == "linkedin.com" and path == "/slink")):
        return ("Halaman ini adalah pengalih link (redirect) di situs resmi yang dapat meneruskan "
                "Anda ke situs lain yang belum bisa dipastikan.")
    if not p.query:
        return None
    try:
        pairs = parse_qsl(p.query, keep_blank_values=True)
    except ValueError:
        return None
    for _, val in pairs:
        v = val.strip()
        for _ in range(2):
            if _ABS_URL_RE.match(v):
                target = v if "://" in v else "http:" + v
                try:
                    t_host = (urlsplit(target).hostname or "").rstrip(".").lower()
                except ValueError:
                    break
                if not t_host:
                    break
                t_ext = _EXTRACT(t_host)
                t_rd = (t_ext.top_domain_under_public_suffix or "").lower()
                if not t_rd:
                    if t_host != h:
                        return (f"Tautan pada situs resmi ini mengarahkan Anda ke alamat lain ({t_host}) "
                                "yang tidak dapat dipastikan milik brand yang sama.")
                elif t_rd not in allowed:
                    return (f"Tautan pada situs resmi ini mengarahkan Anda ke domain lain ({t_rd}) "
                            "yang bukan milik brand yang sama.")
                break
            v = unquote(v)
    return None


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(text.lower()) if t]


def _decoded_host_tokens(host: str) -> list[str]:
    """Decode punycode labels and split on non-word separators, keeping Unicode letters together."""
    decoded = []
    for label in host.lower().split("."):
        u = _decode_label(label)
        decoded.append(u if u is not None else label)
    return [t for t in _UNICODE_TOKEN_SPLIT.split(".".join(decoded)) if t]


def _spoof_candidates(tok: str) -> set[str]:
    """Return normalized ASCII candidates that differ from `tok` via confusables or leet (0/o, 1/l/i, rn/m, vv/w)."""
    raw = tok.lower()
    skel = unicodedata.normalize("NFKC", raw).translate(_CONFUSABLES)
    base = skel.replace("0", "o").replace("rn", "m").replace("vv", "w")
    cands = {skel, base}
    if "1" in base:
        cands.add(base.replace("1", "l"))
        cands.add(base.replace("1", "i"))
    # Handle mixed 1s (rare) isn't needed for normal spoof tokens; drop identity.
    cands.discard(raw)
    return {c for c in cands if c.isascii() and c.isalpha()}


def _damerau_levenshtein_is_one(a: str, b: str) -> bool:
    """True iff optimal string alignment (Damerau-Levenshtein) distance between a and b is exactly 1."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False
    # Insertion or deletion of exactly 1 character
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def _match_brand_token(tok: str, brand: str) -> bool:
    """Whole-token match always; prefix (6+) / suffix (7+) only for non-ambiguous brands."""
    if tok == brand:
        return True
    if brand in AMBIGUOUS_BRANDS:
        return False
    return (len(brand) >= 6 and tok.startswith(brand)) or (len(brand) >= 7 and tok.endswith(brand))


def _match_brand(tokens: list[str], p: URLParts, host_tokens: list[str] | None = None,
                 skip_ambiguous_without_lure: bool = False,
                 skip_ambiguous_on_gov: bool = False) -> str | None:
    """First brand matching a token, unless the host is official for it (Group C never official)."""
    grp = classify_host(p)
    htoks = host_tokens if host_tokens is not None else tokens
    for tok in tokens:
        for brand in BRANDS:
            if not _match_brand_token(tok, brand):
                continue
            if _is_official_for_brand(brand, p, host_group=grp):
                continue
            if _is_unrelated_brand_domain(brand, p):
                continue
            if _skip_ambiguous_brand(brand, p):
                continue
            if brand in AMBIGUOUS_BRANDS:
                has_lure = bool(_lure_tokens_for_brand(brand, htoks))
                if skip_ambiguous_without_lure and not has_lure:
                    continue
                if skip_ambiguous_on_gov and _is_gov_or_edu_suffix(p) and not has_lure:
                    continue
            return brand
    return None


def _script(ch: str) -> str:
    """Rough Unicode script of a letter from its name (LATIN, CYRILLIC, GREEK, CJK, ...)."""
    first = unicodedata.name(ch, "UNKNOWN").split(" ")[0]
    # Japanese legitimately mixes kana and kanji; Korean may mix Hangul and Hanja.
    return {"HIRAGANA": "CJK", "KATAKANA": "CJK", "IDEOGRAPHIC": "CJK", "HANGUL": "CJK"}.get(first, first)


def _decode_label(label: str) -> str | None:
    """Unicode form of a host label; punycode (xn--) is decoded. None if undecodable."""
    if label.startswith("xn--"):
        try:
            return label[4:].encode("ascii").decode("punycode")
        except (UnicodeError, ValueError):
            return None
    return label


def _idn_analysis(host: str) -> tuple[str, str] | None:
    """('mixed', label) for a mixed-script label, ('single', label) for other non-ASCII or
    punycode labels, None for plain-ASCII hosts."""
    single = None
    for label in host.split("."):
        u = _decode_label(label)
        if u is None or (label.startswith("xn--") and u.isascii()):
            single = single or label  # undecodable or invalid punycode: still an encoded host
            continue
        if u.isascii():
            continue
        scripts = {_script(c) for c in u if c.isalpha()}
        if len(scripts) > 1:
            return "mixed", u
        single = single or u
    return ("single", single) if single else None


def _embedded_host(p: URLParts) -> tuple[str, str] | None:
    """(host, registered_domain) of a URL embedded in the path pointing to a DIFFERENT site."""
    for m in _EMBEDDED_RE.finditer(unquote(p.path)):
        cand = m.group(1).lower()
        rd = (_EXTRACT(cand).top_domain_under_public_suffix or "").lower()
        if rd and rd != p.registered_domain:
            return cand, rd
    return None


def _is_archive(p: URLParts) -> bool:
    return p.registered_domain in ARCHIVE_DOMAINS or p.host in ARCHIVE_HOSTS


# ---------------------------------------------------------------- rule checks
# Each check returns a reason string when the rule fires, else None.

def _ip_host(p: URLParts, f: dict) -> str | None:
    if not p.is_ip:
        return None
    if p.is_obfuscated_ip:
        return "The host is an IP address written in a disguised form (decimal, hex or octal) instead of a domain name."
    return "The host is a bare IP address instead of a domain name. Legitimate sites rarely send users to one."


def _at_in_host(p: URLParts, f: dict) -> str | None:
    if "@" in p.netloc:
        return (f"The address contains '@' before the host. Browsers ignore everything before it, "
                f"so the real destination is {p.host or 'the part after the @'}.")
    return None


def _lookalike_host(p: URLParts, f: dict) -> str | None:
    r = _idn_analysis(p.host_nowww)
    if r and r[0] == "mixed":
        return (f"The host mixes letters from different alphabets ('{r[1]}'), a common trick to imitate "
                "a well-known name with look-alike characters.")
    return None


def _idn_host(p: URLParts, f: dict) -> str | None:
    r = _idn_analysis(p.host_nowww)
    if r and r[0] == "single":
        return (f"The host uses non-Latin or encoded (punycode) characters ('{r[1]}'). This is normal for "
                "many languages, but check that the name is the one you expect.")
    return None


def _brand_in_subdomain(p: URLParts, f: dict) -> str | None:
    if not p.subdomain:
        return None
    htoks = _tokens(p.host_nowww)
    brand = _match_brand(_tokens(p.subdomain), p, host_tokens=htoks,
                         skip_ambiguous_without_lure=True)
    if brand:
        return (f"'{brand}' appears in the subdomain, but the site's real domain is "
                f"{p.registered_domain or p.host}, which is not an official {brand} domain.")
    return None


def _brand_in_hosting_subdomain(p: URLParts, f: dict) -> str | None:
    """Weak (+ min Medium floor in hybrid.py): brand token in Group C hosting subdomain
    (ambiguous brands also require one of HOSTING_BRAND_KEYWORDS)."""
    if not p.subdomain or classify_host(p) != "C":
        return None
    # Skip if strong brand_in_subdomain already fires (avoid duplicate reason).
    if _brand_in_subdomain(p, f) is not None:
        return None
    sub_toks = _tokens(p.subdomain)
    tok_set = set(sub_toks)
    for tok in sub_toks:
        if tok not in BRANDS:
            continue
        if _is_official_for_brand(tok, p, host_group="C") or _is_unrelated_brand_domain(tok, p) or _skip_ambiguous_brand(tok, p):
            continue
        if tok in AMBIGUOUS_BRANDS:
            kw = next((w for w in sub_toks if w in HOSTING_BRAND_KEYWORDS), None)
            if not kw:
                continue
            return (f"'{tok}' appears with '{kw}' in the subdomain of public hosting "
                    f"{p.registered_domain or p.host}, which is not an official {tok} domain.")
        return (f"'{tok}' appears in the subdomain of public hosting "
                f"{p.registered_domain or p.host}, which is not an official {tok} domain.")
    return None


def _brand_in_userinfo(p: URLParts, f: dict) -> str | None:
    """Direct-High: userinfo before '@' is an official brand domain while the real host is not."""
    if "@" not in p.netloc:
        return None
    grp = classify_host(p)
    userinfo = p.netloc.rsplit("@", 1)[0].split(":", 1)[0].lower().rstrip(".")
    if userinfo.startswith("www."):
        userinfo = userinfo[4:]
    if not userinfo:
        return None
    for brand, dom, _ in _OFFICIAL_LABEL_TUPLES:
        if userinfo == dom or userinfo.endswith("." + dom):
            if not _is_official_for_brand(brand, p, host_group=grp):
                return (f"The text before '@' uses the official {brand} domain '{dom}', "
                        f"but the real destination is {p.registered_domain or p.host}.")
    return None


def _official_domain_in_subdomain(p: URLParts, f: dict) -> str | None:
    """Direct-High: an official brand domain appears as contiguous labels in the subdomain of an unofficial domain."""
    if not p.subdomain:
        return None
    grp = classify_host(p)
    sub_labels = [lab for lab in p.subdomain.lower().split(".") if lab]
    n_sub = len(sub_labels)
    for brand, dom, dlabels in _OFFICIAL_LABEL_TUPLES:
        n = len(dlabels)
        if n > n_sub:
            continue
        if _is_official_for_brand(brand, p, host_group=grp):
            continue
        for i in range(n_sub - n + 1):
            if sub_labels[i:i + n] == dlabels:
                return (f"The official {brand} domain '{dom}' appears inside the subdomain, "
                        f"but the real site is {p.registered_domain or p.host}.")
    return None


def _hyphenated_official_domain(p: URLParts, f: dict) -> str | None:
    """Direct-High: an official brand domain written with hyphens (e.g. bri-co-id) inside an unofficial host label."""
    if not p.host_nowww or p.is_ip:
        return None
    grp = classify_host(p)
    labels = p.host_nowww.lower().split(".")
    for lab in labels:
        if "-" not in lab:
            continue
        for brand, dom, hyph in _HYPHENATED_OFFICIAL:
            if lab == hyph or lab.startswith(hyph + "-") or lab.endswith("-" + hyph) or f"-{hyph}-" in lab:
                if _is_official_for_brand(brand, p, host_group=grp):
                    continue
                return (f"The host label '{lab}' imitates the official {brand} domain '{dom}' "
                        f"using hyphens on {p.registered_domain or p.host}.")
    return None


def _brand_lure_host(p: URLParts, f: dict) -> str | None:
    """Direct-High: a brand token (exact, spoofed, or exact concat brand+lure / lure+brand) and lure in an unofficial host."""
    if not p.host_nowww or p.is_ip:
        return None
    grp = classify_host(p)
    htoks = _decoded_host_tokens(p.host_nowww)
    low_htoks = [t.lower() for t in htoks]
    # Fast exact concatenated token check: entire token = brand + lure or lure + brand.
    for tok in htoks:
        raw = tok.lower()
        cands = {raw} | _spoof_candidates(tok)
        for cand in cands:
            hit = _CONCAT_LURE_MAP.get(cand)
            if hit is not None:
                brand, lure = hit
                if _is_official_for_brand(brand, p, host_group=grp) or _is_unrelated_brand_domain(brand, p) or _skip_ambiguous_brand(brand, p):
                    continue
                return (f"The host combines '{brand}' with suspicious lure word '{lure}', "
                        f"but {p.registered_domain or p.host} is not an official {brand} domain.")
        # General exact partitioning: one brand + one or more lure words (e.g. klaimdanakaget).
        for cand in cands:
            if not (cand.isascii() and cand.isalpha()) or len(cand) < 7 or cand in BRANDS:
                continue
            for brand in BRANDS:
                if len(cand) <= len(brand) or brand not in cand:
                    continue
                if _is_official_for_brand(brand, p, host_group=grp) or _is_unrelated_brand_domain(brand, p) or _skip_ambiguous_brand(brand, p):
                    continue
                lures = BRAND_LURE_SETS[brand]
                min_l, max_l = _BRAND_LURE_MIN_LEN[brand], _BRAND_LURE_MAX_LEN[brand]
                pos = cand.find(brand)
                while pos != -1:
                    left_parts = _segment_lures(cand[:pos], lures, min_l, max_l)
                    if left_parts is not None:
                        right_parts = _segment_lures(cand[pos + len(brand):], lures, min_l, max_l)
                        if right_parts is not None and (left_parts or right_parts):
                            found = ", ".join(left_parts + right_parts)
                            return (f"The host combines '{brand}' with suspicious lure word(s) '{found}', "
                                    f"but {p.registered_domain or p.host} is not an official {brand} domain.")
                    pos = cand.find(brand, pos + 1)
    # Separate brand token + lure token in host.
    for tok in htoks:
        raw = tok.lower()
        candidates = {raw} | _spoof_candidates(tok)
        for brand in BRANDS:
            if _is_official_for_brand(brand, p, host_group=grp) or _is_unrelated_brand_domain(brand, p) or _skip_ambiguous_brand(brand, p):
                continue
            matched = any(_match_brand_token(c, brand) for c in candidates if c.isascii())
            if not matched:
                continue
            if brand in AMBIGUOUS_BRANDS and len(brand) < 5 and raw != brand:
                continue
            lures = _lure_tokens_for_brand(brand, low_htoks)
            if lures:
                return (f"The host combines '{brand}' with suspicious lure word '{lures[0]}', "
                        f"but {p.registered_domain or p.host} is not an official {brand} domain.")
    return None


def _brand_spoof_host(p: URLParts, f: dict) -> str | None:
    """Direct-High: character substitution (0/o, 1/l/i, rn/m, vv/w), l/i swap (>=7 chars), or Unicode homoglyph."""
    if not p.host_nowww or p.is_ip:
        return None
    grp = classify_host(p)
    for tok in _decoded_host_tokens(p.host_nowww):
        raw = tok.lower()
        cands = _spoof_candidates(tok)
        for cand in cands:
            if cand not in BRANDS:
                continue
            if _is_official_for_brand(cand, p, host_group=grp) or _is_unrelated_brand_domain(cand, p) or _skip_ambiguous_brand(cand, p):
                continue
            if cand in AMBIGUOUS_BRANDS and len(cand) < 5:
                continue
            return (f"The host contains '{tok}', which imitates the brand '{cand}' using "
                    "look-alike or substituted characters.")
        # l/i swap for brands of length >= 7 (including ambiguous brands like 'mandiri' outside C2 suffixes).
        for norm in ({raw} | cands):
            if not (norm.isascii() and norm.isalpha()) or len(norm) < 7:
                continue
            folded = norm.replace("l", "i")
            for brand in _LI_FOLD_BRANDS.get(folded, ()):
                if raw == brand:
                    continue
                if _is_official_for_brand(brand, p, host_group=grp) or _is_unrelated_brand_domain(brand, p) or _skip_ambiguous_brand(brand, p):
                    continue
                return (f"The host contains '{tok}', which imitates the brand '{brand}' by "
                        "swapping 'l'/'i' characters.")
    return None


def _brand_typo_host(p: URLParts, f: dict) -> str | None:
    """Strong (+1 tier, not direct High): edit distance 1 to a non-ambiguous >=6-letter brand."""
    if not p.host_nowww or p.is_ip:
        return None
    grp = classify_host(p)
    for tok in _decoded_host_tokens(p.host_nowww):
        low = tok.lower()
        if not (low.isascii() and low.isalpha()):
            continue
        if low in _TYPO_SAFE_WORDS or low in BRANDS:
            continue
        ln = len(low)
        # Only compare brands within length +/- 1 (fast).
        cand_brands = (
            _NON_AMBIGUOUS_BRANDS_BY_LEN.get(ln - 1, [])
            + _NON_AMBIGUOUS_BRANDS_BY_LEN.get(ln, [])
            + _NON_AMBIGUOUS_BRANDS_BY_LEN.get(ln + 1, [])
        )
        if not cand_brands:
            continue
        if any(c in BRANDS for c in _spoof_candidates(low)):
            continue
        for brand in cand_brands:
            if _is_official_for_brand(brand, p, host_group=grp) or _is_unrelated_brand_domain(brand, p):
                continue
            if _damerau_levenshtein_is_one(low, brand):
                return (f"The host contains '{low}', which is very similar to '{brand}' "
                        f"(possible typo imitation) on non-official domain {p.registered_domain or p.host}.")
    return None


def brand_in_domain_match(p: URLParts) -> str | None:
    """Matched brand keyword in an unofficial registered domain, or None."""
    if not p.domain:
        return None
    htoks = _tokens(p.host_nowww)
    return _match_brand(_tokens(p.domain), p, host_tokens=htoks,
                        skip_ambiguous_on_gov=True)


def _brand_in_domain(p: URLParts, f: dict) -> str | None:
    # Deliberately WEAK as a rule (never escalates Medium -> High by itself); in hybrid.py,
    # non-ambiguous brand_in_domain sets a minimum Medium floor.
    brand = brand_in_domain_match(p)
    if brand:
        return (f"The domain name {p.registered_domain} contains '{brand}' but is not an official "
                f"{brand} domain.")
    return None


def _brand_in_path(p: URLParts, f: dict) -> str | None:
    # Weak: a brand in the path is common on legitimate sites (github.com/paypal/...).
    text = unquote_plus(f"{p.path} {p.query}")
    brand = _match_brand(_tokens(text), p)
    if brand:
        return (f"'{brand}' appears in the path, but the site is {p.registered_domain or p.host}. "
                "Common on legitimate pages too; on its own it means little.")
    return None


def _embedded_url_in_path(p: URLParts, f: dict) -> str | None:
    if _is_archive(p):
        return None  # see ARCHIVE_DOMAINS; archived_copy explains these URLs
    e = _embedded_host(p)
    if e:
        return (f"The path contains another full address ({e[0]}) on a different site. This can hide "
                "where the link really leads.")
    return None


def _archived_copy(p: URLParts, f: dict) -> str | None:
    if not _is_archive(p):
        return None
    e = _embedded_host(p)
    if e:
        return f"This is an archived copy of a page on {e[0]}, served by {p.registered_domain or p.host}."
    return None


def _url_in_query(p: URLParts, f: dict) -> str | None:
    # Weak by design: ?next=, ?url=, ?redirect= with a full address are normal on login pages,
    # but can also be open redirects. Relative values (?next=/dashboard) do not fire.
    try:
        pairs = parse_qsl(p.query, keep_blank_values=True)
    except ValueError:
        return None
    for key, val in pairs:
        v = val.strip()
        for _ in range(2):  # also catch one extra level of %-encoding
            if _ABS_URL_RE.match(v):
                return (f"The query parameter '{key[:30]}' contains a full web address, so the page may "
                        "forward you to another site.")
            v = unquote(v)
    return None


def _no_https(p: URLParts, f: dict) -> str | None:
    if p.has_scheme and p.scheme == "http":
        return "The link uses plain http, so the connection is not encrypted. Many phishing sites use https too, so this is a weak sign."
    return None


def _keywords(p: URLParts, f: dict) -> str | None:
    if f["url_suspicious_keyword_count"] < MIN_KEYWORDS:
        return None
    low = p.text.lower()
    found = [w for w in SUSPICIOUS_KEYWORDS if w in low][:4]
    return f"The address contains several words often used in phishing ({', '.join(found)})."


def _long_or_encoded(p: URLParts, f: dict) -> str | None:
    why = []
    if p.raw_length > LONG_URL_CHARS:
        why.append(f"it is very long ({p.raw_length} characters)")
    if f["url_num_pct_encoded"] > MAX_PCT_ENCODED:
        why.append(f"it has {f['url_num_pct_encoded']} percent-encoded characters")
    if f["url_has_hex_run"]:
        why.append("it contains a long hexadecimal string")
    if why:
        return "The address may be obfuscated: " + "; ".join(why) + "."
    return None


def _risky_extension(p: URLParts, f: dict) -> str | None:
    path = p.path.lower()
    for ext in RISKY_DOWNLOAD_EXTENSIONS:
        if path.endswith(ext):
            return f"The link points to a '{ext}' file, which can install software or hide malware."
    return None


def _deep_subdomains(p: URLParts, f: dict) -> str | None:
    why = []
    if f["host_num_subdomains"] >= DEEP_SUBDOMAINS:
        why.append(f"{f['host_num_subdomains']} subdomain levels")
    if f["host_num_hyphens"] >= MANY_HYPHENS:
        why.append(f"{f['host_num_hyphens']} hyphens")
    if p.port_invalid or (p.port is not None and p.port not in STANDARD_PORTS):
        why.append("a non-standard port")
    if why:
        return "The host has an unusual structure: " + ", ".join(why) + "."
    return None


def _shortener(p: URLParts, f: dict) -> str | None:
    if p.registered_domain in SHORTENERS:
        return (f"{p.registered_domain} is a link shortener. The real destination cannot be checked "
                "without visiting it, which TahanKlik never does.")
    return None


def _has_apk_in_path(p: URLParts) -> bool:
    path_low = unquote(p.path).lower()
    return any(seg.endswith(".apk") for seg in path_low.split("/") if seg)


def _apk_lure_found(p: URLParts) -> str | None:
    text_low = unquote_plus(f"{p.host_nowww} {p.path} {p.query}").lower()
    toks = _tokens(text_low)
    for t in toks:
        if t in APK_LURE_KEYWORDS:
            return t
    for kw in APK_LURE_KEYWORDS:
        if len(kw) >= 6 and kw in text_low:
            return kw
    return None


def _apk_lure_download(p: URLParts, f: dict) -> str | None:
    if classify_host(p) == "A" or not _has_apk_in_path(p):
        return None
    lure = _apk_lure_found(p)
    if not lure:
        return None
    return (f"Tautan mengarah ke file aplikasi Android (.apk) dengan kata umpan '{lure}' di luar "
            "domain resmi. Modus ini sering dipakai untuk menyebarkan malware pencuri OTP/SMS.")


def _apk_download(p: URLParts, f: dict) -> str | None:
    if classify_host(p) == "A" or not _has_apk_in_path(p):
        return None
    if _apk_lure_found(p):
        return None  # already escalated by apk_lure_download (avoid double-counting)
    return ("Tautan mengarah langsung ke file aplikasi Android (.apk) di luar domain resmi. "
            "Jangan pasang aplikasi dari tautan pesan singkat.")


def _abused_hosting(p: URLParts, f: dict) -> str | None:
    if not is_abused_free_host(p):
        return None
    return ("Alamat ini memakai layanan DNS dinamis atau hosting gratis yang sering disalahgunakan "
            "untuk membuat situs phishing sementara.")


def _host_lure_no_brand(p: URLParts, f: dict) -> str | None:
    if not p.host_nowww or p.is_ip or classify_host(p) == "A":
        return None
    htoks = _tokens(p.host_nowww)
    htok_set = set(htoks)
    is_gov = _is_gov_or_edu_suffix(p)
    for t in htoks:
        if t in HOST_LURE_SINGLE:
            if is_gov and t in _GOV_EXEMPT_HOST_LURES:
                continue
            return (f"Nama host mengandung kata umpan '{t}' yang sering dipakai pada tautan "
                    "penipuan, spam, atau konten berbahaya.")
    for a, b in HOST_LURE_PHRASES:
        if a in htok_set and b in htok_set:
            if is_gov and b in _GOV_EXEMPT_HOST_LURES:
                continue
            return (f"Nama host mengandung frasa umpan '{a} {b}' yang sering dipakai pada tautan "
                    "penipuan atau hadiah palsu.")
    return None


# ---------------------------------------------------------------- registry

@dataclass(frozen=True)
class Rule:
    name: str
    strength: str          # "strong" | "weak" | "info"
    description: str
    check: Callable[[URLParts, dict], str | None]
    direct_high: bool = False

    @property
    def weight(self) -> int:
        return WEIGHTS[self.strength]


RULES: tuple[Rule, ...] = (
    Rule("ip_host", "strong", "Host is an IP address (IPv4, IPv6, or decimal/hex/octal IPv4)", _ip_host),
    Rule("at_in_host", "strong", "'@' before the host hides the real destination", _at_in_host),
    Rule("brand_in_userinfo", "strong", "Official brand domain appears before '@' on a non-official destination host", _brand_in_userinfo, direct_high=True),
    Rule("lookalike_host", "strong", "Host label mixes scripts (e.g. Latin + Cyrillic), also after punycode decoding", _lookalike_host),
    Rule("official_domain_in_subdomain", "strong", "Official brand domain embedded as labels in the subdomain of an unofficial domain", _official_domain_in_subdomain, direct_high=True),
    Rule("hyphenated_official_domain", "strong", "Official brand domain written with hyphens inside an unofficial host label", _hyphenated_official_domain, direct_high=True),
    Rule("brand_spoof_host", "strong", "Host imitates a brand via character substitution (0/o, 1/l/i, rn/m), l/i swap (>= 7 chars), or Unicode homoglyph", _brand_spoof_host, direct_high=True),
    Rule("brand_lure_host", "strong", "Non-official host combines a brand token with a phishing lure keyword (separate or concatenated)", _brand_lure_host, direct_high=True),
    Rule("brand_typo_host", "strong", "Host token is edit distance 1 from a non-ambiguous brand (>= 6 chars)", _brand_typo_host),
    Rule("brand_in_subdomain", "strong", "Brand keyword in the subdomain of a non-official domain", _brand_in_subdomain),
    Rule("brand_in_hosting_subdomain", "weak", "Brand token (with service/support word for ambiguous brands) in Group C hosting subdomain (minimum Medium)", _brand_in_hosting_subdomain),
    Rule("embedded_url_in_path", "strong", "Path embeds a URL to a different registered domain (archive services excepted)", _embedded_url_in_path),
    Rule("idn_host", "weak", "Single-script non-ASCII or punycode host", _idn_host),
    Rule("brand_in_domain", "weak", "Brand keyword inside a non-official registered domain name", _brand_in_domain),
    Rule("brand_in_path", "weak", "Brand keyword in the path/query of a non-official domain", _brand_in_path),
    Rule("url_in_query", "weak", "A query value is a full absolute URL", _url_in_query),
    Rule("no_https", "weak", "Scheme is plain http", _no_https),
    Rule("keywords", "weak", f">= {MIN_KEYWORDS} distinct suspicious keywords", _keywords),
    Rule("long_or_encoded", "weak", f"> {LONG_URL_CHARS} chars, > {MAX_PCT_ENCODED} %-encoded chars, or a long hex run", _long_or_encoded),
    Rule("risky_extension", "weak", "Path ends in an executable/archive extension", _risky_extension),
    Rule("deep_subdomains", "weak", f">= {DEEP_SUBDOMAINS} subdomains, >= {MANY_HYPHENS} hyphens, or non-standard port", _deep_subdomains),
    Rule("shortener", "info", "Known link shortener", _shortener),
    Rule("archived_copy", "info", "Archive/cache service showing a copy of another site", _archived_copy),
    Rule("apk_lure_download", "strong", "APK file outside Group A combined with lure keyword", _apk_lure_download, direct_high=True),
    Rule("apk_download", "strong", "APK file outside Group A (+1 tier)", _apk_download),
    Rule("abused_hosting", "info", "Dynamic DNS / free hosting frequently abused for phishing (minimum Medium)", _abused_hosting),
    Rule("host_lure_no_brand", "weak", "Brandless lure word/phrase in host (Low->Medium; Medium->High in Group C or abused hosting)", _host_lure_no_brand),
)
RULES_BY_NAME = {r.name: r for r in RULES}


@dataclass(frozen=True)
class RuleHit:
    name: str
    strength: str
    weight: int
    reason: str
    direct_high: bool = False


@dataclass(frozen=True)
class RuleReport:
    hits: tuple[RuleHit, ...]
    parse_error: bool

    @property
    def score(self) -> int:
        return sum(h.weight for h in self.hits)

    def count(self, strength: str) -> int:
        return sum(1 for h in self.hits if h.strength == strength)

    @property
    def strong(self) -> int:
        return self.count("strong")

    @property
    def weak(self) -> int:
        return self.count("weak")

    @property
    def info(self) -> int:
        return self.count("info")

    @property
    def has_direct_high(self) -> bool:
        return any(h.direct_high for h in self.hits)


def evaluate_parts(p: URLParts, f: dict) -> RuleReport:
    hits = []
    for rule in RULES:
        try:
            reason = rule.check(p, f)
        except Exception:  # a rule bug must never crash the app (and must not echo the URL)
            reason = None
        if reason:
            hits.append(RuleHit(rule.name, rule.strength, rule.weight, reason, rule.direct_high))
    return RuleReport(tuple(hits), bool(p.parse_error))


def evaluate_rules(url: object) -> RuleReport:
    """Evaluate every rule on a URL string. Never raises; never fetches; never logs."""
    p, f = analyze(url)
    return evaluate_parts(p, f)



