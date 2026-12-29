"""Hybrid risk assessment (ML base tier + host-group policy + rule escalation).

    assess(url) -> Assessment

Method (active v3 model in models/tahanklik_v3.joblib with src/hybrid_config_v3_selected.json):
1. The model score is evaluated with group-specific cut-points derived from TRAIN out-of-fold
   scores (group_d_homepage, group_d_path, group_c):
     High   : score >= high
     Low    : score <  low
     Medium : in between
2. Host-group policy (deliberate change to "rules never lower" for official/popular/hosting hosts):
     Group C (public hosting, checked first): use model score, NO subdomain cap; never official.
     Group B (official user-content/shortlink, or generic shorteners, checked before A):
             ignore model score -> base tier Medium, with clear user-content/shortener reason.
     Group A (regular official brand domain): ignore model score -> base tier Low, EXCEPT
             when it is a known redirector or its query forwards to another brand's domain
             (then base tier Medium with a clear redirect reason).
     Group D (other hosts): use model score (temporary Phase 1 subdomain cap disabled in v3).
3. In all groups, rules can escalate upward:
     direct-High strong hit -> High immediately (brand_in_userinfo, official_domain_in_subdomain,
                               hyphenated_official_domain, brand_spoof_host, brand_lure_host,
                               apk_lure_download)
     >= 2 strong hits       -> High
     1 strong hit           -> one tier up
     >= 3 weak hits         -> Low becomes Medium (weak rules alone never produce High)
     info hits              -> no tier change
4. Rejected / unparseable input -> "Unknown" (Cannot analyze), never a guess.

Tiers are RISK INDICATORS, not verdicts; "Low" never means safe.
Nothing here logs, stores or transmits the URL. Only the model is cached, never inputs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.features import analyze
from src.rules import (AMBIGUOUS_BRANDS, CRUX_TOP10K_BOTH, POPULAR_DOMAINS, RuleHit,
                       brand_in_domain_match, classify_host, evaluate_parts,
                       is_abused_free_host, is_generic_shortener, is_group_b_brand_host,
                       is_group_b_content_homepage, official_redirect_reason)

ROOT = Path(__file__).resolve().parents[1]
V3_MODEL_PATH = ROOT / "models" / "tahanklik_v3.joblib"
CONFIG_PATH = Path(__file__).with_name("hybrid_config_v3_selected.json")

TIERS = ("Low", "Medium", "High")
TIER_LABELS = {"Low": "Low risk indicators", "Medium": "Medium risk indicators",
               "High": "High risk indicators", "Unknown": "Cannot analyze"}
SUMMARIES = {
    "High": ("High risk indicators. Several signs commonly seen in phishing were found. Do not enter "
             "passwords or payment details unless you have verified the site another way."),
    "Medium": ("Medium risk indicators. Some signs commonly seen in phishing were found. Check the "
               "address carefully before trusting it."),
    "Low": ("Low risk indicators. Few signs commonly seen in phishing were found. This does not mean "
            "the site is safe: sekitar 14% URL phishing pada uji v3 (model saja) tetap mendapat skor serendah ini."),
    "Unknown": "Cannot analyze this input. Enter a full web address such as https://example.com.",
}
NOTE_HOSTNAME_ONLY = ("The model score is based on the hostname only (its length, subdomains, characters "
                      "and top-level domain). The path and query are checked by the rules, not by the model.")
NOTE_SUBDOMAIN = ("This address has a subdomain. The ML score may be inflated for subdomains: almost all "
                  "legitimate sites in the training data were bare domains, so the model tends to over-rate "
                  "subdomains of real sites (such as docs.python.org).")
NOTE_SHORTENER = ("This is a shortened link. Its real destination cannot be checked without visiting it, "
                  "which TahanKlik never does.")
NOTE_OFFICIAL_BRAND = ("Model score was ignored because this is an official brand domain (Group A). "
                       "Strong rules still apply.")
NOTE_USER_CONTENT_OFFICIAL = (
    "Layanannya resmi, tetapi isi atau tujuan link ini dibuat pengguna atau tidak terlihat dari alamatnya."
)
NOTE_USER_CONTENT_GENERIC = (
    "Layanan ini berisi konten buatan pengguna atau file yang tujuan/isinya tidak terlihat dari alamatnya."
)
NOTE_GROUP_B_HOMEPAGE_LOW = (
    "Halaman depan layanan konten/dokumen populer; halaman isi dan subdomainnya tetap dinilai Perlu diperiksa."
)
NOTE_BRAND_IN_DOMAIN_FLOOR = (
    "Nama domain memuat merek terkenal namun bukan domain resmi merek tersebut; minimal Perlu diperiksa."
)
NOTE_BRAND_HOSTING_FLOOR = (
    "Nama merek muncul sebagai kata terpisah di layanan hosting gratis; minimal Medium."
)
NOTE_SHORTENER_GROUP_B = (
    "Ini adalah pemendek link. Tujuan aslinya tidak terlihat dari alamatnya tanpa membukanya, "
    "dan kami tidak pernah membuka link tersebut."
)
NOTE_SUBDOMAIN_CAPPED = (
    "Temporary Phase 1 rule: the model-only tier was capped at Medium for this non-hosting subdomain "
    "because the current model over-flags subdomains. Re-evaluate in Phase 2 after retraining."
)
NOTE_IP_HOST = (
    "Model score was skipped because the host is an IP address; base tier is set to Medium so the "
    "ip_host rule escalates it to High."
)
NOTE_V2_MODEL = (
    "Model v3 menilai fitur URL kanonis (huruf kecil, tanpa skema/www/trailing slash, query terurut; "
    "platform hosting publik disamarkan sebagai 'hosting')."
)
NOTE_POPULAR_SITE = (
    "Skor model diabaikan karena domain ini termasuk daftar situs terkenal yang dikurasi manual. "
    "Aturan kuat tetap berlaku."
)
NOTE_CRUX_TOP10K = (
    "Hasil dari skor model dibatasi maksimal Medium karena domain ini termasuk 10.000 besar CrUX global "
    "dan Indonesia (Google CrUX, CC BY 4.0). Aturan kuat tetap dapat menaikkan risiko ke High."
)
NOTE_ABUSED_HOSTING = (
    "Hasil dasar ditetapkan minimal Medium karena memakai layanan DNS dinamis atau hosting gratis "
    "yang sering disalahgunakan."
)
NOTE_HOST_LURE_NO_BRAND = (
    "Nama host memuat kata umpan tanpa merek; risiko dinaikkan sesuai kelompok host."
)

STRONG_FOR_HIGH = 2   # >= this many strong hits -> High
WEAK_FOR_MEDIUM = 3   # >= this many weak hits -> at least Medium


@dataclass(frozen=True)
class Assessment:
    tier: str
    tier_label: str
    summary: str
    base_tier: str | None
    ml_score: float | None
    escalation: str | None
    rule_hits: tuple[RuleHit, ...]
    rule_score: int
    strong_hits: int
    weak_hits: int
    notes: tuple[str, ...]
    cut_points: dict = field(default_factory=dict)
    model_version: str = ""
    config_version: str = ""
    host_group: str = ""
    reject_reason: str | None = None


# ------------------------------------------------------------------ config / model

@lru_cache(maxsize=1)
def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_verified_model(path: Path, expected_sha256: str | None = None) -> dict:
    """Verify SHA-256 BEFORE unpickling a joblib model file (pickle can run arbitrary code)."""
    import joblib
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    if expected_sha256:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"Model SHA-256 mismatch for {p.name}: expected {expected_sha256}, got {actual}")
    return joblib.load(p)


@lru_cache(maxsize=1)
def _model_bundle() -> dict:
    cfg = load_config()
    model_rel = cfg.get("model_path")
    model_path = (ROOT / model_rel) if model_rel else V3_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return load_verified_model(model_path, expected_sha256=cfg.get("model_sha256"))


# ------------------------------------------------------------------ tier logic (pure, tested exhaustively)

def base_tier(score: float, low: float, high: float) -> str:
    if score >= high:
        return "High"
    if score < low:
        return "Low"
    return "Medium"


def escalate(base: str, strong: int, weak: int, direct_high: bool = False) -> tuple[str, str | None]:
    """Final tier from the base tier and rule counts. Never lower than `base`."""
    i = TIERS.index(base)
    reasons = []
    if direct_high:
        j = 2
        reasons.append("a high-confidence rule indicator")
    elif strong >= STRONG_FOR_HIGH:
        j = 2
        reasons.append(f"{strong} strong rule indicators")
    elif strong == 1:
        j = min(i + 1, 2)
        reasons.append("1 strong rule indicator")
    else:
        j = i
    if weak >= WEAK_FOR_MEDIUM and j == 0:
        j = 1
        reasons.append(f"{weak} weak rule indicators")
    j = max(i, j)  # rules never lower the tier
    if j == i:
        return base, None
    return TIERS[j], f"Raised from {base} to {TIERS[j]}: " + " and ".join(reasons) + "."


# ------------------------------------------------------------------ public API

def assess(url: object, bundle: dict | None = None, config: dict | None = None) -> Assessment:
    """Hybrid assessment of one URL string. Never raises, fetches, logs or stores the URL.

    Phase 1 deliberate change to 'risk only goes up' (to be re-evaluated after Phase 2 retraining):
    - Group C (public hosting): model score used with no subdomain cap; never treated as official.
    - Group B (official user-content/shortlink or generic shortener): model score ignored -> base tier Medium.
    - Group A (official brand domain): model score ignored -> base tier Low (Medium on external redirects).
    - Group D (other hosts): model score used, capped at Medium for subdomains with no strong rule.
    """
    cfg = config or load_config()
    cuts = {"low": cfg["cut_points"]["low"], "high": cfg["cut_points"]["high"]}
    p, f = analyze(url)
    report = evaluate_parts(p, f)
    common = dict(rule_hits=report.hits, rule_score=report.score, strong_hits=report.strong,
                  weak_hits=report.weak, config_version=cfg["version"])
    if p.parse_error:
        return Assessment(tier="Unknown", tier_label=TIER_LABELS["Unknown"], summary=SUMMARIES["Unknown"],
                          base_tier=None, ml_score=None, escalation=None, notes=(),
                          cut_points=cuts, reject_reason=p.reject_reason or None, **common)

    b = bundle or _model_bundle()
    is_v2 = b.get("schema") == "v2"
    use_sub_cap = bool(cfg.get("use_subdomain_cap", b.get("use_subdomain_cap", not is_v2)))
    host_group = classify_host(p)
    rd = (p.registered_domain or "").lower()
    abused = is_abused_free_host(p)
    notes = [NOTE_V2_MODEL if is_v2 else NOTE_HOSTNAME_ONLY]
    if f["host_num_subdomains"] >= 1 and not is_v2:
        notes.append(NOTE_SUBDOMAIN)

    if is_v2:
        from src.canonical import canonicalize_url, extract_v2_features, threshold_group
        c = canonicalize_url(url)
        if c is not None and "cut_points_by_group" in cfg:
            tg = threshold_group(c)
            if tg in cfg["cut_points_by_group"]:
                cuts = dict(cfg["cut_points_by_group"][tg])
    else:
        c = None

    if p.is_ip:
        # IP hosts are excluded from v2/v3 training and never scored by the model; base Medium -> ip_host raises to High.
        score = None
        base = "Medium"
        notes.append(NOTE_IP_HOST)
    else:
        import pandas as pd
        if is_v2:
            vf = extract_v2_features(c)
            vf["host_for_ngram"] = c["host_for_ngram"]
            vf["path_for_ngram"] = c["path_for_ngram"]
            X = pd.DataFrame([vf])[b["feature_columns"]]
        else:
            X = pd.DataFrame([f])[b["feature_columns"]]
        if "tld" in X.columns:
            X["tld"] = X["tld"].astype(str)
        score = float(b["pipeline"].predict_proba(X)[0, 1])

        if host_group == "A":
            redir_note = official_redirect_reason(p)
            if redir_note:
                base = "Medium"
                notes.append(redir_note)
            else:
                base = "Low"
                notes.append(NOTE_OFFICIAL_BRAND)
        elif host_group == "B":
            base = "Medium"
            if is_generic_shortener(p):
                notes.append(NOTE_SHORTENER_GROUP_B)
            elif is_group_b_brand_host(p):
                notes.append(NOTE_USER_CONTENT_OFFICIAL)
            else:
                notes.append(NOTE_USER_CONTENT_GENERIC)
        elif host_group == "D" and is_group_b_content_homepage(p) and not abused:
            base = "Low"
            notes.append(NOTE_GROUP_B_HOMEPAGE_LOW)
        elif (host_group == "D" and rd in POPULAR_DOMAINS and not abused
              and (not (rd.endswith(".go.id") or rd.endswith(".ac.id")) or p.host_nowww.lower() == rd)):
            base = "Low"
            notes.append(NOTE_POPULAR_SITE)
        else:
            base = base_tier(score, cuts["low"], cuts["high"])
            inst_bare_ok = (not (rd.endswith(".go.id") or rd.endswith(".ac.id")) or p.host_nowww.lower() == rd)
            if host_group == "D" and rd in CRUX_TOP10K_BOTH and inst_bare_ok and not abused and base == "High":
                base = "Medium"
                notes.append(NOTE_CRUX_TOP10K)
            # Temporary Phase 1 cap for Group D subdomains without strong indicators (v1 only; disabled in v2/v3).
            elif use_sub_cap and host_group == "D" and f["host_num_subdomains"] >= 1 and base == "High" and report.strong == 0:
                base = "Medium"
                notes.append(NOTE_SUBDOMAIN_CAPPED)

    if abused and base == "Low":
        base = "Medium"
        notes.append(NOTE_ABUSED_HOSTING)

    tier, why = escalate(base, report.strong, report.weak, direct_high=report.has_direct_high)
    # Non-ambiguous brand inside an unofficial registered domain: minimum Medium (never escalates Medium -> High alone).
    if host_group != "A" and tier == "Low":
        bid = brand_in_domain_match(p)
        if bid and bid not in AMBIGUOUS_BRANDS:
            tier = "Medium"
            why = why or f"Raised from Low to Medium: non-ambiguous brand_in_domain ('{bid}')."
            notes.append(NOTE_BRAND_IN_DOMAIN_FLOOR)
    # Langkah 0: brand token (with qualifying keyword for ambiguous brands) in Group C hosting subdomain -> min Medium.
    if host_group == "C" and tier == "Low" and any(h.name == "brand_in_hosting_subdomain" for h in report.hits):
        tier = "Medium"
        why = why or "Raised from Low to Medium: brand_in_hosting_subdomain."
        notes.append(NOTE_BRAND_HOSTING_FLOOR)
    # B3: brandless host lure raises Low -> Medium; in Group C or abused hosting, raises Medium -> High.
    if any(h.name == "host_lure_no_brand" for h in report.hits):
        if tier == "Low":
            tier = "Medium"
            why = why or "Raised from Low to Medium: host_lure_no_brand."
            notes.append(NOTE_HOST_LURE_NO_BRAND)
        elif tier == "Medium" and (host_group == "C" or abused):
            tier = "High"
            why = (why + " " if why else "") + "Raised from Medium to High: host_lure_no_brand on Group C/abused hosting."
            notes.append(NOTE_HOST_LURE_NO_BRAND)
    if any(h.name == "shortener" for h in report.hits):
        notes.append(NOTE_SHORTENER)
    return Assessment(tier=tier, tier_label=TIER_LABELS[tier], summary=SUMMARIES[tier], base_tier=base,
                      ml_score=score, escalation=why, notes=tuple(notes), cut_points=cuts,
                      model_version=b.get("version", ""), host_group=host_group, **common)
