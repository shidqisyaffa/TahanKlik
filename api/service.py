"""Penerjemah hasil src.hybrid.assess ke format respons JSON bahasa Indonesia TahanKlik."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from api import texts
from src import hybrid
from src.features import url_parts
from src.hybrid import Assessment, assess, base_tier
from src.presentation import defang
from src.rules import RuleHit, _DOMAIN_OWNING_BRANDS

MAX_REASONS = 5
_HOST_BRAND_RULES = frozenset({
    "brand_in_userinfo",
    "official_domain_in_subdomain",
    "hyphenated_official_domain",
    "brand_spoof_host",
    "brand_lure_host",
    "brand_typo_host",
    "brand_in_subdomain",
    "brand_in_hosting_subdomain",
    "brand_in_domain",
})
_WEAK_NOISE_CODES = frozenset({
    "no_https",
    "long_or_encoded",
    "keywords",
    "deep_subdomains",
    "brand_in_path",
    "url_in_query",
})
_SECONDARY_BRAND_ALIASES = frozenset({
    "brimo", "mybca", "livin", "wondr", "djp", "coretax",
    "bpjamsostek", "jntexpress", "posindonesia", "cimb", "freefire",
})
_EXTRA_INVISIBLE_CPS = frozenset({0x034F, 0x180E})

# Ekstraksi nama merek dari teks alasan src/rules.py tanpa menyalin logika deteksi.
_BRAND_PATTERNS: dict[str, re.Pattern[str]] = {
    "brand_in_userinfo": re.compile(r"uses the official ([a-z0-9]+) domain '([^']+)'"),
    "official_domain_in_subdomain": re.compile(r"The official ([a-z0-9]+) domain '([^']+)'"),
    "hyphenated_official_domain": re.compile(r"imitates the official ([a-z0-9]+) domain '([^']+)'"),
    "brand_spoof_host": re.compile(r"brand '([a-z0-9]+)'"),
    "brand_lure_host": re.compile(r"combines '([a-z0-9]+)'"),
    "brand_typo_host": re.compile(r"very similar to '([a-z0-9]+)'"),
    "brand_in_subdomain": re.compile(r"^'([a-z0-9]+)' appears in the subdomain"),
    "brand_in_hosting_subdomain": re.compile(r"^'([a-z0-9]+)' appears "),
    "brand_in_domain": re.compile(r"contains '([a-z0-9]+)'"),
    "brand_in_path": re.compile(r"^'([a-z0-9]+)' appears in the path"),
}
_EMBEDDED_TARGET_RE = re.compile(r"\(([^)]+)\)")


def _reject_constants(val: str) -> None:
    raise ValueError("Invalid JSON constant")


def parse_check_payload(raw_body: bytes, max_url_length: int) -> tuple[str | None, str | None, str | None]:
    """Return (url, None, None) when valid, else (None, error_code, indonesian_message)."""
    try:
        decoded = raw_body.decode("utf-8")
    except UnicodeDecodeError:
        return None, "bad_json", texts.API_ERRORS["bad_json"]
    if "\x00" in decoded:
        return None, "url_bad_chars", texts.API_ERRORS["url_bad_chars"]
    try:
        data = json.loads(decoded, parse_constant=_reject_constants)
    except (ValueError, TypeError, RecursionError):
        return None, "bad_json", texts.API_ERRORS["bad_json"]
    if not isinstance(data, dict) or set(data.keys()) != {"url"}:
        return None, "bad_field", texts.API_ERRORS["bad_field"]
    url = data["url"]
    if not isinstance(url, str):
        return None, "url_not_string", texts.API_ERRORS["url_not_string"]
    if "\x00" in url or any(0xD800 <= ord(ch) <= 0xDFFF for ch in url):
        return None, "url_bad_chars", texts.API_ERRORS["url_bad_chars"]
    if len(url) > max_url_length:
        return None, "url_too_long", texts.API_ERRORS["url_too_long"]
    return url, None, None


def _escape_invisible(text: str) -> str:
    """Replace invisible, bidi, separator, and control chars with visible [U+XXXX] codes."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in _EXTRA_INVISIBLE_CPS or unicodedata.category(ch) in ("Cf", "Cc", "Zl", "Zp"):
            out.append(f"[U+{cp:04X}]")
        else:
            out.append(ch)
    return "".join(out)


def _safe_display(url_text: str) -> str:
    return _escape_invisible(defang(url_text.strip()))


def _extract_brand(hit: RuleHit) -> str | None:
    rx = _BRAND_PATTERNS.get(hit.name)
    if not rx:
        return None
    m = rx.search(hit.reason)
    return m.group(1) if m else None


def _brand_label_and_official(brand: str | None) -> tuple[str, dict[str, str] | None]:
    if not brand:
        return texts.GENERIC_BRAND_LABEL, None
    info = texts.BRAND_OFFICIAL_DISPLAY.get(brand)
    if info is None:
        return texts.GENERIC_BRAND_LABEL, None
    return info["merek"], {"merek": info["merek"], "domain": info["domain"]}


def _official_brand_name_for_domain(rd: str) -> str:
    owners = sorted(_DOMAIN_OWNING_BRANDS.get(rd.lower(), ()))
    if not owners:
        return texts.GENERIC_BRAND_LABEL
    rd_low = rd.lower()
    for b in owners:
        info = texts.BRAND_OFFICIAL_DISPLAY.get(b)
        if info and info["domain"] == rd_low and b not in _SECONDARY_BRAND_ALIASES:
            return info["merek"]
    for b in owners:
        info = texts.BRAND_OFFICIAL_DISPLAY.get(b)
        if info and info["domain"] == rd_low:
            return info["merek"]
    info = texts.BRAND_OFFICIAL_DISPLAY.get(owners[0])
    return info["merek"] if info else texts.GENERIC_BRAND_LABEL


def _format_rule_reason(hit: RuleHit, target_domain: str) -> str:
    brand = _extract_brand(hit)
    merek, official = _brand_label_and_official(brand)
    domain_resmi = official["domain"] if official else texts.GENERIC_SITE_LABEL
    tujuan = target_domain or texts.GENERIC_SITE_LABEL

    if hit.name == "ip_host" and "disguised" in hit.reason:
        return texts.RULE_TEXTS["ip_host_disguised"]
    if hit.name in ("embedded_url_in_path", "archived_copy"):
        m = _EMBEDDED_TARGET_RE.search(hit.reason)
        if m:
            tujuan = m.group(1)
    return texts.RULE_TEXTS[hit.name].format(merek=merek, domain_resmi=domain_resmi, tujuan=tujuan)


def _translate_note(note: str, registered_domain: str) -> tuple[str, str] | None:
    """Return (kode, teks_id) for informative policy notes worth showing to users."""
    if note in texts.NOTE_TEXTS:
        if note in (
            hybrid.NOTE_HOSTNAME_ONLY,
            hybrid.NOTE_SUBDOMAIN,
            hybrid.NOTE_V2_MODEL,
            hybrid.NOTE_SUBDOMAIN_CAPPED,
        ):
            return None
        code_map = {
            hybrid.NOTE_OFFICIAL_BRAND: "situs_resmi_terdaftar",
            hybrid.NOTE_POPULAR_SITE: "situs_populer_pilihan",
            hybrid.NOTE_CRUX_TOP10K: "situs_sering_dikunjungi",
            hybrid.NOTE_USER_CONTENT_OFFICIAL: "konten_pengguna_resmi",
            hybrid.NOTE_USER_CONTENT_GENERIC: "konten_pengguna",
            hybrid.NOTE_GROUP_B_HOMEPAGE_LOW: "halaman_depan_layanan",
            hybrid.NOTE_SHORTENER_GROUP_B: "link_pendek_tersembunyi",
            hybrid.NOTE_SHORTENER: "link_pendek_tersembunyi",
            hybrid.NOTE_ABUSED_HOSTING: "layanan_gratis_rawan",
            hybrid.NOTE_HOST_LURE_NO_BRAND: "kata_pancingan_umum",
            hybrid.NOTE_BRAND_IN_DOMAIN_FLOOR: "merek_bukan_resmi",
            hybrid.NOTE_BRAND_HOSTING_FLOOR: "merek_hosting_gratis",
            hybrid.NOTE_IP_HOST: "alamat_angka",
        }
        teks = texts.NOTE_TEXTS[note]
        if note == hybrid.NOTE_OFFICIAL_BRAND:
            teks = teks.format(merek=_official_brand_name_for_domain(registered_domain))
        return code_map.get(note, "catatan_kebijakan"), teks

    # Dynamic redirect notes from src/rules.official_redirect_reason()
    if "Google AMP" in note:
        return "halaman_tampilan_cepat", texts.REDIRECT_NOTE_TEXTS["amp"]
    if "pengalih link" in note:
        return "halaman_perantara", texts.REDIRECT_NOTE_TEXTS["redirector"]
    if "mengarahkan Anda ke domain lain" in note:
        return "pengalihan_ke_situs_lain", texts.REDIRECT_NOTE_TEXTS["other_domain"]
    if "mengarahkan Anda ke alamat lain" in note:
        return "pengalihan_ke_alamat_lain", texts.REDIRECT_NOTE_TEXTS["other_address"]
    return None


def _model_tier_used(a: Assessment) -> str | None:
    """Effective tier contributed by the ML model for Group C/D (None if policy ignored score)."""
    if a.host_group not in ("C", "D") or a.ml_score is None:
        return None
    if hybrid.NOTE_POPULAR_SITE in a.notes or hybrid.NOTE_GROUP_B_HOMEPAGE_LOW in a.notes:
        return None
    low = a.cut_points.get("low")
    high = a.cut_points.get("high")
    if low is None or high is None:
        return None
    mt = base_tier(a.ml_score, low, high)
    if mt == "High" and hybrid.NOTE_CRUX_TOP10K in a.notes:
        return "Medium"
    return mt


def make_error_response(code: str, message: str, model_version: str = "") -> dict[str, Any]:
    meta = texts.TIER_TEXTS["tidak_dapat_diperiksa"]
    return {
        "tingkat": "tidak_dapat_diperiksa",
        "judul": meta["judul"],
        "ringkasan": message,
        "alasan": [{"kode": code, "kekuatan": "info", "teks": message}],
        "saran": list(meta["saran"]),
        "alamat": {"host": "", "domain_utama": "", "tampilan_aman": ""},
        "situs_resmi": None,
        "versi_model": model_version,
    }


def format_assessment(url: str, assessment: Assessment, model_version: str) -> dict[str, Any]:
    tingkat = texts.TIER_MAP[assessment.tier]
    meta = texts.TIER_TEXTS[tingkat]
    ver = assessment.model_version or model_version

    if assessment.tier == "Unknown":
        raw_reject = assessment.reject_reason or ""
        msg = texts.REJECT_REASON_TEXTS.get(raw_reject, texts.REJECT_REASON_TEXTS["Input bukan alamat web yang valid."])
        return make_error_response("alamat_tidak_valid", msg, model_version=ver)

    p = url_parts(url)
    target_domain = p.registered_domain or p.host
    # Gunakan input asli yang di-strip agar karakter tak terlihat di bagian mana pun tampil sebagai [U+XXXX].
    alamat = {
        "host": p.host,
        "domain_utama": target_domain,
        "tampilan_aman": _safe_display(url),
    }

    strong_items: list[dict[str, str]] = []
    weak_non_noise_items: list[dict[str, str]] = []
    weak_noise_items: list[dict[str, str]] = []
    info_items: list[dict[str, str]] = []
    seen_codes: set[str] = set()
    situs_resmi: dict[str, str] | None = None
    has_strong_rule = False

    for hit in assessment.rule_hits:
        if situs_resmi is None and hit.name in _HOST_BRAND_RULES:
            _, candidate = _brand_label_and_official(_extract_brand(hit))
            if candidate is not None:
                situs_resmi = candidate
        if hit.name in seen_codes:
            continue
        seen_codes.add(hit.name)
        item = {
            "kode": hit.name,
            "kekuatan": texts.STRENGTH_MAP[hit.strength],
            "teks": _format_rule_reason(hit, target_domain),
        }
        if hit.strength == "strong":
            has_strong_rule = True
            strong_items.append(item)
        elif hit.strength == "weak":
            if hit.name in _WEAK_NOISE_CODES:
                weak_noise_items.append(item)
            else:
                weak_non_noise_items.append(item)
        else:
            info_items.append(item)

    # 1. Alasan pola alamat untuk Grup C/D bila skor model mencapai Medium atau High.
    #    Diletakkan setelah alasan kuat aturan dan sebelum alasan lemah aturan.
    model_reason_items: list[dict[str, str]] = []
    mt = _model_tier_used(assessment)
    if mt == "High":
        mr = dict(texts.MODEL_ONLY_REASONS["tinggi"])
        seen_codes.add(mr["kode"])
        strong_items.append(mr)
    elif mt == "Medium":
        mr = dict(texts.MODEL_ONLY_REASONS["sedang"])
        if tingkat == "tinggi":
            mr["teks"] = texts.HIGH_WITH_MEDIUM_PATTERN_TEXT
        seen_codes.add(mr["kode"])
        model_reason_items.append(mr)

    # 2. Untuk Grup C, jelaskan bahwa halaman berada di layanan gratis publik.
    #    Kekuatan 'lemah' agar urutan kuat -> lemah -> info tetap terjaga dan muncul sebelum 6 alasan lemah umum.
    group_c_items: list[dict[str, str]] = []
    if assessment.host_group == "C":
        gc_item = {
            "kode": "layanan_hosting_gratis",
            "kekuatan": "lemah",
            "teks": texts.EXTRA_REASON_TEXTS["layanan_hosting_gratis"].format(
                tujuan=target_domain or texts.GENERIC_SITE_LABEL
            ),
        }
        seen_codes.add(gc_item["kode"])
        group_c_items.append(gc_item)

    # 3. Catatan kebijakan informatif (mis. Grup A resmi, populer, redirect, konten pengguna, abused hosting).
    note_items: list[dict[str, str]] = []
    for note in assessment.notes:
        translated = _translate_note(note, p.registered_domain or "")
        if translated is None:
            continue
        code, teks_id = translated
        if code == "link_pendek_tersembunyi" and "shortener" in seen_codes:
            continue
        if code == "layanan_gratis_rawan" and "abused_hosting" in seen_codes:
            continue
        if code == "kata_pancingan_umum" and "host_lure_no_brand" in seen_codes:
            continue
        if code == "merek_hosting_gratis" and "brand_in_hosting_subdomain" in seen_codes:
            continue
        if code == "alamat_angka" and "ip_host" in seen_codes:
            continue
        if code in seen_codes:
            continue
        seen_codes.add(code)
        note_items.append({"kode": code, "kekuatan": "info", "teks": teks_id})

    alasan = (
        strong_items
        + model_reason_items
        + weak_non_noise_items
        + group_c_items
        + weak_noise_items
        + info_items
        + note_items
    )

    if not alasan:
        alasan.append(dict(texts.MODEL_ONLY_REASONS[tingkat]))

    alasan = alasan[:MAX_REASONS]

    # Pastikan hasil sedang/tinggi selalu memiliki minimal satu alasan di luar 6 alasan lemah umum.
    if tingkat in ("sedang", "tinggi") and all(a["kode"] in _WEAK_NOISE_CODES for a in alasan):
        combo = {
            "kode": "kombinasi_tanda_lemah",
            "kekuatan": "lemah",
            "teks": texts.EXTRA_REASON_TEXTS["kombinasi_tanda_lemah"],
        }
        alasan = ([combo] + alasan)[:MAX_REASONS]

    # Jika tingkat tinggi hanya berasal dari kemiripan pola (tanpa aturan kuat), jangan menyebut "tanda kuat".
    ringkasan = str(meta["ringkasan"])
    if tingkat == "tinggi" and not has_strong_rule:
        ringkasan = texts.HIGH_PATTERN_ONLY_SUMMARY

    return {
        "tingkat": tingkat,
        "judul": meta["judul"],
        "ringkasan": ringkasan,
        "alasan": alasan,
        "saran": list(meta["saran"]),
        "alamat": alamat,
        "situs_resmi": situs_resmi,
        "versi_model": ver,
    }


def check_url(url: str, bundle: dict, config: dict) -> tuple[int, dict[str, Any]]:
    a = assess(url, bundle=bundle, config=config)
    model_version = bundle.get("version", "")
    body = format_assessment(url, a, model_version=model_version)
    status = 422 if body["tingkat"] == "tidak_dapat_diperiksa" else 200
    return status, body
