"""Tests for Phase 2 closing: v3 combined config, SHA-256 load check, and new rules (B1-B6)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import hybrid
from src.hybrid import SUMMARIES, assess, load_config, load_verified_model
from src.presentation import UI_SUMMARIES
from src.rules import (
    ABUSED_FREE_HOSTS,
    BRANDS,
    CRUX_TOP10K_BOTH,
    POPULAR_DOMAINS,
    classify_host,
    evaluate_rules,
    is_abused_free_host,
)
from src.features import url_parts

ROOT = Path(__file__).resolve().parents[1]


def hit_names(url: str) -> set[str]:
    return {h.name for h in evaluate_rules(url).hits}


def strong_names(url: str) -> set[str]:
    return {h.name for h in evaluate_rules(url).hits if h.strength == "strong"}


class FixedV3:
    def __init__(self, score: float):
        self.score = score

    def predict_proba(self, X):
        return np.array([[1 - self.score, self.score]] * len(X))


def v3_bundle(score: float) -> dict:
    return {
        "pipeline": FixedV3(score),
        "feature_columns": ["host_for_ngram", "path_for_ngram", "tld"],
        "schema": "v2",
        "version": "test-v3",
        "use_subdomain_cap": False,
    }


# ------------------------------------------------------------------ A. v3 activation & SHA-256

def test_default_config_is_v3_selected_and_v3_config_untouched():
    cfg = load_config()
    assert cfg["version"] == "hybrid-v3-selected"
    assert cfg["use_subdomain_cap"] is False
    assert cfg["cut_points_by_group"] == {
        "group_d_homepage": {"low": 0.45565, "high": 0.70611},
        "group_d_path": {"low": 0.35316, "high": 0.66483},
        "group_c": {"low": 0.40614, "high": 0.68081},
    }
    # Original hybrid_config_v3.json hash must remain intact (matches lock file).
    import hashlib
    v3_lock = (ROOT / "reports" / ".phase2_v3_test_evaluated").read_text(encoding="utf-8")
    v3_cfg_sha = hashlib.sha256((ROOT / "src" / "hybrid_config_v3.json").read_bytes()).hexdigest()
    assert f"config_sha256={v3_cfg_sha}" in v3_lock


def test_assessment_cut_points_match_actual_threshold_group():
    cfg = load_config()
    a_home = assess("https://example-home-site.org/", bundle=v3_bundle(0.1), config=cfg)
    assert a_home.cut_points == {"low": 0.45565, "high": 0.70611}
    a_path = assess("https://example-home-site.org/artikel/baru", bundle=v3_bundle(0.1), config=cfg)
    assert a_path.cut_points == {"low": 0.35316, "high": 0.66483}
    a_c = assess("https://my-demo.vercel.app/", bundle=v3_bundle(0.1), config=cfg)
    assert a_c.cut_points == {"low": 0.40614, "high": 0.68081}


def test_sha256_mismatch_refuses_to_load_model(tmp_path):
    fake = tmp_path / "bad.joblib"
    fake.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_model(fake, expected_sha256="0" * 64)


def test_default_assess_uses_v3_model():
    hybrid._model_bundle.cache_clear()
    hybrid.load_config.cache_clear()
    a = assess("https://www.wikipedia.org")
    assert a.model_version == "logreg_ngram_tld-v3"
    assert a.tier == "Low"


# ------------------------------------------------------------------ B1. .apk download rule

@pytest.mark.parametrize("url", [
    "https://contoh-file.top/undangan-pernikahan.apk",
    "https://kirim-info.com/lihat-foto-paket.apk",
    "https://surat-resmi.xyz/surat-tilang.apk",
    "https://info-tagihan.net/tagihan-pln.apk",
])
def test_b1_apk_with_lure_is_direct_high(url):
    assert "apk_lure_download" in hit_names(url)
    a = assess(url, bundle=v3_bundle(0.05))
    assert a.tier == "High"


def test_b1_plain_apk_is_strong_plus_one_and_skipped_on_group_a():
    url = "https://contoh-dev.org/rilis/aplikasi-v2.apk"
    assert "apk_download" in strong_names(url)
    assert "apk_lure_download" not in hit_names(url)
    assert assess(url, bundle=v3_bundle(0.1)).tier == "Medium"
    assert assess(url, bundle=v3_bundle(0.5)).tier == "High"
    # Group A official domain exempt
    assert not hit_names("https://telegram.org/dl/android/apk/telegram.apk") & {"apk_download", "apk_lure_download"}


# ------------------------------------------------------------------ B2. abused free / dynamic DNS hosts

@pytest.mark.parametrize("url", [
    "https://my-app.duckdns.org/",
    "https://portal.000webhostapp.com/login",
    "https://rumah.ddns.net/",
    "https://demo.sytes.net/",
])
def test_b2_abused_hosting_minimum_medium(url):
    assert is_abused_free_host(url_parts(url))
    assert "abused_hosting" in hit_names(url)
    a = assess(url, bundle=v3_bundle(0.05))
    assert a.base_tier == "Medium"
    assert a.tier in ("Medium", "High")


def test_b2_ordinary_hosting_and_my_id_not_forced_medium():
    assert not is_abused_free_host(url_parts("https://my-project.github.io/"))
    assert not is_abused_free_host(url_parts("https://toko-saya.my.id/"))


# ------------------------------------------------------------------ B3. brandless lure keywords in host

@pytest.mark.parametrize("url", [
    "https://info-viral.xyz/",
    "https://bokep-indo.site/",
    "https://grup-wa-seru.com/",
    "https://join-grup.org/",
    "https://diamond-gratis.net/",
    "https://event-ff-terbaru.com/",
    "https://cek-bansos-2026.xyz/",
    "https://bayar-tilang-online.com/",
])
def test_b3_brandless_lure_low_becomes_medium_in_group_d(url):
    assert "host_lure_no_brand" in hit_names(url)
    a = assess(url, bundle=v3_bundle(0.05))
    assert a.tier == "Medium"


@pytest.mark.parametrize("url", [
    "https://video-viral-indo.pages.dev/",
    "https://event-ff.duckdns.org/",
    "https://diamond-gratis.blogspot.com/",
])
def test_b3_brandless_lure_medium_becomes_high_in_group_c_or_abused(url):
    assert "host_lure_no_brand" in hit_names(url)
    # 0.50 is Medium in Group C (0.40614 / 0.68081)
    a = assess(url, bundle=v3_bundle(0.50))
    assert a.tier == "High"


def test_b3_single_common_word_in_group_d_never_high_alone():
    for url in ("https://berita-viral.com/", "https://info-gratis.com/"):
        a = assess(url, bundle=v3_bundle(0.55))  # Medium in group_d_homepage (0.45565 / 0.70611)
        assert a.tier == "Medium", (url, a.tier, a.rule_hits)


def test_b3_official_and_gov_exempt():
    assert "host_lure_no_brand" not in hit_names("https://cekbansos.kemensos.go.id/")
    assert "host_lure_no_brand" not in hit_names("https://etilang.polri.go.id/")
    assert "host_lure_no_brand" not in hit_names("https://www.codashop.com/id/free-fire")
    assert "host_lure_no_brand" not in hit_names("https://ff.garena.com/")


# ------------------------------------------------------------------ B4. 28+ new brands & official domains

@pytest.mark.parametrize("brand,official_url", [
    ("telkomsel", "https://www.telkomsel.com/"),
    ("indosat", "https://ioh.co.id/"),
    ("im3", "https://im3.id/"),
    ("xl", "https://www.xl.co.id/"),
    ("axis", "https://www.axis.co.id/"),
    ("tri", "https://tri.co.id/"),
    ("smartfren", "https://www.smartfren.com/"),
    ("pertamina", "https://www.pertamina.com/"),
    ("mypertamina", "https://subsiditepat.mypertamina.id/"),
    ("pln", "https://www.pln.co.id/"),
    ("pegadaian", "https://www.pegadaian.co.id/"),
    ("ojk", "https://www.ojk.go.id/"),
    ("kemensos", "https://cekbansos.kemensos.go.id/"),
    ("polri", "https://konfirmasi-etle.polri.go.id/"),
    ("etle", "https://etle-pmj.id/"),
    ("coretax", "https://coretaxdjp.pajak.go.id/"),
    ("djp", "https://www.pajak.go.id/"),
    ("anteraja", "https://anteraja.id/"),
    ("tiki", "https://tiki.id/"),
    ("ninjaxpress", "https://www.ninjaxpress.co/"),
    ("lionparcel", "https://lionparcel.com/"),
    ("spx", "https://spx.co.id/"),
    ("garena", "https://www.garena.co.id/"),
    ("freefire", "https://ff.garena.com/"),
    ("mobilelegends", "https://m.mobilelegends.com/"),
    ("codashop", "https://www.codashop.com/id"),
    ("tiktok", "https://www.tiktok.com/"),
    ("telegram", "https://telegram.org/"),
    ("gojek", "https://www.gojek.com/"),
    ("grab", "https://www.grab.com/"),
    ("traveloka", "https://www.traveloka.com/"),
    ("tiket", "https://www.tiket.com/"),
    ("blibli", "https://www.blibli.com/"),
])
def test_b4_new_brands_official_are_group_a_low(brand, official_url):
    assert brand in BRANDS
    assert classify_host(url_parts(official_url)) == "A"
    a = assess(official_url, bundle=v3_bundle(0.95))
    assert a.base_tier == "Low" and a.tier == "Low"


def test_b4_shortlinks_vt_tiktok_and_telegram_me_are_group_b():
    for url in ("https://vt.tiktok.com/ZSYabc123/", "https://vm.tiktok.com/ZSYabc123/", "https://telegram.me/channel"):
        assert classify_host(url_parts(url)) == "B"


def test_b4_ambiguous_new_brands_no_false_strong_without_lure():
    for url in ("https://grab-food-blog.com/", "https://tri-warna.id/", "https://axis-kamera.org/", "https://tiket-acara.id/"):
        assert not (strong_names(url) & {"brand_lure_host", "brand_in_subdomain", "brand_spoof_host"})
    # With lure -> High!
    for url in ("https://telkomsel-hadiah.com/", "https://mypertamina-verifikasi.com/", "https://pln-klaim.com/", "https://codashop-klaim.com/"):
        assert "brand_lure_host" in hit_names(url)
        assert assess(url, bundle=v3_bundle(0.05)).tier == "High"


# ------------------------------------------------------------------ B5 & B6. popular sites & CrUX top-10k both

def test_b5_popular_sites_count_and_no_user_content_hosts():
    assert 100 <= len(POPULAR_DOMAINS) <= 220
    for forbidden in ("github.io", "blogspot.com", "wordpress.com", "medium.com", "substack.com", "canva.com", "docs.google.com", "forms.gle", "reddit.com"):
        assert forbidden not in POPULAR_DOMAINS


def test_b5_popular_site_base_low_but_strong_rule_escalates():
    a = assess("https://www.spotify.com/id-id/", bundle=v3_bundle(0.99))
    assert a.base_tier == "Low" and a.tier == "Low"
    a_esc = assess("https://www.detik.com/r/https://evil-domain.com/login", bundle=v3_bundle(0.01))
    assert a_esc.base_tier == "Low" and a_esc.tier == "Medium"


def test_b6_crux_top10k_both_caps_model_high_to_medium_only():
    assert len(CRUX_TOP10K_BOTH) > 500
    # Find a Group D domain in CRUX_TOP10K_BOTH that is NOT in POPULAR_DOMAINS or official brands.
    from src.rules import ALL_OFFICIAL_DOMAINS
    cand = next(
        d for d in sorted(CRUX_TOP10K_BOTH)
        if d not in POPULAR_DOMAINS and d not in ALL_OFFICIAL_DOMAINS and classify_host(url_parts(d)) == "D"
        and not is_abused_free_host(url_parts(d))
    )
    a_hi = assess(f"https://{cand}/", bundle=v3_bundle(0.99))
    assert a_hi.base_tier == "Medium" and a_hi.tier == "Medium"
    a_lo = assess(f"https://{cand}/", bundle=v3_bundle(0.05))
    assert a_lo.base_tier == "Low" and a_lo.tier == "Low"
    # Strong rule still escalates Medium -> High!
    a_strong = assess(f"https://{cand}/r/https://evil-site.xyz/login", bundle=v3_bundle(0.99))
    assert a_strong.tier == "High"


# ------------------------------------------------------------------ C1. updated Low text (~14%, not 5%)

def test_c1_low_summary_says_14_pct_not_5_pct():
    assert "14%" in SUMMARIES["Low"]
    assert "5%" not in SUMMARIES["Low"]
    assert "14%" in UI_SUMMARIES["Low"]
    assert "5%" not in UI_SUMMARIES["Low"]
