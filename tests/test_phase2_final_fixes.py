"""Tests for final Phase 2 pre-commit corrections."""
from __future__ import annotations

import numpy as np
import pytest

from src.features import url_parts
from src.hybrid import assess, load_config
from src.rules import (
    ABUSED_FREE_HOSTS,
    ALL_OFFICIAL_DOMAINS,
    BRANDS,
    CRUX_TOP10K_BOTH,
    POPULAR_DOMAINS,
    classify_host,
    evaluate_rules,
    is_abused_free_host,
)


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


def hit_names(url: str) -> set[str]:
    return {h.name for h in evaluate_rules(url).hits}


# ------------------------------------------------------------------ 1. Institutional & polri.go.id subdomains

@pytest.mark.parametrize("url", [
    "https://bpids.ipb.ac.id/login",
    "https://bakorwilmalang.jatimprov.go.id/promo",
    "https://biotek.fsm.undip.ac.id/page",
])
def test_institutional_subdomains_use_model_score_not_forced_low(url):
    a_hi = assess(url, bundle=v3_bundle(0.95))
    assert a_hi.base_tier == "High" and a_hi.tier == "High"
    a_lo = assess(url, bundle=v3_bundle(0.05))
    assert a_lo.base_tier == "Low" and a_lo.tier == "Low"


@pytest.mark.parametrize("url", [
    "https://ipb.ac.id/",
    "https://www.ipb.ac.id/beranda",
    "https://jatimprov.go.id/",
    "https://www.jatimprov.go.id/",
    "https://undip.ac.id/",
])
def test_institutional_bare_and_www_stay_base_low(url):
    a = assess(url, bundle=v3_bundle(0.95))
    assert a.base_tier == "Low" and a.tier == "Low"


@pytest.mark.parametrize("url", [
    "https://polri.go.id/",
    "https://www.polri.go.id/",
    "https://konfirmasi-etle.polri.go.id/",
    "https://etilang.polri.go.id/",
    "https://skck-online.polri.go.id/",
    "https://korlantas.polri.go.id/",
])
def test_polri_verified_hosts_stay_group_a_low(url):
    assert classify_host(url_parts(url)) == "A"
    a = assess(url, bundle=v3_bundle(0.95))
    assert a.base_tier == "Low" and a.tier == "Low"


@pytest.mark.parametrize("url", [
    "https://random-hacked.polri.go.id/login",
    "https://sub.polri.go.id/cek-tilang",
])
def test_polri_other_subdomains_use_model_without_brand_rules(url):
    assert classify_host(url_parts(url)) == "D"
    a_hi = assess(url, bundle=v3_bundle(0.95))
    assert a_hi.base_tier == "High" and a_hi.tier == "High"
    a_lo = assess(url, bundle=v3_bundle(0.05))
    assert a_lo.base_tier == "Low" and a_lo.tier == "Low"
    brand_hits = {h.name for h in evaluate_rules(url).hits if "brand" in h.name or h.name == "official_domain_in_subdomain"}
    assert brand_hits == set()


# ------------------------------------------------------------------ 2. Group B user-content moves

@pytest.mark.parametrize("url", [
    "https://form.jotform.com/123456",
    "https://jotform.com/form/123456",
    "https://evil-page.tumblr.com/post/1",
    "https://heylink.me/klaimhadiah",
    "https://lynk.id/tokopalsu",
    "https://online.fliphtml5.com/abc/def/",
    "https://www.mediafire.com/file/abc/doc.zip",
    "https://www.figma.com/proto/abc123",
    "https://trello.com/b/abc123/board",
    "https://buy.stripe.com/test_123",
    "https://docs.zoom.us/doc/abc",
])
def test_moved_group_b_content_urls_are_base_medium(url):
    assert classify_host(url_parts(url)) == "B"
    a = assess(url, bundle=v3_bundle(0.05))
    assert a.base_tier == "Medium" and a.tier in ("Medium", "High")


@pytest.mark.parametrize("url", [
    "https://jotform.com/",
    "https://www.figma.com/",
    "https://trello.com/",
    "https://www.mediafire.com/",
    "https://tumblr.com/",
    "https://heylink.me/",
    "https://lynk.id/",
    "https://fliphtml5.com/",
])
def test_moved_group_b_bare_and_www_homepage_may_stay_low(url):
    a = assess(url, bundle=v3_bundle(0.95))
    assert a.base_tier == "Low" and a.tier == "Low"


def test_moved_group_b_removed_from_popular_and_crux_both():
    moved = [
        "jotform.com", "tumblr.com", "heylink.me", "lynk.id",
        "fliphtml5.com", "mediafire.com", "figma.com", "trello.com",
    ]
    for d in moved:
        assert d not in POPULAR_DOMAINS, d
        assert d not in CRUX_TOP10K_BOTH, d


# ------------------------------------------------------------------ 3. ABUSED_FREE_HOSTS additions

@pytest.mark.parametrize("url", [
    "https://acct.blob.core.windows.net/data/index.html",
    "https://site.z13.web.core.windows.net/",
    "https://demo.eastus.cloudapp.azure.com/",
])
def test_azure_hosts_added_to_abused_free_hosts_min_medium(url):
    assert is_abused_free_host(url_parts(url))
    assert "abused_hosting" in hit_names(url)
    a = assess(url, bundle=v3_bundle(0.05))
    assert a.base_tier == "Medium" and a.tier in ("Medium", "High")


# ------------------------------------------------------------------ 4. Lures, brand_in_domain floor, regional/infra domains, APK substring

@pytest.mark.parametrize("url", [
    "https://telkomsel-poin.com/",
    "https://bca-tukar.xyz/",
    "https://mandiri-penukaran.top/",
    "https://shopee-reward.net/",
    "https://pertamina-rekrutmen.com/",
])
def test_new_brand_lure_keywords_trigger_high(url):
    assert "brand_lure_host" in hit_names(url)
    assert assess(url, bundle=v3_bundle(0.05)).tier == "High"


def test_non_ambiguous_brand_in_domain_min_medium_without_escalating_medium_to_high():
    url = "https://paypal-tips.com/"
    assert "brand_in_domain" in hit_names(url)
    a_lo = assess(url, bundle=v3_bundle(0.05))
    assert a_lo.tier == "Medium"
    a_mid = assess(url, bundle=v3_bundle(0.50))
    assert a_mid.tier == "Medium"


@pytest.mark.parametrize("url", [
    "https://www.google.co.th/",
    "https://www.google.ru/",
    "https://www.google.com.hk/",
    "https://www.google.com.sg/",
    "https://www.ebay.ie/",
    "https://www.ebay.es/",
    "https://pagead2.googlesyndication.com/",
    "https://www.googleapps.com/",
    "https://account.bliblitiket.com/",
    "https://api.tiktokv.com/",
    "https://www.xlsmart.co.id/",
    "https://s.shopee.ph/",
    "https://dsc.telkomsel.co.id/",
    "https://api.gojek.co.id/",
    "https://shopeefood.co.id/",
])
def test_verified_regional_and_infra_domains_are_group_a_no_brand_hit(url):
    assert classify_host(url_parts(url)) == "A"
    assert not (hit_names(url) & {"brand_in_domain", "brand_lure_host", "brand_in_subdomain"})
    assert assess(url, bundle=v3_bundle(0.95)).tier == "Low"


def test_telegram_com_not_added_as_official_telegram():
    # Verified via web search: telegram.com is Worcester Telegram & Gazette newspaper, not Telegram Messenger.
    assert "telegram.com" not in BRANDS["telegram"]
    assert "telegram.com" not in ALL_OFFICIAL_DOMAINS


def test_login_telegram_com_excluded_from_brand_rules_not_official():
    url = "https://login.telegram.com"
    assert classify_host(url_parts(url)) == "D"
    brand_hits = hit_names(url) & {
        "brand_lure_host", "brand_in_domain", "brand_in_subdomain",
        "brand_spoof_host", "brand_typo_host", "official_domain_in_subdomain",
    }
    assert brand_hits == set()
    a = assess(url, bundle=v3_bundle(0.10))
    assert a.tier == "Low"
    # Real Telegram lookalikes / lures on OTHER domains must still be caught!
    assert "brand_lure_host" in hit_names("https://telegram-login.com/")
    assert "official_domain_in_subdomain" in hit_names("https://telegram.org.evil.com/")
    assert "brand_spoof_host" in hit_names("https://te1egram.com/")


def test_tiktoklinksafety_is_group_b_not_brand_in_domain():
    url = "https://www.tiktoklinksafety.com/link"
    assert classify_host(url_parts(url)) == "B"
    assert "brand_in_domain" not in hit_names(url)
    assert assess(url, bundle=v3_bundle(0.05)).tier == "Medium"


@pytest.mark.parametrize("url", [
    "https://contoh.top/UndanganPernikahan.apk",
    "https://contoh.xyz/SuratTilangTerbaru.apk",
    "https://kirim.net/InvoicePembayaran.apk",
])
def test_apk_lure_length_ge_6_matches_substring(url):
    assert "apk_lure_download" in hit_names(url)
    assert assess(url, bundle=v3_bundle(0.05)).tier == "High"


def test_apk_short_lure_does_not_false_match_substring():
    # 'foto' has len 4 (<6), so only exact token match applies (not inside 'fotografi').
    url = "https://contoh-dev.org/aplikasi-fotografi.apk"
    assert "apk_lure_download" not in hit_names(url)
    assert "apk_download" in hit_names(url)


# ------------------------------------------------------------------ 5. List cleanups

def test_popular_sites_cleanup():
    for gone in ("jobstreet.co.id", "kemenkes.go.id", "sehatq.com", "indihome.co.id", "krl.co.id"):
        assert gone not in POPULAR_DOMAINS, gone
    for added in ("jobstreet.com", "kemkes.go.id", "kci.id"):
        assert added in POPULAR_DOMAINS, added


def test_crux_top10k_both_removed_spoofs_and_arena_safe():
    for gone in ("googll.store", "mandiri.ink", "sssinstagram.com", "tiktokio.com"):
        assert gone not in CRUX_TOP10K_BOTH, gone
    assert "brand_typo_host" not in hit_names("https://arena.ai/")
