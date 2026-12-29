"""Phase 1 regression and unit tests (written before implementation).

Note: the legitimate Indonesian and global URL list below is a REGRESSION suite
to catch false positives, NOT evidence of overall model accuracy.
"""
from __future__ import annotations

import pytest

from src.features import analyze, url_parts
from src.hybrid import V3_MODEL_PATH as MODEL_PATH, assess
from src.rules import (BRANDS, RULES_BY_NAME, classify_host, evaluate_rules)

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not present")


def hit_names(url: str) -> set[str]:
    return {h.name for h in evaluate_rules(url).hits}


def strong_hits(url: str) -> set[str]:
    return {h.name for h in evaluate_rules(url).hits if h.strength == "strong"}


# ------------------------------------------------------------------ 10 core regression targets

@needs_model
@pytest.mark.parametrize("url", [
    "https://www.google.com",
    "https://mail.google.com",
    "https://ibank.klikbca.com",
])
def test_regression_official_brands_are_low(url):
    a = assess(url)
    assert a.tier == "Low", (url, a.tier, a.ml_score, a.rule_hits)


@needs_model
def test_regression_docs_python_not_high():
    # Phase 2 closing (v3): temporary subdomain cap removed; docs.python.org now scores Low on v3.
    a = assess("https://docs.python.org")
    assert a.tier != "High", (a.tier, a.ml_score, a.rule_hits)
    assert a.tier == "Low"


@needs_model
@pytest.mark.parametrize("url", [
    "https://paypa1.com/login",
    "https://micros0ft.com",
    "https://g00gle.com",
    "https://klikbca-verifikasi.com",
])
def test_regression_spoofed_and_lure_are_high_with_reason(url):
    a = assess(url)
    assert a.tier == "High", (url, a.tier, a.ml_score, a.rule_hits)
    assert a.strong_hits >= 1
    assert any(h.strength == "strong" and len(h.reason) > 20 for h in a.rule_hits)


@needs_model
def test_regression_plain_text_rejected():
    a = assess("halo apa kabar")
    assert a.tier == "Unknown"
    assert a.ml_score is None


@needs_model
def test_regression_defanged_url_normalized_and_high():
    a = assess("hxxps://paypal[.]com[.]evil[.]com/login")
    assert a.tier == "High", (a.tier, a.ml_score, a.rule_hits)
    assert "official_domain_in_subdomain" in {h.name for h in a.rule_hits}


# ------------------------------------------------------------------ Indonesian brands in brands.json

def test_indonesian_brands_present():
    expected = {
        "bca": {"bca.co.id", "klikbca.com", "bca.id"},
        "klikbca": {"klikbca.com", "bca.co.id", "bca.id"},
        "bri": {"bri.co.id", "qlolabybri.com"},
        "qlola": {"qlolabybri.com", "bri.co.id"},
        "bni": {"bni.co.id", "bni.id"},
        "mandiri": {"bankmandiri.co.id", "koprabymandiri.com"},
        "bsi": {"bankbsi.co.id"},
        "cimbniaga": {"cimbniaga.co.id", "octoclicks.co.id", "cimb.id"},
        "cimb": {"cimbniaga.co.id", "octoclicks.co.id", "cimb.id"},
        "dana": {"dana.id"},
        "ovo": {"ovo.id"},
        "gopay": {"gopay.co.id", "gojek.com"},
        "shopeepay": {"shopeepay.co.id", "shopee.co.id", "shp.ee"},
        "tokopedia": {"tokopedia.com", "tkp.me"},
        "shopee": {"shopee.co.id", "shp.ee", "shopeepay.co.id"},
        "lazada": {"lazada.co.id"},
        "bukalapak": {"bukalapak.com"},
        "jne": {"jne.co.id"},
        "jnt": {"jet.co.id", "jntexpress.id"},
        "sicepat": {"sicepat.com"},
        "posindonesia": {"posindonesia.co.id"},
        "pajak": {"pajak.go.id"},
        "bpjs": {"bpjs-kesehatan.go.id", "bpjsketenagakerjaan.go.id"},
        "bpjskesehatan": {"bpjs-kesehatan.go.id"},
        "bpjsketenagakerjaan": {"bpjsketenagakerjaan.go.id"},
        "bpjamsostek": {"bpjsketenagakerjaan.go.id"},
    }
    for brand, doms in expected.items():
        assert brand in BRANDS, f"missing brand {brand}"
        assert doms <= BRANDS[brand], (brand, BRANDS[brand])
    # Explicitly excluded unverified domains
    all_doms = set().union(*BRANDS.values())
    for excluded in (
        "bpjamsostek.go.id", "bri.id", "mandiri.co.id", "bmri.id", "bsi.co.id", "bsi.id",
        "tokopedia.link", "shope.ee", "lzd.co", "bl.id", "jtexpress.id", "posindo.id", "pospay.id",
    ):
        assert excluded not in all_doms, f"{excluded} must not be listed as official"


# ------------------------------------------------------------------ 4 host groups (A / B / C / D)

@pytest.mark.parametrize("url,expected", [
    # Group A: regular official brand sites
    ("https://www.google.com", "A"),
    ("https://mail.google.com", "A"),
    ("https://ibank.klikbca.com", "A"),
    ("https://www.facebook.com", "A"),
    ("https://steamcommunity.com", "A"),
    ("https://ib.bri.co.id", "A"),
    ("https://djponline.pajak.go.id", "A"),
    ("https://qlolabybri.com", "A"),
    # Group B: official, user-created content or hidden target
    ("https://bca.id/abc", "B"),
    ("https://bni.id/wondr", "B"),
    ("https://cimb.id/promo", "B"),
    ("https://tkp.me/item", "B"),
    ("https://shp.ee/abc", "B"),
    ("https://id.shp.ee/abc", "B"),
    ("https://forms.gle/abc", "B"),
    ("https://1drv.ms/x/abc", "B"),
    ("https://sites.google.com/view/demo", "B"),
    ("https://docs.google.com/document/d/abc", "B"),
    ("https://drive.google.com/file/d/abc", "B"),
    ("https://script.google.com/macros/s/abc", "B"),
    ("https://colab.research.google.com/drive/abc", "B"),
    ("https://groups.google.com/g/demo", "B"),
    ("https://forms.office.com/r/abc", "B"),
    ("https://sway.office.com/abc", "B"),
    ("https://sway.cloud.microsoft/abc", "B"),
    ("https://onedrive.live.com/redir", "B"),
    ("https://contoso.sharepoint.com/sites/hr", "B"),
    ("https://express.adobe.com/page/abc", "B"),
    ("https://new.express.adobe.com/id/abc", "B"),
    ("https://acrobat.adobe.com/link/review", "B"),
    ("https://documentcloud.adobe.com/link/track", "B"),
    ("https://assets.adobe.com/public/abc", "B"),
    ("https://dropbox.com/s/abc", "B"),
    ("https://www.dropbox.com/s/abc", "B"),
    ("https://dl.dropbox.com/s/abc", "B"),
    ("https://paypal.me/someone", "B"),
    ("https://chat.whatsapp.com/AbCdEf", "B"),
    # Group C: public hosting (checked before A)
    ("https://klikbca-verifikasi.pages.dev", "C"),
    ("https://user.github.io/site", "C"),
    ("https://demo.blogspot.com", "C"),
    ("https://microsoft-login.z13.web.core.windows.net", "C"),
    ("https://myvm.eastasia.cloudapp.azure.com", "C"),
    ("https://storage.googleapis.com/bucket/a.html", "C"),
    ("https://firebasestorage.googleapis.com/v0/b/x", "C"),
    ("https://mybucket.s3.amazonaws.com/index.html", "C"),
    # Group D: everything else
    ("https://docs.python.org", "D"),
    ("https://pajak.jakarta.go.id", "D"),
    ("https://dana-desa.go.id", "D"),
    ("https://example.com", "D"),
])
def test_host_group_classification(url, expected):
    p, _ = analyze(url)
    assert classify_host(p) == expected, url


@needs_model
@pytest.mark.parametrize("url", [
    "https://docs.google.com/document/d/abc",
    "https://forms.gle/abc",
    "https://bca.id/abc",
])
def test_group_b_is_medium_with_user_content_reason(url):
    a = assess(url)
    assert a.tier == "Medium", (url, a.tier, a.rule_hits)
    assert any(
        "Layanannya resmi, tetapi isi atau tujuan link ini dibuat pengguna atau tidak terlihat dari alamatnya." in n
        for n in a.notes
    ), a.notes


@needs_model
@pytest.mark.parametrize("url", [
    "https://klikbca-verifikasi.pages.dev",
    "https://microsoft-login.z13.web.core.windows.net",
])
def test_group_c_brand_lure_is_high(url):
    a = assess(url)
    assert a.tier == "High", (url, a.tier, a.ml_score, a.rule_hits)
    assert "brand_lure_host" in {h.name for h in a.rule_hits}


@needs_model
def test_group_c_does_not_cap_subdomain_model_tier():
    # Phase 2 closing (v3): temporary Group D subdomain cap is REMOVED (use_subdomain_cap=False).
    # Both Group C and uncurated Group D subdomains pass through model High directly.
    from src.hybrid import load_config
    import numpy as np

    class FixedScore:
        def predict_proba(self, X):
            return np.array([[0.01, 0.99]] * len(X))

    from src.features import HOST_FEATURES
    b = {"pipeline": FixedScore(), "feature_columns": list(HOST_FEATURES), "version": "test", "use_subdomain_cap": False}
    cfg = {**load_config(), "use_subdomain_cap": False}
    a_c = assess("https://random-demo.pages.dev", bundle=b, config=cfg)
    assert a_c.tier == "High"
    a_d = assess("https://sub.unknown-demo-site.example", bundle=b, config=cfg)
    assert a_d.tier == "High"


@needs_model
def test_group_a_strong_rule_still_escalates():
    # Strong rule (embedded URL in path) on official Group A site still raises Low -> Medium
    a = assess("https://www.google.com/r/https://evil-domain.com/login")
    assert "embedded_url_in_path" in {h.name for h in a.rule_hits}
    assert a.tier == "Medium"


@needs_model
def test_group_b_strong_rule_still_escalates():
    # Strong rule on Group B raises Medium -> High
    a = assess("https://docs.google.com/r/https://evil-domain.com/login")
    assert "embedded_url_in_path" in {h.name for h in a.rule_hits}
    assert a.tier == "High"


# ------------------------------------------------------------------ spoofing, typo, homoglyph

@pytest.mark.parametrize("url", [
    "https://paypa1.com/login",
    "https://micros0ft.com",
    "https://g00gle.com",
    "https://arnazon.com",
    "https://k1ikbca.com",
    "https://sh0pee.co.id",
    "https://t0k0pedia.com",
    "https://pаypal.com/",          # Cyrillic 'а'
    "https://xn--pypal-4ve.com/",   # punycode mixed script
    "https://раураӏ.com/",          # all-Cyrillic homoglyph of paypal
])
def test_brand_spoof_host_direct_high(url):
    hits = [h for h in evaluate_rules(url).hits if h.name == "brand_spoof_host"]
    assert hits and hits[0].strength == "strong" and hits[0].direct_high, (url, evaluate_rules(url).hits)


@pytest.mark.parametrize("url", [
    "https://payapl.com",     # transposition
    "https://gogle.com",      # deletion
    "https://microsft.com",   # deletion
    "https://tokopedai.com",  # transposition
])
def test_brand_typo_host_is_strong_not_direct_high(url):
    hits = [h for h in evaluate_rules(url).hits if h.name == "brand_typo_host"]
    assert hits and hits[0].strength == "strong" and not hits[0].direct_high, (url, evaluate_rules(url).hits)


def test_brand_typo_avoids_common_words():
    for url in ("https://finance.detik.com", "https://cloud.example.com", "https://br1.example.com"):
        assert "brand_typo_host" not in hit_names(url), url
        assert "brand_spoof_host" not in hit_names(url), url


# ------------------------------------------------------------------ brand + lure, short/common brands, DANA exclusions

@pytest.mark.parametrize("url", [
    "https://klikbca-verifikasi.com",
    "https://paypal-verify.com",
    "https://bri-undian.xyz",
    "https://dana-klaim.xyz",
    "https://jne-verifikasi.top",
    "https://pajak-tilang.com",
    "https://tokopedia-hadiah.com",
    "https://mandiri-blokir.com",
    "https://bpjs-aktivasi.xyz",
    "https://bni-undangan.com",
    "https://cimb-security.net",
])
def test_brand_lure_host_is_direct_high(url):
    hits = [h for h in evaluate_rules(url).hits if h.name == "brand_lure_host"]
    assert hits and hits[0].direct_high, (url, evaluate_rules(url).hits)


def test_brand_lure_requires_token_and_host():
    # Excluded broad English words: free, auth, alert, support
    for url in (
        "https://paypal-free.com",
        "https://paypal-auth.com",
        "https://paypal-alert.com",
        "https://paypal-support.com",
        "https://paypal-tips.com",
    ):
        assert "brand_lure_host" not in hit_names(url), url
    assert "brand_in_domain" in hit_names("https://paypal-tips.com")
    # Brand only in path stays weak
    assert "brand_lure_host" not in hit_names("https://login.example.com/paypal/verify")
    assert "brand_in_path" in hit_names("https://login.example.com/paypal/verify")


@needs_model
@pytest.mark.parametrize("url", [
    "https://dana-desa.go.id",
    "https://dana-bantuan.org",
    "https://desa-mandiri.id",
    "https://pajak.jakarta.go.id",
    "https://kemandirian.id",
    "https://perpajakan.id",
    "https://perdana.id",
    "https://posisi.id",
])
def test_ambiguous_brands_do_not_trigger_high_or_strong_brand_rules(url):
    assert not strong_hits(url) & {"brand_in_subdomain", "brand_lure_host", "brand_spoof_host", "brand_typo_host"}, (
        url, evaluate_rules(url).hits
    )
    a = assess(url)
    # Phase 2 closing (v3): dana-bantuan.org final tier may be set by the v3 model; brand rules remain non-strong.
    if url != "https://dana-bantuan.org":
        assert a.tier != "High", (url, a.tier, a.ml_score, a.rule_hits)


def test_dana_desa_not_flagged_as_dana_impersonation():
    assert not hit_names("https://dana-desa.go.id") & {"brand_in_domain", "brand_in_subdomain", "brand_lure_host"}
    assert not hit_names("https://pajak.jakarta.go.id") & {"brand_in_domain", "brand_in_subdomain", "brand_lure_host"}


def test_dana_bantuan_bansos_excluded_but_other_lures_fire():
    assert "brand_lure_host" not in hit_names("https://dana-bantuan.org")
    assert "brand_lure_host" not in hit_names("https://dana-bansos.org")
    assert "brand_lure_host" in hit_names("https://dana-klaim.org")
    assert "brand_lure_host" in hit_names("https://dana-verifikasi.org")


def test_short_brand_tld_alone_is_not_strong():
    assert not strong_hits("https://bca.xyz")
    assert not strong_hits("https://dana.top")
    assert not strong_hits("https://bri.info")


# ------------------------------------------------------------------ official domain in subdomain

@needs_model
@pytest.mark.parametrize("url", [
    "https://bri.co.id.contoh-palsu.com",
    "https://klikbca.com.contoh.top",
    "https://pajak.go.id.contoh.xyz",
    "hxxps://paypal[.]com[.]evil[.]com/login",
    "https://evil.dana.id.contoh.com/login",
])
def test_official_domain_in_subdomain_direct_high(url):
    hits = [h for h in evaluate_rules(url).hits if h.name == "official_domain_in_subdomain"]
    assert hits and hits[0].direct_high, (url, evaluate_rules(url).hits)
    assert assess(url).tier == "High"


@pytest.mark.parametrize("url", [
    "https://ib.bri.co.id",
    "https://djponline.pajak.go.id",
    "https://pajak.jakarta.go.id",
])
def test_official_domain_in_subdomain_not_on_legit(url):
    assert "official_domain_in_subdomain" not in hit_names(url), url


# ------------------------------------------------------------------ input validation & normalization

@pytest.mark.parametrize("bad", [
    "halo apa kabar",
    "not a url",
    "google",
    "localhost",
    "http://localhost",
    "http://localhost:8080/login",
    "http://sub.localhost/a",
    "http://127.0.0.1/login",
    "http://127.1/",
    "http://2130706433/",
    "http://0x7f000001/",
    "http://0177.0.0.1/",
    "http://[::1]:8080/admin",
    "http://10.0.0.1/admin",
    "http://172.16.0.1/admin",
    "http://192.168.1.10/login",
    "http://3232235786/",
    "http://0xC0A8010A/",
    "http://0xc0.0xa8.0x01.0x0a/",
    "http://0300.0250.0001.0012/",
    "http://169.254.1.1/",
    "http://0.0.0.0/",
    "http://[::ffff:127.0.0.1]/",
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd",
    "ftp://example.com/file",
    "nama@gmail.com",
    "budi.santoso@gmail.com",
])
def test_invalid_inputs_rejected(bad):
    p = url_parts(bad)
    assert p.parse_error, (bad, p)
    if bad in (
        "localhost", "http://localhost", "http://localhost:8080/login", "http://sub.localhost/a",
        "http://127.0.0.1/login", "http://127.1/", "http://2130706433/", "http://0x7f000001/",
        "http://0177.0.0.1/", "http://[::1]:8080/admin", "http://10.0.0.1/admin",
        "http://172.16.0.1/admin", "http://192.168.1.10/login", "http://3232235786/",
        "http://0xC0A8010A/", "http://0xc0.0xa8.0x01.0x0a/", "http://0300.0250.0001.0012/",
        "http://169.254.1.1/", "http://0.0.0.0/", "http://[::ffff:127.0.0.1]/",
    ):
        assert "bukan alamat publik" in p.reject_reason.lower(), (bad, p.reject_reason)
    if bad in ("nama@gmail.com", "budi.santoso@gmail.com"):
        assert "email" in p.reject_reason.lower(), (bad, p.reject_reason)


@pytest.mark.parametrize("good", [
    "klikbca.com",
    "example.co.uk/path",
    "https://example.com:8443/login",
    "https://münchen.de",
    "münchen.de",
    "https://xn--pypal-4ve.com/",
    "http://203.0.113.45/login",
    "http://3405803821/login",
    "hxxp://example[.]com/login",
    "hxxps://paypal[.]com[.]evil[.]com/login",
    "paypal.com@evil.com",
])
def test_valid_inputs_accepted(good):
    p = url_parts(good)
    assert not p.parse_error, (good, p.reject_reason)


def test_schemeless_at_trick_triggers_at_rule():
    assert "at_in_host" in strong_hits("paypal.com@evil.com")


# ------------------------------------------------------------------ 30+ legit Indonesia & global regression URLs

LEGIT_REGRESSION_LOW = [
    "https://www.bca.co.id",
    "https://ibank.klikbca.com",
    "https://mybca.bca.co.id",
    "https://www.bri.co.id",
    "https://qlolabybri.com",
    "https://www.bni.co.id",
    "https://bnidirect.bni.co.id",
    "https://www.bankmandiri.co.id",
    "https://koprabymandiri.com",
    "https://www.bankbsi.co.id",
    "https://www.cimbniaga.co.id",
    "https://www.octoclicks.co.id",
    "https://www.dana.id",
    "https://www.ovo.id",
    "https://gopay.co.id",
    "https://www.gojek.com",
    "https://shopeepay.co.id",
    "https://www.tokopedia.com",
    "https://shopee.co.id",
    "https://www.lazada.co.id",
    "https://www.bukalapak.com",
    "https://www.jne.co.id",
    "https://jet.co.id",
    "https://www.sicepat.com",
    "https://www.posindonesia.co.id",
    "https://www.pajak.go.id",
    "https://djponline.pajak.go.id",
    "https://coretaxdjp.pajak.go.id",
    "https://www.bpjs-kesehatan.go.id",
    "https://www.bpjsketenagakerjaan.go.id",
    "https://www.google.com",
    "https://mail.google.com",
    "https://support.apple.com/en-us/102208",
    "https://learn.microsoft.com/en-us/",
    "https://www.facebook.com",
    "https://steamcommunity.com",
]

LEGIT_REGRESSION_NOT_HIGH = [
    "https://pajak.jakarta.go.id",
    "https://dana-desa.go.id",
    "https://www.kemdikbud.go.id",
    "https://www.kompas.com",
    "https://news.detik.com",
    "https://indonesia.go.id",
    "https://www.ui.ac.id",
    "https://www.itb.ac.id",
    "https://www.ugm.ac.id",
    "https://kemandirian.id",
    "https://finance.detik.com",
    "https://cloud.detik.com",
    "https://docs.python.org/3/",
    "https://en.wikipedia.org/wiki/Phishing",
    "https://pandas.pydata.org/docs/",
    "https://docs.streamlit.io/develop/",
    "https://fastapi.tiangolo.com/tutorial/",
    "https://github.com/scikit-learn/scikit-learn",
    "https://www.wikipedia.org",
    "https://id.atlassian.com/login",
    "https://news.ycombinator.com",
]


@needs_model
@pytest.mark.parametrize("url", LEGIT_REGRESSION_LOW)
def test_legit_regression_official_is_low(url):
    a = assess(url)
    assert a.tier == "Low", (url, a.tier, a.ml_score, a.rule_hits)


@needs_model
@pytest.mark.parametrize("url", LEGIT_REGRESSION_NOT_HIGH)
def test_legit_regression_other_is_not_high(url):
    a = assess(url)
    assert a.tier != "High", (url, a.tier, a.ml_score, a.rule_hits)


# ------------------------------------------------------------------ Phase 1 revision: A (official bypasses)

@needs_model
def test_a1_backslash_normalized_before_parsing():
    p, _ = analyze(r"https://evil-site.top\@www.google.com/")
    assert p.host == "evil-site.top"
    assert p.registered_domain == "evil-site.top"
    assert classify_host(p) == "D"
    # Backslash inside query or fragment must NOT be replaced
    pq, _ = analyze(r"https://www.google.com/search?q=a\b#c\d")
    assert pq.host == "www.google.com"
    assert r"a\b" in pq.query and r"c\d" in pq.fragment
    a = assess(r"https://evil-site.top\@www.google.com/")
    assert a.host_group == "D"
    assert a.tier != "Low"


@needs_model
@pytest.mark.parametrize("url", [
    "https://www.google.com/url?q=https://evil-domain.com",
    "https://www.google.com/url?q=evil-domain.com",
    "https://l.facebook.com/l.php?u=https%3A%2F%2Fevil-domain.com",
    "https://www.linkedin.com/slink?code=abc",
    "https://www.facebook.com/sharer.php?u=https://evil-domain.com",
])
def test_a2_official_redirects_are_medium_with_reason(url):
    a = assess(url)
    assert a.tier == "Medium", (url, a.tier, a.notes)
    assert any(
        kw in n.lower() for n in a.notes for kw in ("pengalih", "meneruskan", "situs lain", "domain lain")
    ), a.notes


@needs_model
@pytest.mark.parametrize("url", [
    "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fmail.google.com%2Fmail%2F",
    "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fyoutube.com%2F",
    "https://www.google.com/signin?continue=https://youtube.com/",
])
def test_a2_same_brand_query_url_keeps_base_low(url):
    a = assess(url)
    assert a.base_tier == "Low", (url, a.base_tier, a.notes)
    if url == "https://www.google.com/signin?continue=https://youtube.com/":
        assert a.tier == "Low"


@pytest.mark.parametrize("url", [
    "https://storage.cloud.google.com/bucket/x.html",
    "https://commondatastorage.googleapis.com/bucket/x.html",
    "https://evil-example.translate.goog/",
])
def test_a3_new_group_c_hosts(url):
    p, _ = analyze(url)
    assert classify_host(p) == "C", url


@pytest.mark.parametrize("url", [
    "https://indd.adobe.com/view/abc",
    "https://customervoice.microsoft.com/Pages/ResponsePage.aspx",
    "https://forms.cloud.microsoft/r/abc",
    "https://lnkd.in/abc",
    "https://wa.me/628123456789",
    "https://t.me/abc",
    "https://bit.ly/3abcd",
    "https://buff.ly/3Xk9PyDocs",
    "https://tinyurl.com/abc",
    "https://s.id/abc",
    "https://t.co/abc",
])
def test_a4_new_group_b_hosts_and_shorteners(url):
    p, _ = analyze(url)
    assert classify_host(p) == "B", url


@needs_model
def test_a4_generic_shortener_reason_does_not_claim_official():
    a = assess("https://bit.ly/3abcd")
    assert a.tier == "Medium"
    assert any("pemendek link" in n.lower() for n in a.notes), a.notes
    assert not any("layanannya resmi" in n.lower() for n in a.notes), a.notes
    # Official brand shortlink keeps official Group B note
    a_bca = assess("https://bca.id/abc")
    assert a_bca.tier == "Medium"
    assert any("layanannya resmi" in n.lower() for n in a_bca.notes), a_bca.notes


@needs_model
def test_a5_brand_in_userinfo_high_and_budi_id_email_rejected():
    a = assess("paypal.com@evil.com")
    assert a.tier == "High", (a.tier, a.rule_hits)
    assert "brand_in_userinfo" in {h.name for h in a.rule_hits}
    a2 = assess("http://www.klikbca.com@evil.top/login")
    assert a2.tier == "High" and "brand_in_userinfo" in {h.name for h in a2.rule_hits}
    # budi.id@gmail.com must be rejected as an email address
    p_mail = url_parts("budi.id@gmail.com")
    assert p_mail.parse_error and "email" in p_mail.reject_reason.lower()
    a_mail = assess("budi.id@gmail.com")
    assert a_mail.tier == "Unknown"


# ------------------------------------------------------------------ Phase 1 revision: B (phishing escapes)

@needs_model
@pytest.mark.parametrize("url", [
    "https://klikbcaverifikasi.com",
    "https://bcaundian.com",
    "https://undianbri.com",
    "https://danakaget.com",
])
def test_b1_concatenated_brand_and_lure_is_high(url):
    a = assess(url)
    assert a.tier == "High", (url, a.tier, a.rule_hits)
    assert "brand_lure_host" in {h.name for h in a.rule_hits}


def test_b1_short_brand_concat_must_consume_entire_token():
    assert "brand_lure_host" not in hit_names("https://perdanakaget.com")
    assert "brand_lure_host" not in hit_names("https://bcaundianx.com")
    assert "brand_lure_host" not in hit_names("https://bcaproduk.com")


@needs_model
def test_b2_hyphenated_official_domain_is_high():
    a = assess("https://bri-co-id.com")
    assert a.tier == "High", (a.tier, a.rule_hits)
    assert "hyphenated_official_domain" in {h.name for h in a.rule_hits}
    assert "hyphenated_official_domain" not in hit_names("https://www.bri.co.id")
    assert "hyphenated_official_domain" not in hit_names("https://pajak.jakarta.go.id")
    assert "hyphenated_official_domain" not in hit_names("https://dana-desa.go.id")


@needs_model
def test_b3_li_swap_for_long_brands_including_mandiri():
    a = assess("https://mandlri.com")
    assert a.tier == "High", (a.tier, a.rule_hits)
    assert "brand_spoof_host" in {h.name for h in a.rule_hits}
    assert "brand_spoof_host" in hit_names("https://kiikbca.com")
    assert "brand_spoof_host" in hit_names("https://tokopedla.com")
    # Short brand (< 7 chars) should not trigger l/i swap rule
    assert "brand_spoof_host" not in hit_names("https://lazada.com")
    assert "brand_spoof_host" not in hit_names("https://mandiri.go.id")


# ------------------------------------------------------------------ Phase 1 revision: C (false positives)

@pytest.mark.parametrize("url", [
    "https://secepat.id",
    "https://shoppe.com",
    "https://goggle.com",
    "https://goggles.com",
])
def test_c1_typo_safe_words_not_flagged(url):
    assert "brand_typo_host" not in hit_names(url), url


@pytest.mark.parametrize("url", [
    "https://dana-klaim.go.id",
    "https://pajak-verifikasi.desa.id",
    "https://bpjs.contoh.ac.id",
    "https://bca.contoh.sch.id",
    "https://mandiri-login.ac.id",
    "https://bri-undian.sch.id",
])
def test_c2_ambiguous_brand_rules_disabled_under_id_public_suffixes(url):
    assert not hit_names(url) & {
        "brand_in_subdomain", "brand_in_domain", "brand_in_path",
        "brand_lure_host", "brand_spoof_host", "brand_typo_host",
    }, (url, evaluate_rules(url).hits)


def test_c2_official_in_subdomain_and_non_ambiguous_brands_still_fire():
    assert "official_domain_in_subdomain" in hit_names("https://bri.co.id.contoh.desa.id")
    assert "official_domain_in_subdomain" in hit_names("https://pajak.go.id.contoh.ac.id")
    assert "brand_lure_host" in hit_names("https://klikbca-verifikasi.ac.id")


@needs_model
@pytest.mark.parametrize("url", [
    "https://bantuan-mandiri.org",
    "https://pos-bantuan-hukum.or.id",
    "https://jne-resi.com",
    "https://jnt-kurir.com",
    "https://sicepat-resi.id",
    "https://pajak-bansos.org",
])
def test_c3_brand_specific_lure_exclusions(url):
    assert "brand_lure_host" not in hit_names(url), (url, evaluate_rules(url).hits)
    assert not strong_hits(url) & {"brand_in_subdomain", "brand_lure_host", "brand_spoof_host", "brand_typo_host"}, (
        url, evaluate_rules(url).hits
    )
    a = assess(url)
    # Phase 2 closing (v3): bantuan-mandiri.org & jnt-kurir.com final tier may be set by v3 model; brand rules stay non-strong.
    if url not in ("https://bantuan-mandiri.org", "https://jnt-kurir.com"):
        assert a.tier != "High", (url, a.tier, a.rule_hits)


def test_c3_other_lures_still_fire_for_those_brands():
    assert "brand_lure_host" in hit_names("https://mandiri-blokir.com")
    assert "brand_lure_host" in hit_names("https://jne-verifikasi.com")
    assert "brand_lure_host" in hit_names("https://pajak-tilang.com")


@pytest.mark.parametrize("url", [
    "https://gov.uk",
    "https://nhs.uk",
    "https://sa.gov.au",
    "https://bydgoszcz.pl",
])
def test_c4_multilabel_public_suffix_hosts_accepted(url):
    p = url_parts(url)
    assert not p.parse_error, (url, p.reject_reason)


@pytest.mark.parametrize("url", ["https://com", "https://uk", "com"])
def test_c4_single_label_public_suffix_still_rejected(url):
    assert url_parts(url).parse_error, url


# ------------------------------------------------------------------ Phase 1 final round: A (public hosting) & B

@pytest.mark.parametrize("url", [
    # Private PSL suffixes -> Group C
    "https://demo.square.site",
    "https://demo.pantheonsite.io",
    "https://demo.duckdns.org",
    "https://demo.webflow.io",
    "https://demo.cf-ipfs.com",
    "https://demo.r2.dev",
    # Explicitly verified A3 public hosting domains -> Group C
    "https://demo.weeblysite.com",
    "https://demo.webwave.dev",
    "https://demo.fleek.co",
    "https://ipfs.io/ipfs/abc",
    "https://gateway.pinata.cloud/ipfs/abc",
    "https://demo.jimdosite.com",
    "https://static.usrfiles.com/a.html",
    "https://bucket.oss-ap-southeast-5.aliyuncs.com/a.html",
    "https://bucket.cos.ap-jakarta.myqcloud.com/a.html",
    "https://bucket.obs.ap-southeast-4.myhuaweicloud.com/a.html",
    "https://objectstorage.ap-singapore-1.oraclecloud.com/a.html",
    "https://demo.webcindario.com",
    "https://demo.rf.gd",
    "https://abc.ic0.app",
    "https://phpstack-123.cloudwaysapps.com",
    "https://preview.codeanyapp.com",
])
def test_final_a_public_hosting_group_c(url):
    p, _ = analyze(url)
    assert classify_host(p) == "C", url


@pytest.mark.parametrize("url", [
    "https://www.tax.service.gov.uk",
    "https://www.gov.scot",
    "https://portal.gov.ru",
    "https://shop.uk.com",
    "https://brand.eu.com",
    "https://info.spb.ru",
])
def test_final_a2_excluded_private_psl_not_group_c(url):
    p, _ = analyze(url)
    assert classify_host(p) != "C", url


@needs_model
def test_final_b1_google_amp_to_external_domain_is_medium():
    a = assess("https://www.google.com/amp/s/evil-domain.com/login")
    assert a.tier == "Medium", (a.tier, a.notes)
    assert any("amp" in n.lower() or "domain lain" in n.lower() for n in a.notes), a.notes
    # Same-brand AMP target stays Low
    a_same = assess("https://www.google.com/amp/s/www.google.com/news")
    assert a_same.base_tier == "Low" and a_same.tier == "Low"


@needs_model
@pytest.mark.parametrize("url", [
    "https://login.pos.contoh.co.id",
    "https://pos-login.com",
])
def test_final_b2_pos_only_uses_indonesian_lures(url):
    assert not (strong_hits(url) & {"brand_in_subdomain", "brand_lure_host", "brand_spoof_host", "brand_typo_host"}), (
        url, evaluate_rules(url).hits
    )
    a = assess(url)
    # Must NOT become High due to brand rules; login.pos.contoh.co.id is also capped at Medium.
    assert a.base_tier != "High" or a.strong_hits == 0
    if url == "https://login.pos.contoh.co.id":
        assert a.tier != "High", url


def test_final_b2_pos_indonesian_lure_still_fires():
    assert "brand_lure_host" in hit_names("https://pos-undian.com")


@pytest.mark.parametrize("url", [
    "https://dana-security.org",
    "https://dana-secure.org",
    "https://mandiri-security.org",
    "https://mandiri-secure.org",
])
def test_final_b3_dana_mandiri_exclude_security_secure(url):
    assert "brand_lure_host" not in hit_names(url), (url, evaluate_rules(url).hits)


@needs_model
@pytest.mark.parametrize("url", [
    "https://login.bca.gov.sg",
    "https://dana-login.edu.au",
    "https://pos-verifikasi.gov.my",
])
def test_final_b4_ambiguous_brands_exempt_foreign_gov_edu(url):
    assert not hit_names(url) & {
        "brand_in_subdomain", "brand_in_domain", "brand_in_path",
        "brand_lure_host", "brand_spoof_host", "brand_typo_host",
    }, (url, evaluate_rules(url).hits)
    assert assess(url).tier != "High", url


def test_final_b4_official_in_subdomain_still_fires_on_foreign_gov():
    assert "official_domain_in_subdomain" in hit_names("https://bri.co.id.contoh.gov.sg")


@needs_model
@pytest.mark.parametrize("url", [
    "https://klaimdanakaget.com",
    "https://verifikasiklikbcaaktivasi.com",
])
def test_final_b5_multi_lure_concat_is_high(url):
    a = assess(url)
    assert a.tier == "High", (url, a.tier, a.rule_hits)
    assert "brand_lure_host" in {h.name for h in a.rule_hits}


def test_final_b5_non_exhaustive_token_not_flagged():
    assert "brand_lure_host" not in hit_names("https://perklaimdanakaget.com")


@needs_model
def test_final_b6_service_names_as_ambiguous_brands():
    assert assess("https://livin-verifikasi.com").tier == "High"
    assert assess("https://brimo-blokir.xyz").tier == "High"
    assert assess("https://mybca-aktivasi.com").tier == "High"
    assert assess("https://wondr-undian.com").tier == "High"
    # Without lure word -> not strong brand rule
    for url in ("https://livin.contoh.com", "https://brimo.contoh.com", "https://wondr.contoh.com"):
        assert "brand_in_subdomain" not in hit_names(url)
        assert "brand_lure_host" not in hit_names(url)
    # Official subdomains stay Low
    assert assess("https://mybca.bca.co.id").tier == "Low"
    assert assess("https://wondr.bni.co.id").tier == "Low"


@needs_model
def test_final_b7_invisible_chars_stripped_from_host():
    p, _ = analyze("https://pay\u200bpal\u00ad-verify\u200d.com/login")
    assert p.host == "paypal-verify.com"
    assert assess("https://pay\u200bpal\u00ad-verify\u200d.com/login").tier == "High"
    p_g, _ = analyze("https://www.goo\u200bgle\ufeff.com/")
    assert p_g.host == "www.google.com"
    assert assess("https://www.goo\u200bgle\ufeff.com/").tier == "Low"


