"""Tes menyeluruh untuk API FastAPI TahanKlik (Fase 3)."""
from __future__ import annotations

import ast
import json
import logging
import re
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from api import security, service, texts
from api.config import Settings
from src import hybrid
from src.features import url_parts
from src.hybrid import assess, load_config, load_verified_model
from src.rules import BRANDS, RULES_BY_NAME, _is_official_for_brand

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "https://sentinel-rahasia-xyz-9918273645.example/token-unik-abc"


@pytest.fixture(scope="module")
def loaded_model():
    cfg = load_config()
    bundle = load_verified_model(ROOT / cfg["model_path"], expected_sha256=cfg["model_sha256"])
    return cfg, bundle


@pytest.fixture()
def client(loaded_model):
    cfg, bundle = loaded_model
    app = api_main.create_app(
        settings=Settings(rate_limit_per_minute=10_000),
        config=cfg,
        bundle=bundle,
    )
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------------ 1. Kelengkapan & gaya bahasa api/texts.py

def _iter_user_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_user_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_user_strings(v)


def test_texts_cover_all_rules_notes_tiers_rejects_and_brands():
    # Every rule in src/rules.py
    missing_rules = set(RULES_BY_NAME.keys()) - set(texts.RULE_TEXTS.keys())
    assert not missing_rules, f"Aturan belum punya teks ID: {missing_rules}"

    # Every NOTE_* constant in src/hybrid.py
    hybrid_notes = {
        getattr(hybrid, name)
        for name in dir(hybrid)
        if name.startswith("NOTE_") and isinstance(getattr(hybrid, name), str)
    }
    missing_notes = hybrid_notes - set(texts.NOTE_TEXTS.keys())
    assert not missing_notes, f"Catatan hybrid belum punya teks ID: {missing_notes}"

    # Every tier
    for eng, indo in texts.TIER_MAP.items():
        assert indo in texts.TIER_TEXTS, indo
        if indo != "tidak_dapat_diperiksa":
            assert indo in texts.MODEL_ONLY_REASONS, indo

    # Every reject_reason literal in src/features.py
    src_text = (ROOT / "src" / "features.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    found_rejects = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "reject_reason" and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value:
                    found_rejects.add(node.value.value)
        elif isinstance(node, ast.keyword) and node.arg == "reject_reason" and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value:
            found_rejects.add(node.value.value)
    missing_rejects = found_rejects - set(texts.REJECT_REASON_TEXTS.keys())
    assert not missing_rejects, f"Alasan penolakan belum punya teks ID: {missing_rejects}"

    # Every brand in src/brands.json has one customer-facing official domain
    assert set(texts.BRAND_OFFICIAL_DISPLAY.keys()) == set(BRANDS.keys())
    for brand, info in texts.BRAND_OFFICIAL_DISPLAY.items():
        dom = info["domain"]
        assert info["merek"] and dom
        p = url_parts("https://" + dom)
        assert _is_official_for_brand(brand, p), f"{brand} -> {dom} bukan domain resmi brand tersebut"


def test_texts_avoid_jargon_and_never_call_links_safe():
    forbidden = ("subdomain", "host", "punycode", "query", "hostname", "domain", "model", "peramban", "aman")
    forbidden_phrases = ("hentikan proses", "aturan tanda bahaya kuat")
    all_strings = list(_iter_user_strings([
        texts.TIER_TEXTS,
        texts.HIGH_PATTERN_ONLY_SUMMARY,
        texts.HIGH_WITH_MEDIUM_PATTERN_TEXT,
        texts.MODEL_ONLY_REASONS,
        texts.EXTRA_REASON_TEXTS,
        texts.RULE_TEXTS,
        texts.NOTE_TEXTS,
        texts.REDIRECT_NOTE_TEXTS,
        texts.REJECT_REASON_TEXTS,
        texts.API_ERRORS,
    ]))
    for s in all_strings:
        low = s.lower()
        for word in forbidden:
            assert not re.search(rf"\b{word}\b", low), f"Istilah terlarang '{word}' muncul di: {s}"
        for phrase in forbidden_phrases:
            assert phrase not in low, f"Frasa terlarang '{phrase}' muncul di: {s}"
    # Tingkat rendah wajib mengingatkan penipuan tetap bisa lolos.
    low_ringkasan = texts.TIER_TEXTS["rendah"]["ringkasan"].lower()
    assert "tidak berarti" in low_ringkasan and "lolos" in low_ringkasan
    # Tingkat tinggi wajib mencantumkan iasc.ojk.go.id dan Kontak OJK 157.
    high_saran = " ".join(texts.TIER_TEXTS["tinggi"]["saran"])
    assert "iasc.ojk.go.id" in high_saran and "157" in high_saran


# ------------------------------------------------------------------ 2. Paritas 100+ URL (Grup A-D & seluruh aturan)

PARITY_URLS = [
    # Group A (official brands, incl. Indonesia & global)
    "https://www.klikbca.com",
    "https://ibank.klikbca.com",
    "https://www.bca.co.id",
    "https://www.bri.co.id",
    "https://qlolabybri.com",
    "https://www.bni.co.id",
    "https://www.bankmandiri.co.id",
    "https://www.bankbsi.co.id",
    "https://www.cimbniaga.co.id",
    "https://www.dana.id",
    "https://www.ovo.id",
    "https://gopay.co.id",
    "https://www.gojek.com",
    "https://www.tokopedia.com",
    "https://shopee.co.id",
    "https://www.lazada.co.id",
    "https://www.bukalapak.com",
    "https://www.jne.co.id",
    "https://jet.co.id",
    "https://www.sicepat.com",
    "https://www.posindonesia.co.id",
    "https://www.pajak.go.id",
    "https://www.bpjs-kesehatan.go.id",
    "https://www.bpjsketenagakerjaan.go.id",
    "https://konfirmasi-etle.polri.go.id/",
    "https://etilang.polri.go.id/",
    "https://www.google.com",
    "https://mail.google.com",
    "https://www.google.co.th/",
    "https://www.ebay.ie/",
    "https://www.telkomsel.com/",
    "https://www.xlsmart.co.id/",
    "https://account.bliblitiket.com/",
    "https://telegram.org/",
    "https://www.google.com/url?q=https://evil-domain.com",
    "https://www.google.com/amp/s/evil-domain.com/login",
    "https://l.facebook.com/l.php?u=https%3A%2F%2Fevil-domain.com",
    "https://www.facebook.com/sharer.php?u=https://evil-domain.com",
    "https://www.google.com/r/https://evil-domain.com/login",
    # Group B (official user content, shorteners, third-party content hosts)
    "https://bit.ly/abc",
    "https://tinyurl.com/abc",
    "https://s.id/demo",
    "https://bca.id/abc",
    "https://bni.id/wondr",
    "https://forms.gle/abc",
    "https://docs.google.com/document/d/abc",
    "https://drive.google.com/file/d/abc",
    "https://sites.google.com/view/demo",
    "https://forms.office.com/r/abc",
    "https://paypal.me/user",
    "https://chat.whatsapp.com/AbCdEf",
    "https://t.me/channel",
    "https://vt.tiktok.com/ZSYabc/",
    "https://www.tiktoklinksafety.com/link",
    "https://form.jotform.com/12345",
    "https://heylink.me/tokoku",
    "https://lynk.id/toko",
    "https://www.mediafire.com/file/abc/doc.zip",
    "https://www.figma.com/proto/abc",
    "https://trello.com/b/abc/board",
    "https://buy.stripe.com/test_123",
    "https://docs.zoom.us/doc/abc",
    "https://www.figma.com/",
    "https://jotform.com/",
    # Group C (public hosting & abused hosting)
    "https://klikbca-verifikasi.web.app/login",
    "https://layanan-bri.pages.dev",
    "https://klikbca-verifikasi.pages.dev",
    "https://microsoft-login.z13.web.core.windows.net",
    "https://acct.blob.core.windows.net/data/index.html",
    "https://demo.eastus.cloudapp.azure.com/",
    "https://my-project.github.io/",
    "https://diamond-gratis.blogspot.com/",
    "https://my-app.duckdns.org/",
    "https://portal.000webhostapp.com/login",
    "https://rumah.ddns.net/",
    "https://storage.googleapis.com/bucket/a.html",
    "https://video-viral-indo.pages.dev/",
    # Group D + rules coverage (all 26 rules)
    "https://tokokuebunda.com",
    "https://login.telegram.com",
    "https://www.wikipedia.org",
    "https://docs.python.org/3/",
    "https://www.spotify.com/id-id/",
    "https://ipb.ac.id/",
    "https://bpids.ipb.ac.id/login",
    "https://bakorwilmalang.jatimprov.go.id/promo",
    "https://random-hacked.polri.go.id/login",
    "https://surat-tilang-elektronik.click/etilang.apk",
    "https://contoh.top/UndanganPernikahan.apk",
    "https://contoh-dev.org/rilis/aplikasi-v2.apk",
    "http://203.0.113.45/login",
    "http://3405803821/login",
    "http://paypal.com@evil.example/",
    "https://pаypal.com/",
    "https://xn--pypal-4ve.com/",
    "https://münchen.de/",
    "https://bri.co.id.contoh-palsu.com/",
    "https://bri-co-id.com/",
    "https://paypa1.com/login",
    "https://micros0ft.com/",
    "https://g00gle.com/",
    "https://mandlri.com/",
    "https://payapl.com/",
    "https://paypal-tips.com/",
    "https://dana-bantuan.org/",
    "https://github.com/paypal/paypal-checkout-components",
    "https://example.com/r/https://evil.example/x",
    "https://web.archive.org/web/2020/https://example.com",
    "https://example.com/login?url=https://evil.example",
    "http://example.com/login/verify-account",
    "https://example.com/" + "z" * 120,
    "https://example.com/file.exe",
    "https://a.b.c.d.example.com:8080/",
    "https://info-viral.xyz/",
    "https://cek-bansos-2026.xyz/",
    "hxxps://paypal[.]com[.]evil[.]com/login",
    "klikbca.com",
    # Unknown / rejected
    "halo apa kabar",
    "nama@gmail.com",
]


def test_parity_with_assess_for_over_100_urls(client, loaded_model):
    cfg, bundle = loaded_model
    assert len(PARITY_URLS) >= 100
    seen_rules = set()
    seen_groups = set()
    for url in PARITY_URLS:
        a = assess(url, bundle=bundle, config=cfg)
        seen_rules.update(h.name for h in a.rule_hits)
        if a.host_group:
            seen_groups.add(a.host_group)
        resp = client.post("/api/check", json={"url": url})
        data = resp.json()
        expected_tier = texts.TIER_MAP[a.tier]
        assert resp.status_code == (422 if expected_tier == "tidak_dapat_diperiksa" else 200), url
        assert set(data.keys()) == {
            "tingkat", "judul", "ringkasan", "alasan", "saran", "alamat", "situs_resmi", "versi_model",
        }
        assert data["tingkat"] == expected_tier, (url, data, a)
        assert 1 <= len(data["alasan"]) <= 5, (url, data["alasan"])
        # Order: kuat -> lemah -> info
        rank = {"kuat": 0, "lemah": 1, "info": 2}
        ranks = [rank[item["kekuatan"]] for item in data["alasan"]]
        assert ranks == sorted(ranks), (url, data["alasan"])
        # Model score must never appear
        raw_text = json.dumps(data).lower()
        assert "ml_score" not in raw_text and "skor_model" not in raw_text and "cut_points" not in raw_text
        # Every sedang/tinggi result must have at least 1 reason outside the 6 weak noise rules.
        if data["tingkat"] in ("sedang", "tinggi"):
            weak_noise = {"no_https", "long_or_encoded", "keywords", "deep_subdomains", "brand_in_path", "url_in_query"}
            assert any(item["kode"] not in weak_noise for item in data["alasan"]), (url, data["alasan"])
    assert seen_groups == {"A", "B", "C", "D"}
    assert seen_rules == set(RULES_BY_NAME.keys()), set(RULES_BY_NAME.keys()) - seen_rules


def test_sample_responses_and_situs_resmi(client):
    r_bca = client.post("/api/check", json={"url": "https://www.klikbca.com"}).json()
    assert r_bca["tingkat"] == "rendah" and r_bca["situs_resmi"] is None

    r_fake = client.post("/api/check", json={"url": "https://klikbca-verifikasi.web.app/login"}).json()
    assert r_fake["tingkat"] == "tinggi"
    assert r_fake["situs_resmi"] == {"merek": "KlikBCA", "domain": "klikbca.com"}
    for item in r_fake["alasan"]:
        if item["kode"] == "pola_alamat_sedang":
            assert item["teks"] == texts.HIGH_WITH_MEDIUM_PATTERN_TEXT
            assert "diperiksa lagi" not in item["teks"]

    r_apk = client.post("/api/check", json={"url": "https://surat-tilang-elektronik.click/etilang.apk"}).json()
    assert r_apk["tingkat"] == "tinggi"
    assert any(a["kode"] == "apk_lure_download" for a in r_apk["alasan"])

    r_bit = client.post("/api/check", json={"url": "https://bit.ly/abc"}).json()
    assert r_bit["tingkat"] == "sedang"

    r_bri = client.post("/api/check", json={"url": "https://layanan-bri.pages.dev"}).json()
    assert r_bri["tingkat"] == "sedang"
    # Langkah 0: 'bri' + 'layanan' di hosting gratis memicu brand_in_hosting_subdomain & situs_resmi BRI.
    assert r_bri["situs_resmi"] == {"merek": "BRI", "domain": "bri.co.id"}
    codes_bri = [item["kode"] for item in r_bri["alasan"]]
    assert "brand_in_hosting_subdomain" in codes_bri
    assert "pola_alamat_sedang" in codes_bri
    assert "layanan_hosting_gratis" in codes_bri
    assert codes_bri.index("brand_in_hosting_subdomain") < codes_bri.index("layanan_hosting_gratis")
    assert any("pages.dev" in item["teks"] for item in r_bri["alasan"] if item["kode"] == "layanan_hosting_gratis")

    r_tokped = client.post("/api/check", json={"url": "https://www.tokopedia.com"}).json()
    assert r_tokped["tingkat"] == "rendah"
    assert r_tokped["alasan"][0]["teks"] == "Alamat ini tercatat sebagai alamat resmi Tokopedia."

    r_detik = client.post("/api/check", json={"url": "https://www.detik.com"}).json()
    assert r_detik["tingkat"] == "rendah"
    assert r_detik["alasan"][0]["teks"] == "Ini situs yang sudah dikenal luas. Tetap periksa isi halamannya sebelum mengisi data."

    r_tg = client.post("/api/check", json={"url": "https://login.telegram.com"}).json()
    if r_tg["tingkat"] == "tinggi":
        assert r_tg["ringkasan"] == texts.HIGH_PATTERN_ONLY_SUMMARY
        assert "tanda kuat" not in r_tg["ringkasan"].lower()

    r_bad = client.post("/api/check", json={"url": "halo apa kabar"})
    assert r_bad.status_code == 422
    assert r_bad.json()["tingkat"] == "tidak_dapat_diperiksa"
    assert r_bad.json()["alamat"] == {"host": "", "domain_utama": "", "tampilan_aman": ""}

    # Verify model-only reason is present for Group D URL without rule hits
    r_kue = client.post("/api/check", json={"url": "https://tokokuebunda.com"}).json()
    assert len(r_kue["alasan"]) >= 1
    assert r_kue["alasan"][0]["kode"].startswith("pola_alamat_")


# ------------------------------------------------------------------ 3. Input rusak & validasi

@pytest.mark.parametrize("raw_body,expected_status", [
    (b"", 422),
    (b"{bad json", 422),
    (b"[]", 422),
    (b'{"url": ""}', 422),
    (b'{"url": "   "}', 422),
    (b'{"url": 123}', 422),
    (b'{"url": null}', 422),
    (b'{"url": "https://example.com", "extra": true}', 422),
    (b'{"lain": "https://example.com"}', 422),
    (json.dumps({"url": "https://example.com/" + "a" * 4100}).encode("utf-8"), 422),
    (b'{"url": "https://example.com/a\x00b"}', 422),
    (b'{"url": "https://example.com/\\ud800"}', 422),
    (b'{"url": "http://192.168.1.1/login"}', 422),
    (b'{"url": "http://127.0.0.1/"}', 422),
    (b'{"url": "javascript:alert(1)"}', 422),
    (b'{"url": "budi.santoso@gmail.com"}', 422),
    (b'{"url": "https://example.com/' + b"a" * 17_000 + b'"}', 413),
    (b"[" * 15_000, 422),
    (b"{" * 15_000, 422),
])
def test_malformed_and_rejected_inputs(client, raw_body, expected_status):
    resp = client.post("/api/check", content=raw_body, headers={"Content-Type": "application/json"})
    assert resp.status_code == expected_status
    data = resp.json()
    assert data["tingkat"] == "tidak_dapat_diperiksa"
    assert "sentinel" not in resp.text
    assert "traceback" not in resp.text.lower()


def test_chunked_body_over_16kb_rejected_before_processing(client):
    def gen():
        for _ in range(18):
            yield b"a" * 1024

    resp = client.post("/api/check", content=gen(), headers={"Content-Type": "application/json"})
    assert resp.status_code == 413


# ------------------------------------------------------------------ 4. Privasi, log, error, jaringan

def test_sentinel_never_in_logs_or_errors_even_when_assess_crashes(loaded_model, caplog, monkeypatch):
    cfg, bundle = loaded_model

    def boom(url, bundle=None, config=None):
        raise RuntimeError(f"CRASH LEAKING {url}")

    monkeypatch.setattr(service, "assess", boom)
    app = api_main.create_app(settings=Settings(rate_limit_per_minute=100), config=cfg, bundle=bundle)
    with caplog.at_level(logging.DEBUG), TestClient(app, raise_server_exceptions=False) as c:
        r_err = c.post("/api/check", json={"url": SENTINEL})
        assert r_err.status_code == 500
        assert SENTINEL not in r_err.text and "sentinel-rahasia" not in r_err.text and "CRASH" not in r_err.text
        r_val = c.post("/api/check", content=json.dumps({"url": SENTINEL, "extra": 1}), headers={"Content-Type": "application/json"})
        assert r_val.status_code == 422
        assert SENTINEL not in r_val.text and "sentinel-rahasia" not in r_val.text
    logs = caplog.text
    assert "sentinel-rahasia" not in logs and "token-unik-abc" not in logs


def test_no_outbound_network_during_check(client, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Outbound network call attempted!")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    r = client.post("/api/check", json={"url": "https://klikbca-verifikasi.web.app/login"})
    assert r.status_code == 200 and r.json()["tingkat"] == "tinggi"


# ------------------------------------------------------------------ 5. Rate limit, proxy, CORS, header, docs, health, startup

def test_rate_limit_per_ip_and_ipv6_slash_64_and_bounded_memory(loaded_model):
    cfg, bundle = loaded_model
    app = api_main.create_app(settings=Settings(rate_limit_per_minute=30), config=cfg, bundle=bundle)
    with TestClient(app) as c:
        for _ in range(30):
            assert c.post("/api/check", json={"url": "https://www.google.com"}).status_code == 200
        r31 = c.post("/api/check", json={"url": "https://www.google.com"})
        assert r31.status_code == 429
        assert int(r31.headers["retry-after"]) >= 1

    # Unit check: IPv6 grouped by /64 & LRU bounded size
    lim = security.RateLimiter(limit=2, window_seconds=60.0, max_clients=2)
    k1 = security.client_key("2001:db8:1:2::1", None, ())
    k2 = security.client_key("2001:db8:1:2::ffff", None, ())
    assert k1 == k2 == "2001:db8:1:2::/64"
    assert lim.allow(k1, now=0.0)[0] is True
    assert lim.allow(k2, now=1.0)[0] is True
    assert lim.allow(k1, now=2.0)[0] is False
    # Eviction check
    lim.allow("198.51.100.1", now=3.0)
    lim.allow("198.51.100.2", now=4.0)
    assert len(lim._hits) == 2


def test_spoofed_xff_ignored_unless_trusted_proxy():
    # Default: no trusted proxies -> ignore X-Forwarded-For
    assert security.client_key("203.0.113.10", "198.51.100.99", ()) == "203.0.113.10"
    # Trusted proxy configured -> honor rightmost untrusted hop
    trusted = security.parse_trusted_proxies(("10.0.0.1/32", "10.0.0.2/32"))
    assert security.client_key("10.0.0.1", "198.51.100.55, 10.0.0.2", trusted) == "198.51.100.55"
    # Untrusted peer cannot spoof even when trusted_proxies is set
    assert security.client_key("203.0.113.10", "198.51.100.55", trusted) == "203.0.113.10"


def test_cors_closed_by_default_and_configurable(loaded_model):
    cfg, bundle = loaded_model
    app_closed = api_main.create_app(settings=Settings(), config=cfg, bundle=bundle)
    with TestClient(app_closed) as c:
        r = c.options(
            "/api/check",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in r.headers

    app_open = api_main.create_app(
        settings=Settings(cors_origins=("https://tahanklik.id",)),
        config=cfg,
        bundle=bundle,
    )
    with TestClient(app_open) as c:
        ok = c.post("/api/check", json={"url": "https://www.google.com"}, headers={"Origin": "https://tahanklik.id"})
        assert ok.headers.get("access-control-allow-origin") == "https://tahanklik.id"
        bad = c.post("/api/check", json={"url": "https://www.google.com"}, headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in bad.headers


def test_security_headers_docs_off_no_get_url_and_health_503(loaded_model):
    cfg, bundle = loaded_model
    app_unready = api_main.create_app(settings=Settings(), config=cfg, bundle=bundle)
    # Without entering lifespan, app.state.ready is False -> 503
    c_unready = TestClient(app_unready)
    rh = c_unready.get("/api/health")
    assert rh.status_code == 503
    assert rh.headers["cache-control"] == "no-store"
    assert rh.headers["x-content-type-options"] == "nosniff"
    assert rh.headers["referrer-policy"] == "no-referrer"
    assert "content-security-policy" in rh.headers

    with TestClient(app_unready) as c:
        rh_ok = c.get("/api/health")
        assert rh_ok.status_code == 200
        assert set(rh_ok.json().keys()) == {"status", "versi_model"}
        assert rh_ok.json()["versi_model"] == "logreg_ngram_tld-v3"
        # OpenAPI docs off by default
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert c.get(path).status_code == 404
        # No GET /api/check endpoint accepting URL
        assert c.get("/api/check?url=https://www.google.com").status_code == 405

    app_docs = api_main.create_app(settings=Settings(enable_docs=True), config=cfg, bundle=bundle)
    with TestClient(app_docs) as c:
        assert c.get("/openapi.json").status_code == 200


def test_startup_fails_on_bad_model_sha256(loaded_model):
    cfg, _ = loaded_model
    bad_cfg = {**cfg, "model_sha256": "0" * 64}
    app = api_main.create_app(settings=Settings(), config=bad_cfg, bundle=None)
    with pytest.raises(ValueError, match="SHA-256"):
        with TestClient(app):
            pass


def test_invisible_chars_escaped_in_tampilan_aman(client):
    r_bidi = client.post("/api/check", json={"url": "https://contoh.com/\u202egpj.exe"}).json()
    assert "[U+202E]" in r_bidi["alamat"]["tampilan_aman"]
    assert "\u202e" not in r_bidi["alamat"]["tampilan_aman"]
    r_zw = client.post("/api/check", json={"url": "https://con\u200btoh.com/"}).json()
    assert "[U+200B]" in r_zw["alamat"]["tampilan_aman"]
    assert "\u200b" not in r_zw["alamat"]["tampilan_aman"]


def test_real_phishing_sample_explains_medium_and_high_tiers(client):
    phish_path = ROOT / "data" / "raw" / "phishing_db" / "ALL-phishing-links.lst"
    if not phish_path.exists():
        pytest.skip("data/raw/phishing_db/ALL-phishing-links.lst not present")
    import random
    weak_noise = {"no_https", "long_or_encoded", "keywords", "deep_subdomains", "brand_in_path", "url_in_query"}
    lines = [ln.strip() for ln in phish_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    sample = random.Random(42).sample(lines, min(200, len(lines)))
    checked = 0
    for url in sample:
        r = client.post("/api/check", json={"url": url})
        if r.status_code != 200:
            continue
        data = r.json()
        if data["tingkat"] in ("sedang", "tinggi"):
            checked += 1
            assert any(item["kode"] not in weak_noise for item in data["alasan"]), (
                data["tingkat"], data["alasan"]
            )
    assert checked >= 100


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout_s: float = 20.0) -> None:
    import http.client
    import time
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("API subprocess did not start in time")


def _raw_post_check(port: int, extra_headers: list[tuple[str, str]]) -> tuple[int, dict[str, str]]:
    import http.client
    payload = b'{"url":"https://www.google.com"}'
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", "/api/check")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(len(payload)))
    for k, v in extra_headers:
        conn.putheader(k, v)
    conn.endheaders(payload)
    resp = conn.getresponse()
    resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    status = resp.status
    conn.close()
    return status, hdrs


def test_real_uvicorn_launcher_blocks_xff_bypass():
    import os
    import subprocess
    import sys

    # Case 1: Default (no trusted proxies) -> spoofed X-Forwarded-For ignored; server header absent.
    port1 = _free_port()
    env1 = {**os.environ, "TAHANKLIK_HOST": "127.0.0.1", "TAHANKLIK_PORT": str(port1)}
    env1.pop("TAHANKLIK_TRUSTED_PROXIES", None)
    p1 = subprocess.Popen(
        [sys.executable, "-m", "api"],
        cwd=str(ROOT), env=env1, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port1)
        for i in range(30):
            st, hdrs = _raw_post_check(port1, [("X-Forwarded-For", f"198.51.100.{i + 1}")])
            assert st == 200, (i, st)
            assert "server" not in hdrs
        st31, hdrs31 = _raw_post_check(port1, [("X-Forwarded-For", "198.51.100.200")])
        assert st31 == 429 and int(hdrs31["retry-after"]) >= 1
    finally:
        p1.terminate()
        p1.wait(timeout=5)

    # Case 2: Trusted proxy 127.0.0.1 -> combined XFF and two separate XFF lines still rate-limited!
    port2 = _free_port()
    env2 = {
        **os.environ,
        "TAHANKLIK_HOST": "127.0.0.1",
        "TAHANKLIK_PORT": str(port2),
        "TAHANKLIK_TRUSTED_PROXIES": "127.0.0.1",
    }
    p2 = subprocess.Popen(
        [sys.executable, "-m", "api"],
        cwd=str(ROOT), env=env2, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port2)
        # Combined header: spoofed leftmost IP changes every request, real rightmost IP stays 198.51.100.7
        for i in range(30):
            st, _ = _raw_post_check(port2, [("X-Forwarded-For", f"203.0.113.{i + 1}, 198.51.100.7")])
            assert st == 200, (i, st)
        st31, _ = _raw_post_check(port2, [("X-Forwarded-For", "203.0.113.200, 198.51.100.7")])
        assert st31 == 429

        # Two separate X-Forwarded-For header lines: spoofed first line changes, real second line stays 198.51.100.8
        for i in range(30):
            st, _ = _raw_post_check(
                port2,
                [("X-Forwarded-For", f"203.0.113.{i + 1}"), ("X-Forwarded-For", "198.51.100.8")],
            )
            assert st == 200, (i, st)
        st31_two, _ = _raw_post_check(
            port2,
            [("X-Forwarded-For", "203.0.113.201"), ("X-Forwarded-For", "198.51.100.8")],
        )
        assert st31_two == 429
    finally:
        p2.terminate()
        p2.wait(timeout=5)


def test_brand_extraction_covers_all_host_brand_rules():
    urls = [
        ("http://paypal.com@evil.example/", "paypal"),
        ("https://bri.co.id.contoh-palsu.com/", "bri"),
        ("https://bri-co-id.com/", "bri"),
        ("https://paypa1.com/", "paypal"),
        ("https://mandlri.com/", "mandiri"),
        ("https://klikbca-verifikasi.com/", "klikbca"),
        ("https://payapl.com/", "paypal"),
        ("https://login.tokopedia.contoh.xyz/", "tokopedia"),
        ("https://paypal-tips.com/", "paypal"),
    ]
    for url, expected_brand in urls:
        a = assess(url)
        matched = {service._extract_brand(h) for h in a.rule_hits if h.name in service._HOST_BRAND_RULES}
        assert expected_brand in matched, (url, matched, a.rule_hits)
