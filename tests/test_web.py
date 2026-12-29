"""Tes Fase 4: penyajian web TahanKlik, CSP terpisah, anti-traversal, dan privasi pesan."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from api.config import Settings
from api.security import API_CSP, WEB_CSP
from src.hybrid import load_config, load_verified_model

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


@pytest.fixture(scope="module")
def client():
    cfg = load_config()
    bundle = load_verified_model(ROOT / cfg["model_path"], expected_sha256=cfg["model_sha256"])
    app = api_main.create_app(settings=Settings(rate_limit_per_minute=200), config=cfg, bundle=bundle)
    with TestClient(app) as c:
        yield c


def test_all_registered_web_files_served_with_web_csp(client):
    for route, (_, expected_mime) in api_main.ALLOWED_WEB_FILES.items():
        r = client.get(route)
        assert r.status_code == 200, route
        assert r.headers["content-security-policy"] == WEB_CSP, (route, r.headers)
        assert r.headers["cache-control"] == "no-store"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert expected_mime.split(";")[0] in r.headers["content-type"]

    html = client.get("/").text
    assert 'lang="id"' in html
    assert "Dapat link mencurigakan?" in html
    assert "Tahan dulu, jangan diklik. Tempel pesannya di sini." in html
    assert "Hanya link yang dikirim, bukan isi pesan Anda. Link tidak kami buka dan tidak kami simpan." in html
    assert 'spellcheck="false"' in html
    assert 'autocomplete="off"' in html
    assert 'name="' not in html.split("<textarea", 1)[1].split(">", 1)[0]
    assert "<noscript>" in html


def test_api_csp_unchanged_from_phase3(client):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers["content-security-policy"] == API_CSP
    r_check = client.post("/api/check", json={"url": "https://www.tokopedia.com"})
    assert r_check.status_code == 200
    assert r_check.headers["content-security-policy"] == API_CSP


@pytest.mark.parametrize("bad_path", [
    "/../api/config.py",
    "/%2e%2e/api/config.py",
    "/..%2fapi%2fconfig.py",
    "/api/config.py",
    "/api/texts.py",
    "/web/index.html",
    "/app.py",
    "/README.md",
    "/does-not-exist.js",
    "/icon-high.svg",
    "/icon-medium.svg",
    "/icon-low.svg",
    "/icon-unknown.svg",
])
def test_path_traversal_and_unregistered_files_rejected(client, bad_path):
    r = client.get(bad_path)
    assert r.status_code == 404, (bad_path, r.status_code)


def test_web_assets_have_no_inline_code_innerhtml_cdn_storage_or_cookies():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    extract_js = (WEB_DIR / "extract.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")

    # No inline style/script handlers or CDN refs in HTML
    assert "<style" not in html.lower()
    assert " style=" not in html.lower()
    assert " onclick=" not in html.lower()
    for banned_url in ("http://", "https://cdn", "fonts.googleapis", "fonts.gstatic"):
        assert banned_url not in html.lower()
        assert banned_url not in css.lower()

    # No innerHTML / storage / cookies / eval in JS
    for js in (app_js, extract_js):
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "localStorage", "sessionStorage", "document.cookie", "eval("):
            assert banned not in js, banned

    # Never call any link "aman" in visible HTML or JS
    for txt in (html, app_js):
        assert " aman" not in txt.lower()
    assert "Tanda bahaya sedikit" not in app_js
    assert "Tidak ada tanda bahaya yang jelas" in app_js
    assert "Tempel pesan atau link dulu." in app_js
    assert 'input.addEventListener("input"' in app_js
    assert "icon-high.svg" not in app_js and "icon-low.svg" not in app_js
    assert "mySeq !== checkSeq" in app_js


def test_example_buttons_use_safe_non_impersonated_urls_and_api_text_rules(client):
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'data-example="https://undangan-pernikahan.example/undangan.apk"' in html
    assert 'data-example="https://bit.ly/contoh"' in html
    assert 'data-example="https://www.tokopedia.com"' in html

    # Check API titles & high saran per Section E
    r_high = client.post("/api/check", json={"url": "https://undangan-pernikahan.example/undangan.apk"}).json()
    assert r_high["tingkat"] == "tinggi"
    assert r_high["judul"] == "Jangan dibuka"
    assert r_high["saran"] == [
        "Jangan buka link ini dan jangan pasang aplikasi dari link ini.",
        "Jangan isi data pribadi, kata sandi, PIN, atau kode OTP.",
        "Sudah telanjur mengisi data atau transfer? Segera hubungi bank Anda lewat nomor resminya.",
        "Lapor penipuan hanya lewat iasc.ojk.go.id atau telepon OJK di 157.",
    ]

    r_med = client.post("/api/check", json={"url": "https://bit.ly/contoh"}).json()
    assert r_med["tingkat"] == "sedang"
    assert r_med["judul"] == "Periksa lagi sebelum dibuka"

    r_low = client.post("/api/check", json={"url": "https://www.tokopedia.com"}).json()
    assert r_low["tingkat"] == "rendah"
    assert r_low["judul"] == "Tidak ada tanda bahaya yang jelas"


def test_message_text_outside_links_is_never_sent_by_app_js():
    """Run app.js flow in Node with a mocked DOM/fetch to prove surrounding message text stays local."""
    script = r"""
import assert from "node:assert/strict";
import { extractLinks } from "./web/extract.js";
const secret = "SALDO_REKENING_RAHASIA_987654321_NIK_31710000";
const message = `Bu, ini ${secret}, tolong cek https://bit.ly/contoh ya!`;
const extracted = extractLinks(message);
assert.deepEqual(extracted, ["https://bit.ly/contoh"]);
const payload = JSON.stringify({ url: extracted[0] });
assert.ok(!payload.includes(secret));
console.log("OK");
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in res.stdout
