"""Langkah 0 tests: brand tokens in Group C public hosting subdomains (minimum Medium)."""
from __future__ import annotations

import numpy as np
import pytest

from api import main as api_main
from api.config import Settings
from fastapi.testclient import TestClient

from src.features import url_parts
from src.hybrid import assess, load_config, load_verified_model
from src.rules import classify_host, evaluate_rules
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize("url,expected_brand,expected_domain", [
    ("https://bri-layanan.vercel.app/", "BRI", "bri.co.id"),
    ("https://bri-cs.pages.dev/", "BRI", "bri.co.id"),
    ("https://layanan-bri.pages.dev/", "BRI", "bri.co.id"),
    ("https://bca.tarif.pages.dev/", "BCA", "bca.co.id"),
    ("https://bni-nasabah.netlify.app/", "BNI", "bni.co.id"),
    ("https://dana-promo.web.app/", "DANA", "dana.id"),
    ("https://mandiri-online.blogspot.com/", "Bank Mandiri", "bankmandiri.co.id"),
    ("https://pln-resmi.github.io/", "PLN", "pln.co.id"),
    ("https://dana-bantuan.vercel.app/", "DANA", "dana.id"),
    ("https://ovo-festival.pages.dev/", "OVO", "ovo.id"),
    ("https://jne-center.netlify.app/", "JNE", "jne.co.id"),
    ("https://btn-layanan.pages.dev/", "BTN", "btn.co.id"),
    ("https://permata-layanan.pages.dev/", "PermataBank", "permatabank.com"),
    ("https://bri-id.pages.dev/", "BRI", "bri.co.id"),
])
def test_ambiguous_brand_with_hosting_keyword_is_min_medium_with_official(url, expected_brand, expected_domain):
    assert classify_host(url_parts(url)) == "C"
    hits = {h.name for h in evaluate_rules(url).hits}
    assert "brand_in_hosting_subdomain" in hits
    a_lo = assess(url, bundle=v3_bundle(0.05))
    assert a_lo.tier == "Medium"
    # Weak rule + Medium floor must NOT escalate Medium -> High by itself
    a_mid = assess(url, bundle=v3_bundle(0.50))
    assert a_mid.tier == "Medium"

    # API exposes brand reason and situs_resmi
    cfg = load_config()
    bundle = v3_bundle(0.05)
    app = api_main.create_app(settings=Settings(rate_limit_per_minute=100), config=cfg, bundle=bundle)
    with TestClient(app) as c:
        data = c.post("/api/check", json={"url": url}).json()
        assert data["tingkat"] == "sedang"
        assert data["situs_resmi"] == {"merek": expected_brand, "domain": expected_domain}
        assert any(item["kode"] == "brand_in_hosting_subdomain" for item in data["alasan"])


def test_bpjs_bantuan_hosting_already_high_via_brand_lure():
    # 'bantuan' is already an active lure for bpjs (not excluded like dana), so brand_lure_host escalates to High.
    url = "https://bpjs-bantuan.vercel.app/"
    assert assess(url, bundle=v3_bundle(0.05)).tier == "High"


@pytest.mark.parametrize("url", [
    "https://toko-bri.vercel.app/",
    "https://portofolio-dana.github.io/",
    "https://rumah-mandiri.blogspot.com/",
    "https://pos-kota.pages.dev/",
])
def test_ambiguous_brand_without_keyword_not_flagged_by_hosting_rule(url):
    hits = {h.name for h in evaluate_rules(url).hits}
    assert "brand_in_hosting_subdomain" not in hits
    assert assess(url, bundle=v3_bundle(0.05)).tier == "Low"


def test_non_ambiguous_brand_in_group_c_subdomain_still_escalates_and_shows_official():
    url = "https://tokopedia-info.pages.dev/"
    assert classify_host(url_parts(url)) == "C"
    a_lo = assess(url, bundle=v3_bundle(0.05))
    assert a_lo.tier in ("Medium", "High")
    cfg = load_config()
    app = api_main.create_app(settings=Settings(rate_limit_per_minute=100), config=cfg, bundle=v3_bundle(0.05))
    with TestClient(app) as c:
        data = c.post("/api/check", json={"url": url}).json()
        assert data["tingkat"] in ("sedang", "tinggi")
        assert data["situs_resmi"] == {"merek": "Tokopedia", "domain": "tokopedia.com"}


def test_non_hosting_group_d_not_hit_by_hosting_rule():
    assert "brand_in_hosting_subdomain" not in {h.name for h in evaluate_rules("https://bri-layanan.example.com/").hits}


@pytest.mark.parametrize("url", [
    "https://www.btn.co.id/",
    "https://www.permatabank.com/",
    "https://www.danamon.co.id/",
    "https://www.ocbc.id/",
    "https://www.ocbcnisp.com/",
    "https://www.maybank.co.id/",
    "https://www.maybank2u.co.id/",
    "https://www.panin.co.id/",
    "https://www.bankbjb.co.id/",
    "https://www.jago.com/",
    "https://www.seabank.co.id/",
    "https://www.jenius.com/",
    "https://www.btpn.com/",
    "https://www.smbci.com/",
    "https://www.bankmuamalat.co.id/",
    "https://www.bankmega.com/",
    "https://blubybcadigital.id/",
    "https://www.bcadigital.co.id/",
    "https://www.allobank.com/",
    "https://www.bankneocommerce.co.id/",
    "https://www.neobank.id/",
    "https://www.superbank.id/",
    "https://www.uob.co.id/",
    "https://www.linkaja.id/",
    "https://www.kai.id/",
    "https://www.jasaraharja.co.id/",
    "https://www.telkomsel.com/indihome",
    "https://www.myrepublic.co.id/",
    "https://www.akulaku.com/",
    "https://www.akulakufinance.co.id/",
    "https://www.kredivo.com/",
    "https://explore.kredivo.id/",
    "https://flip.id/",
])
def test_new_26_official_sites_are_group_a_low(url):
    assert classify_host(url_parts(url)) == "A", url
    assert assess(url, bundle=v3_bundle(0.95)).tier == "Low", url
