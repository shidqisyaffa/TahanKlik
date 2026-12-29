"""Unit tests for canonical URL normalization, v2 feature extraction, and IP-host runtime handling."""
from __future__ import annotations

import numpy as np
import pytest

from src.canonical import (
    V2_FULL_NUMERIC,
    V2_HOST_NUMERIC,
    canonicalize_url,
    extract_v2_features,
)
from src.features import HOST_FEATURES
from src.hybrid import assess, load_config

MODEL_COLUMNS = list(HOST_FEATURES)

CFG = load_config()
LOW, HIGH = CFG["cut_points"]["low"], CFG["cut_points"]["high"]


class FixedScore:
    def __init__(self, score: float):
        self.score = score
        self.called = 0

    def predict_proba(self, X):
        self.called += 1
        return np.array([[1 - self.score, self.score]] * len(X))


def _v1_bundle(score: float) -> tuple[dict, FixedScore]:
    pipe = FixedScore(score)
    return {"pipeline": pipe, "feature_columns": MODEL_COLUMNS, "version": "test-v1"}, pipe


def _v2_bundle(score: float, cols: list[str] | None = None) -> tuple[dict, FixedScore]:
    pipe = FixedScore(score)
    return {
        "pipeline": pipe,
        "feature_columns": cols or (list(V2_FULL_NUMERIC) + ["tld"]),
        "schema": "v2",
        "version": "test-v2",
        "use_subdomain_cap": False,
    }, pipe


# ------------------------------------------------------------------ &amp; vs bare HTML entity bug

@pytest.mark.parametrize(
    "raw_url,expected_query",
    [
        ("https://example.com/page?id=1&region=2&copy=3", "copy=3&id=1&region=2"),
        ("https://example.com/page?lang=id&sect=5&id=1", "id=1&lang=id&sect=5"),
        ("https://example.com/page?b=2&amp;a=1", "a=1&b=2"),
        ("https://example.com/page?id=1&amp;region=2&amp;copy=3&amp;lang=en&amp;sect=4", "copy=3&id=1&lang=en&region=2&sect=4"),
        ("https://example.com/page?z=1&amp;lang=id&copy=2&sect=3&region=4", "copy=2&lang=id&region=4&sect=3&z=1"),
    ],
)
def test_canonicalize_only_unescapes_amp(raw_url: str, expected_query: str):
    c = canonicalize_url(raw_url)
    assert c is not None
    assert c["query"] == expected_query
    # Ensure none of the semicolon-less entities were mangled into Unicode symbols.
    for bad in ("\u00ae", "\u00a9", "\u00a7", "\u27e8", "\u2329", "\u3008"):
        assert bad not in c["canon"]
        assert bad not in c["url"]


def test_canonicalize_leaves_bare_amp_and_other_entities_untouched():
    c = canonicalize_url("https://example.com/p?x=1&reg=2&reg;=3&amp=4")
    assert c is not None
    assert c["query"] == "amp=4&reg;=3&reg=2&x=1"


# ------------------------------------------------------------------ training == runtime parity

@pytest.mark.parametrize(
    "variants",
    [
        [
            "https://WWW.Example.COM/Path/Sub/?b=2&amp;a=1#frag",
            "http://example.com/path/sub?a=1&b=2",
            "example.com/path/sub/?b=2&a=1",
            "hxxps://www[.]example[.]com/path/sub/?a=1&amp;b=2#top",
        ],
        [
            "https://MyUser.GitHub.io/Login/?z=9&amp;region=id&copy=1",
            "http://myuser.github.io/login?copy=1&region=id&z=9",
            "myuser.github.io/login/?region=id&z=9&copy=1",
        ],
        [
            "https://evil\u200b.example.com\\path\\?id=1&sect=2",
            "http://evil.example.com/path?sect=2&id=1",
        ],
    ],
)
def test_training_and_runtime_canonicalization_identical(variants: list[str]):
    items = [canonicalize_url(v) for v in variants]
    assert all(x is not None for x in items)
    base = items[0]
    base_feats = extract_v2_features(base)
    # Idempotency: re-running canonicalize_url on stored c["url"] (as train does) gives exact same result.
    re_c = canonicalize_url(base["url"])
    assert re_c == base
    assert extract_v2_features(re_c) == base_feats
    for item in items[1:]:
        assert item["canon"] == base["canon"]
        assert item["masked_host"] == base["masked_host"]
        assert item["tld_model"] == base["tld_model"]
        assert extract_v2_features(item) == base_feats


def test_runtime_v2_assess_uses_same_canonical_features():
    captured: list[dict] = []

    class CapturePipe:
        def predict_proba(self, X):
            captured.append(X.iloc[0].to_dict())
            return np.array([[0.9, 0.1]] * len(X))

    cols = list(V2_FULL_NUMERIC) + ["host_for_ngram", "path_for_ngram", "tld"]
    b = {"pipeline": CapturePipe(), "feature_columns": cols, "schema": "v2", "version": "cap-v2", "use_subdomain_cap": False}
    cfg = {"version": "hybrid-v2", "cut_points": {"low": 0.3, "high": 0.7}, "use_subdomain_cap": False}

    raw = "HTTPS://WWW.Example.ORG/Path/?region=2&amp;copy=3&b=1#x"
    assess(raw, bundle=b, config=cfg)
    assert len(captured) == 1

    c_train = canonicalize_url(raw)
    f_train = extract_v2_features(c_train)
    f_train["host_for_ngram"] = c_train["host_for_ngram"]
    f_train["path_for_ngram"] = c_train["path_for_ngram"]
    for col in cols:
        assert captured[0][col] == f_train[col]


# ------------------------------------------------------------------ removed features

@pytest.mark.parametrize(
    "removed",
    ["url_has_port", "url_has_at_in_netloc", "url_has_double_slash_redirect"],
)
def test_removed_features_absent_from_v2(removed: str):
    assert removed not in V2_HOST_NUMERIC
    assert removed not in V2_FULL_NUMERIC
    c = canonicalize_url("http://user@example.com:8080//redir?a=1")
    assert c is not None
    feats = extract_v2_features(c)
    assert removed not in feats


# ------------------------------------------------------------------ IP host skips model score -> base Medium -> High

@pytest.mark.parametrize(
    "ip_url",
    [
        "http://203.0.113.45/login",
        "http://3405803821/account/update",
        "http://[2001:db8::1]/login",
    ],
)
@pytest.mark.parametrize("score", [0.0, 0.5, 0.99])
def test_ip_host_skips_model_uses_medium_base_and_escalates_high(ip_url: str, score: float):
    b1, p1 = _v1_bundle(score)
    a1 = assess(ip_url, bundle=b1)
    assert a1.ml_score is None
    assert p1.called == 0
    assert a1.base_tier == "Medium"
    assert a1.tier == "High"

    b2, p2 = _v2_bundle(score)
    cfg2 = {"version": "hybrid-v2", "cut_points": {"low": 0.3, "high": 0.7}, "use_subdomain_cap": False}
    a2 = assess(ip_url, bundle=b2, config=cfg2)
    assert a2.ml_score is None
    assert p2.called == 0
    assert a2.base_tier == "Medium"
    assert a2.tier == "High"


def test_v2_disables_temporary_subdomain_cap():
    # Use an uncurated subdomain (docs.python.org is now in popular_sites.json base Low).
    b2, p2 = _v2_bundle(0.95)
    cfg2 = {"version": "hybrid-v2", "cut_points": {"low": 0.3, "high": 0.7}, "use_subdomain_cap": False}
    a = assess("https://sub.unknown-demo-site.example/3/", bundle=b2, config=cfg2)
    assert p2.called == 1
    assert a.base_tier == "High"
    assert a.tier == "High"
