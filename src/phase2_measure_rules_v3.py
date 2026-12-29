"""Section D: Measure rule impact on unseen samples (no registered_domain overlap with dataset_v3)
AND verify Section A5 reference metrics on v3 test split (model only, combined thresholds).
"""
from __future__ import annotations

import csv
import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.canonical import canonicalize_url, extract_v2_features, threshold_group  # noqa: E402
from src.features import url_parts  # noqa: E402
from src.hybrid import assess, base_tier, load_config, load_verified_model  # noqa: E402
from src.presentation import defang  # noqa: E402
from src.phase2_build_v3 import _HOST_JUDOL_RE, _is_static_or_robots, _surt_to_url, is_gambling_or_adult  # noqa: E402
from src.rules import evaluate_rules  # noqa: E402

SEED = 42
OUT_JSON = ROOT / "reports" / "phase2_v3_rule_impact.json"


def _norm_host(origin: str) -> str:
    try:
        h = (urlsplit(origin).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def _tier_counts(tiers: list[str]) -> dict:
    n = max(len(tiers), 1)
    c = Counter(tiers)
    return {
        "n": len(tiers),
        "Low": c["Low"], "Medium": c["Medium"], "High": c["High"], "Unknown": c["Unknown"],
        "Low_pct": round(c["Low"] / n * 100, 2),
        "Medium_pct": round(c["Medium"] / n * 100, 2),
        "High_pct": round(c["High"] / n * 100, 2),
        "M_or_H_pct": round((c["Medium"] + c["High"]) / n * 100, 2),
    }


def _eval_sample(urls: list[str], bundle: dict, cfg: dict) -> dict:
    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    cp_map = cfg["cut_points_by_group"]

    model_tiers: list[str] = []
    hybrid_tiers: list[str] = []
    rule_cnt: Counter = Counter()
    host_lure_hits: list[str] = []
    n_ip = 0

    for u in urls:
        c = canonicalize_url(u)
        if c is None:
            model_tiers.append("Unknown")
            hybrid_tiers.append("Unknown")
            continue
        if c["is_ip"]:
            n_ip += 1
            model_tiers.append("IP_SKIPPED")
        else:
            vf = extract_v2_features(c)
            vf["host_for_ngram"] = c["host_for_ngram"]
            vf["path_for_ngram"] = c["path_for_ngram"]
            X = pd.DataFrame([vf])[cols]
            if "tld" in X.columns:
                X["tld"] = X["tld"].astype(str)
            sc = float(pipe.predict_proba(X)[0, 1])
            gp = cp_map[threshold_group(c)]
            model_tiers.append(base_tier(sc, gp["low"], gp["high"]))

        a = assess(u, bundle=bundle, config=cfg)
        hybrid_tiers.append(a.tier)
        for h in a.rule_hits:
            rule_cnt[h.name] += 1
            if h.name == "host_lure_no_brand":
                host_lure_hits.append(defang(u))

    return {
        "n_ip_hosts": n_ip,
        "model_only": _tier_counts([t for t in model_tiers if t != "IP_SKIPPED"]),
        "hybrid_after_rules": _tier_counts(hybrid_tiers),
        "rule_hits_top15": dict(rule_cnt.most_common(15)),
        "host_lure_no_brand_hits": len(host_lure_hits),
        "host_lure_no_brand_pct": round(len(host_lure_hits) / max(len(urls), 1) * 100, 3),
        "host_lure_examples": host_lure_hits[:20],
    }


def _verify_a5(bundle: dict, cfg: dict) -> dict:
    df_te = pd.read_csv(ROOT / "data" / "raw" / "phase2_v3" / "dataset_v3.csv", keep_default_na=False)
    df_te = df_te[df_te["split"] == "test"].reset_index(drop=True)
    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    cp_map = cfg["cut_points_by_group"]
    rows = []
    tgs = []
    for u in df_te["url"]:
        c = canonicalize_url(u)
        vf = extract_v2_features(c)
        vf["host_for_ngram"] = c["host_for_ngram"]
        vf["path_for_ngram"] = c["path_for_ngram"]
        rows.append(vf)
        tgs.append(threshold_group(c))
    X = pd.DataFrame(rows)[cols]
    X["tld"] = X["tld"].astype(str)
    scores = pipe.predict_proba(X)[:, 1]
    y = df_te["is_phishing"].astype(int).to_numpy()
    tiers = np.array([base_tier(float(s), cp_map[g]["low"], cp_map[g]["high"]) for s, g in zip(scores, tgs)])
    return {
        "legit": _tier_counts(tiers[y == 0].tolist()),
        "phishing": _tier_counts(tiers[y == 1].tolist()),
    }


def main() -> None:
    rng = random.Random(SEED)
    cfg = load_config()
    bundle = load_verified_model(ROOT / cfg["model_path"], expected_sha256=cfg["model_sha256"])

    v3_df = pd.read_csv(ROOT / "data" / "raw" / "phase2_v3" / "dataset_v3.csv", usecols=["registered_domain"])
    v3_rds = set(v3_df["registered_domain"].dropna().astype(str).str.lower())
    print(f"v3 registered domains excluded: {len(v3_rds):,}", flush=True)

    # A5 reference verification
    print("0) Verifying A5 reference on v3 test split (model only)...", flush=True)
    a5 = _verify_a5(bundle, cfg)

    # Load CrUX ID top-10k (after spam filter)
    id_top10k: dict[str, int] = {}
    id_top10k_all_clean: list[str] = []
    id_top10k_unseen: list[str] = []
    with gzip.open(ROOT / "data" / "raw" / "crux" / "id_202611.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rk = int(r["rank"])
            if rk > 10_000:
                continue
            h = _norm_host(r["origin"])
            if not h:
                continue
            id_top10k[h] = rk
            p = url_parts(h)
            if p.parse_error or p.is_ip:
                continue
            if is_gambling_or_adult(h, p.registered_domain) or _HOST_JUDOL_RE.search(h):
                continue
            id_top10k_all_clean.append(f"https://{h}/")
            if p.registered_domain.lower() not in v3_rds:
                id_top10k_unseen.append(f"https://{h}/")

    # Full CrUX ID top-10k host_lure_no_brand rate (after gambling/adult filter)
    full_lure_hits = []
    for u in id_top10k_all_clean:
        rep = evaluate_rules(u)
        if any(h.name == "host_lure_no_brand" for h in rep.hits):
            full_lure_hits.append(defang(u))

    # Sample 1: 2,000 unseen CrUX Indonesia top-10k homepages
    rng.shuffle(id_top10k_unseen)
    s1_urls = id_top10k_unseen[:2000]

    # Sample 2: 1,000 unseen path-bearing URLs from popular Indonesian sites (CC cluster.idx matched to CrUX ID <= 50k, non-spam)
    # Also record CrUX ID rank so we pick truly popular Indonesian sites first.
    id_50k: dict[str, int] = {}
    with gzip.open(ROOT / "data" / "raw" / "crux" / "id_202611.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rk = int(r["rank"])
            if rk <= 50_000:
                h = _norm_host(r["origin"])
                if h:
                    id_50k[h] = rk

    s2_cands: list[tuple[int, str]] = []
    seen_s2: set[str] = set()
    with open(ROOT / "data" / "raw" / "commoncrawl" / "CC-MAIN-2026-51-cluster.idx", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            u = _surt_to_url(line.split(" ", 1)[0])
            if not u:
                continue
            try:
                sp = urlsplit(u)
                h = (sp.hostname or "").rstrip(".").lower()
            except ValueError:
                continue
            hb = h[4:] if h.startswith("www.") else h
            if hb not in id_50k:
                continue
            if not sp.path or sp.path == "/" or _is_static_or_robots(sp.path):
                continue
            p = url_parts(u)
            if p.parse_error or p.is_ip or not p.registered_domain:
                continue
            if p.registered_domain.lower() in v3_rds:
                continue
            if is_gambling_or_adult(u, p.registered_domain) or _HOST_JUDOL_RE.search(hb):
                continue
            if u in seen_s2:
                continue
            seen_s2.add(u)
            s2_cands.append((id_50k[hb], u))
    s2_cands.sort(key=lambda x: x[0])
    # Cap per domain (max 3) to cover diverse popular Indonesian sites
    s2_urls = []
    d_cnt: Counter = Counter()
    for _, u in s2_cands:
        rd = url_parts(u).registered_domain.lower()
        if d_cnt[rd] >= 3:
            continue
        d_cnt[rd] += 1
        s2_urls.append(u)
        if len(s2_urls) >= 1000:
            break

    # Sample 3: 2,000 random unseen phishing URLs from ALL-phishing-links.lst
    all_lines = [l.strip() for l in open(ROOT / "data" / "raw" / "phishing_db" / "ALL-phishing-links.lst", encoding="utf-8", errors="replace") if l.strip()]
    rng.shuffle(all_lines)
    s3_urls = []
    for u in all_lines:
        p = url_parts(u)
        if p.parse_error:
            continue
        if p.registered_domain and p.registered_domain.lower() in v3_rds:
            continue
        s3_urls.append(u)
        if len(s3_urls) >= 2000:
            break

    print(f"1) Evaluating sample 1 (CrUX ID <=10k unseen homepages): {len(s1_urls)}...", flush=True)
    r1 = _eval_sample(s1_urls, bundle, cfg)
    print(f"2) Evaluating sample 2 (Popular ID path URLs unseen): {len(s2_urls)}...", flush=True)
    r2 = _eval_sample(s2_urls, bundle, cfg)
    print(f"3) Evaluating sample 3 (ALL-phishing-links unseen): {len(s3_urls)}...", flush=True)
    r3 = _eval_sample(s3_urls, bundle, cfg)

    report = {
        "seed": SEED,
        "config_version": cfg["version"],
        "model_version": bundle["version"],
        "a5_v3_test_model_only": a5,
        "crux_id_top10k_all_clean_host_lure": {
            "n_clean_hosts": len(id_top10k_all_clean),
            "hits": len(full_lure_hits),
            "hit_pct": round(len(full_lure_hits) / max(len(id_top10k_all_clean), 1) * 100, 3),
            "within_0_3_pct_limit": (len(full_lure_hits) / max(len(id_top10k_all_clean), 1) * 100) <= 0.3,
            "examples": full_lure_hits[:25],
        },
        "sample_1_crux_id_top10k_homepages_unseen": r1,
        "sample_2_popular_id_path_urls_unseen": r2,
        "sample_3_all_phishing_unseen": r3,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
