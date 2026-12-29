"""Phase 2 v3 dataset builder (uses FULL ALL-phishing-links.lst, NEVER ACTIVE1.txt).

Phishing sources (shuffled COMPLETELY before any capping/sampling; ~50/50 per shape quota):
  1. data/raw/phishing_db/ALL-phishing-links.lst (SHA-256 verified against Phishing-Database/checksums;
     NOTE: contains both active and old/inactive links).
  2. PhiUSIIL TRAIN phishing (split == 'train' only; old test split untouched).

Legit sources:
  1. cc_601_cands (prioritized for Group C)
  2. cc_surt (CC-MAIN-2026-51-cluster.idx matched to CrUX; prioritized for Group C)
  3. crux_global_origin (excludes pages.dev & it.com)
  4. crux_id_origin (ONLY .id Group D domains; NO non-.id, NO Group C)
  5. PhiUSIIL TRAIN legit homepages (<= 5% of legit)

Excluded from BOTH classes during training build only (runtime evaluates them normally):
  IP hosts, translate.goog, cloudfront.net, azureedge.net, azurefd.net,
  blob.core.windows.net, and amazonaws.com load balancer hosts (elb.).

Outputs (git-ignored):
  data/raw/phase2_v3/dataset_v3.csv
  data/raw/phase2_v3/group_c_samples_100.json
  data/raw/phase2_v3/group_d_homepages_100.json
  data/raw/phase2_v3/legit_my_id_50.json
  data/raw/phase2_v3/dropped_spam_30.json
Aggregate stats (no raw URLs):
  reports/phase2_v3_data_summary.json
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_DIR = RAW / "phase2_v3"
SUMMARY_OUT = ROOT / "reports" / "phase2_v3_data_summary.json"
CLUSTER_IDX = RAW / "commoncrawl" / "CC-MAIN-2026-51-cluster.idx"
ALL_PHISH_LST = RAW / "phishing_db" / "ALL-phishing-links.lst"
EXPECTED_ALL_PHISH_SHA256 = "76d2b57f4cf5d136882458a983c3cc01614ab69a91ae896ab9b2a4fe3d7a8ea9"

TARGET_PER_CLASS = 20_000
MAX_PER_SITE = 3
MAX_PER_PLATFORM = 1_500
MAX_PHIUSIIL_LEGIT_SHARE = 0.05  # <= 5% (<= 1,000)
TARGET_GROUP_C_SHARE = 0.20      # target up to 20% public hosting (min 10%)
MAX_HOMEPAGE_SHARE = 0.50        # <= 50% homepages in both classes
MAX_ID_SHARE = 0.15              # cap total .id at 15% (<= 3,000 pairs) so .my.id/.id_other don't dominate global mix
SEED = 42

sys.path.insert(0, str(ROOT))
from src.canonical import canonicalize_url  # noqa: E402
from src.presentation import defang  # noqa: E402

_SPAM_DISTINCT_RE = re.compile(
    r"(togel|gacor|maxwin|sbobet|judol|judionline|bokep|xnxx|porn|hentai|xhamster|xvideos|"
    r"redtube|youporn|spankbang|chaturbate|stripchat|onlyfans|brazzers|pragmaticplay|"
    r"mixparlay|parlay|mahjongways|livecasino|linkalternatif|jackpot|javhd|javxxx|javsubindo|"
    r"jewel4d|casinopearls|kazino|hokiwin|ligaraya|prediksiku|alternatif|livedraw|live-draw|"
    r"ceritadewasa|jurnaldewasa|bokepindo|agenslot|situsjudi|bandarjudi|slotonline|"
    r"idnplay|idnsport|idnpoker|nexusengine|ugslot|pgsoft|habanero|spadegaming|"
    r"rtpslot|polaslot|bocoranrtp|infogacor|situsgacor|linkgacor|slotgacor|"
    r"jpmax|wdcepat|depoawal|totoslot|slotindo|judibola|agencasino|dewaslot)",
    re.IGNORECASE,
)
_SPAM_DELIM_RE = re.compile(
    r"(?:^|[.\-_0-9/])("
    r"slot|slots|toto|bola|bet|bets|poker|casino|roulette|judi|bandar|taruhan|rtp|rtps|"
    r"depo|zeus|mahjong|scatter|pragmatic|seks|xxx|jav|colok|hoki|gacor|dewa|sultan|"
    r"gcr|prediksi|livedraw|cuan|maxwin|qq"
    r")(?:[.\-_0-9/]|$)",
    re.IGNORECASE,
)
_HOST_JUDOL_RE = re.compile(
    r"(?:"
    r"[a-z]{2,}(?:77|88|99|138|168|188|303|333|777|888|999)(?:[.\-_]|$)"
    r"|[a-z0-9]+4d(?:[.\-_]|$)"
    r"|(?:^|[.\-_])(?:hoki|dewa(?!n)|sultan(?!agung|hasanuddin|thaha|syarif|iskandar)|gcr|livedraw|prediksi|rtp|rtps|colok|cuan|gacor|maxwin)(?:[a-z0-9]*)"
    r"|[a-z]{2,}(?:hoki|dewa(?!n)|sultan|livedraw|prediksi|colok|cuan|gacor|maxwin)(?:[a-z0-9]*)"
    r"|(?:^|[.\-_])(?:4d|77|88|99|138|168|188|303|333|777|888|999|amp\d*)(?:[.\-_]|$)"
    r")",
    re.IGNORECASE,
)
_GROUP_C_EXTRA_RE = re.compile(r"(?:^|[.\-_])(?:dewa\d*|raja\d*|boss?\d*|mpo\d+)(?:[.\-_]|$)", re.IGNORECASE)
_SPAM_COMBO_RE = re.compile(
    r"(?:"
    r"(?:toto|togel|result|keluaran|prediksi|data|angka|live)[.\-_]?(?:hk|sgp|sdy|macau|cambodia)"
    r"|toto(?!ro|ri|l[a-z]?$|s?\b|p\b)[a-z0-9]{1,}"
    r"|[a-z0-9]{2,}toto(?![a-z]*tor)"
    r"|(?:mega|super|raja|dewa|bos|hoki|cuan|win|zone|king|vip|situs|agen|resmi|login|online|live|max|depo|jitu|pola|info|warna|kebun|penida|pulau|kobo|4d|77|88|99|138|188|303|777|999)[.\-_]?(?:slot|toto|bet(?!t)|rtp|judi|casino|poker)"
    r"|(?:slot|toto|bet(?!t)|rtp|judi|casino|poker)[.\-_]?(?:win|zone|hoki|cuan|max|gacor|jitu|depo|login|online|live|resmi|vip|king|bos|next|satu|spin|play|4d|77|88|99|138|188|303|777|999)"
    r")",
    re.IGNORECASE,
)
_NON_PAGE_SUFFIXES = (
    "translate.goog",
    "cloudfront.net",
    "azureedge.net",
    "azurefd.net",
    "blob.core.windows.net",
)
_AWS_ELB_RE = re.compile(r"(?:^|\.)elb\.(?:[a-z0-9\-]+\.)?amazonaws\.com$", re.IGNORECASE)

STATIC_EXTS = (
    ".css", ".js", ".mjs", ".map", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".ico", ".woff", ".woff2", ".ttf", ".eot", ".otf", ".mp3", ".mp4", ".webm",
    ".avi", ".mov", ".rss", ".atom", ".xml", ".json", ".txt",
)


def _is_non_page_host(host_nowww: str) -> str | None:
    h = host_nowww.lower()
    for suf in _NON_PAGE_SUFFIXES:
        if h == suf or h.endswith("." + suf):
            return suf
    if _AWS_ELB_RE.search(h):
        return "elb.amazonaws.com"
    return None


def _id_bucket(raw_tld: str) -> str:
    rt = (raw_tld or "").lower()
    if rt == "my.id":
        return "my.id"
    if rt == "web.id":
        return "web.id"
    if rt == "id" or rt.endswith(".id"):
        return "id_other"
    return "other"


def is_gambling_or_adult(text: str, registered_domain: str = "") -> bool:
    if registered_domain.lower() == "superbetter.com":
        return False
    return bool(
        _SPAM_DISTINCT_RE.search(text)
        or _SPAM_DELIM_RE.search(text)
        or _SPAM_COMBO_RE.search(text)
    )


def _is_static_or_robots(path: str) -> bool:
    p = (path or "").lower().rstrip("/")
    if not p:
        return False
    if p.endswith("/robots.txt") or p == "/robots.txt" or ("sitemap" in p and p.endswith(".xml")):
        return True
    return p.endswith(STATIC_EXTS)


def _len_bucket(n: int) -> int:
    if n <= 30:
        return 0
    if n <= 50:
        return 1
    if n <= 80:
        return 2
    if n <= 120:
        return 3
    return 4


def _norm_origin_host(origin: str) -> str:
    try:
        h = (urlsplit(origin).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def _load_crux() -> tuple[dict[str, int], dict[str, int], set[str]]:
    maps = []
    top10k_rds: set[str] = set()
    for name in ("id_202611.csv.gz", "global_202611.csv.gz"):
        m: dict[str, int] = {}
        with gzip.open(RAW / "crux" / name, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                h = _norm_origin_host(row["origin"])
                if not h:
                    continue
                try:
                    rk = int(row.get("rank", "9999999"))
                except ValueError:
                    rk = 9999999
                m[h] = rk
                if rk <= 10_000:
                    c = canonicalize_url(h)
                    if c and c["registered_domain"]:
                        top10k_rds.add(c["registered_domain"])
        maps.append(m)
    return maps[0], maps[1], top10k_rds


def _surt_to_url(surt: str) -> str | None:
    idx = surt.find(")")
    if idx == -1:
        return None
    host_part = surt[:idx]
    rest = surt[idx + 1:]
    if ":" in host_part:
        host_part = host_part.split(":", 1)[0]
    labels = host_part.split(",")
    if len(labels) < 2 or not all(labels):
        return None
    host = ".".join(reversed(labels)).lower()
    if not rest.startswith("/"):
        rest = "/" + rest
    return f"https://{host}{rest}"


def _cap_per_site_and_platform(rows: list[dict], rng: random.Random, max_per_plat: int = MAX_PER_PLATFORM) -> list[dict]:
    pool = list(rows)
    rng.shuffle(pool)
    site_cnt: Counter = Counter()
    plat_cnt: Counter = Counter()
    out = []
    for r in pool:
        if site_cnt[r["group_key"]] >= MAX_PER_SITE:
            continue
        if r["is_c"] and plat_cnt[r["platform"]] >= max_per_plat:
            continue
        site_cnt[r["group_key"]] += 1
        if r["is_c"]:
            plat_cnt[r["platform"]] += 1
        out.append(r)
    return out


def _first_char_table(df: pd.DataFrame) -> dict[str, dict]:
    """First-character distribution of host_nowww for every source."""
    out: dict[str, dict] = {}
    for src, grp in df.groupby("source"):
        fc = grp["host_nowww"].astype(str).str[0].str.lower().value_counts()
        n = int(len(grp))
        top10 = {str(k): {"count": int(v), "pct": round(int(v) / max(n, 1) * 100, 2)} for k, v in fc.head(10).items()}
        out[str(src)] = {
            "n": n,
            "a_pct": round(int(fc.get("a", 0)) / max(n, 1) * 100, 2),
            "digit_pct": round(int(sum(v for k, v in fc.items() if str(k).isdigit())) / max(n, 1) * 100, 2),
            "top_10": top10,
        }
    return out


def _dist_stats(df: pd.DataFrame) -> dict:
    return {
        "n": int(len(df)),
        "homepage_pct": round(float(((df["has_path"] == 0) & (df["has_query"] == 0)).mean() * 100), 2),
        "has_path_pct": round(float(df["has_path"].mean() * 100), 2),
        "has_query_pct": round(float(df["has_query"].mean() * 100), 2),
        "has_subdomain_pct": round(float(df["has_sub"].mean() * 100), 2),
        "group_c_pct": round(float(df["is_c"].mean() * 100), 2),
        "id_tld_pct": round(float(df["is_id_tld"].mean() * 100), 2),
        "my_id_n": int((df["id_bucket"] == "my.id").sum()),
        "web_id_n": int((df["id_bucket"] == "web.id").sum()),
        "id_other_n": int((df["id_bucket"] == "id_other").sum()),
        "login_pct": round(float(df["is_login"].mean() * 100), 2),
        "norm_len_median": round(float(df["norm_len"].median()), 1),
        "norm_len_mean": round(float(df["norm_len"].mean()), 1),
        "norm_len_p25": round(float(df["norm_len"].quantile(0.25)), 1),
        "norm_len_p75": round(float(df["norm_len"].quantile(0.75)), 1),
    }


def _prefix_key(host_nowww: str, n: int) -> str:
    """First n chars of host_nowww with all ASCII digits collapsed to one symbol '#'."""
    s = (host_nowww or "").lower()[:n]
    return "".join("#" if ch.isdigit() else ch for ch in s)


def _shape4_group(r: dict) -> str:
    is_home = (r["has_path"] == 0 and r["has_query"] == 0)
    if r["is_c"]:
        return "c_home" if is_home else "c_path"
    return "d_home" if is_home else "d_path"


def _quota_resample_phishing_all(
    lg_pool: list[dict],
    ph_all_pool: list[dict],
    rng: random.Random,
) -> tuple[list[dict], dict]:
    """Resample phishing_all per 2-char prefix (digits -> '#') matching legit distribution,
    separately for d_home, d_path, c_home, c_path (falling back to 1-char for small groups).
    Does NOT touch PhiUSIIL phishing.
    """
    lg_by_g: dict[str, list[dict]] = defaultdict(list)
    ph_by_g: dict[str, list[dict]] = defaultdict(list)
    for r in lg_pool:
        lg_by_g[_shape4_group(r)].append(r)
    for r in ph_all_pool:
        ph_by_g[_shape4_group(r)].append(r)

    resampled: list[dict] = []
    report: dict[str, dict] = {}
    for gname in ("d_home", "d_path", "c_home", "c_path"):
        l_rows = lg_by_g[gname]
        p_rows = ph_by_g[gname]
        if not l_rows or not p_rows:
            report[gname] = {"mode": "empty", "n_legit": len(l_rows), "n_ph_all_before": len(p_rows), "n_ph_all_after": 0}
            continue
        # Fallback to 1-char prefix when a group is too small for stable 2-char quotas.
        use_1char = (len(l_rows) < 1000 or len(p_rows) < 1000)
        n_chars = 1 if use_1char else 2
        min_lg_support = 5 if use_1char else 20

        lg_cnt: Counter = Counter(_prefix_key(r["host_nowww"], n_chars) for r in l_rows)
        ph_by_k: dict[str, list[dict]] = defaultdict(list)
        for r in p_rows:
            ph_by_k[_prefix_key(r["host_nowww"], n_chars)].append(r)
        for lst in ph_by_k.values():
            rng.shuffle(lst)

        total_lg = len(l_rows)
        probs = {k: v / total_lg for k, v in lg_cnt.items()}
        # Determine largest feasible target N anchored on well-supported keys so 'a'/'b'/'#' cannot dominate.
        ratios = [len(ph_by_k[k]) / probs[k] for k, v in lg_cnt.items() if v >= min_lg_support]
        if ratios:
            n_target = int(min(len(p_rows), max(1, min(ratios))))
            # If the strict bottleneck collapses a group below a usable pool while >=90% of keys have room,
            # use the 5th-percentile bottleneck and record exact shortfall per key.
            if n_target < 500 and len(p_rows) >= 1000:
                n_target = int(min(len(p_rows), max(500, np.quantile(ratios, 0.05))))
        else:
            n_target = len(p_rows)

        # Ensure enough pool to support ~50% of final quotas if possible without breaking ratios.
        # Compute integer quotas and track shortfall strictly per key.
        raw_q = {k: probs[k] * n_target for k in probs}
        quotas = {k: int(round(q)) for k, q in raw_q.items()}
        taken_g: list[dict] = []
        shortfalls: dict[str, int] = {}
        for k, q in quotas.items():
            if q <= 0:
                continue
            avail_k = ph_by_k.get(k, [])
            take = min(len(avail_k), q)
            if take > 0:
                taken_g.extend(avail_k[:take])
            if take < q:
                shortfalls[k] = q - take

        resampled.extend(taken_g)
        top_sf = dict(sorted(shortfalls.items(), key=lambda kv: -kv[1])[:10])
        report[gname] = {
            "mode": f"{n_chars}-char",
            "n_legit": len(l_rows),
            "n_ph_all_before": len(p_rows),
            "n_target": n_target,
            "n_ph_all_after": len(taken_g),
            "total_shortfall": int(sum(shortfalls.values())),
            "shortfall_keys_count": len(shortfalls),
            "top_shortfall_keys": top_sf,
            "n_id_my_after": sum(1 for r in taken_g if r["id_bucket"] == "my.id"),
            "n_id_web_after": sum(1 for r in taken_g if r["id_bucket"] == "web.id"),
            "n_id_other_after": sum(1 for r in taken_g if r["id_bucket"] == "id_other"),
        }
    return resampled, report


def _gate_tests(df: pd.DataFrame) -> dict:
    def eval_subset(sub: pd.DataFrame, prefix_limits: dict[int, float], include_shape: bool) -> dict:
        y = sub["is_phishing"].to_numpy(dtype=int)
        groups = sub["group_key"].to_numpy()
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(cv.split(sub, y, groups))
        scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy", "f1": "f1"}

        work = sub.copy()
        for n in (1, 2, 3):
            work[f"pref_{n}"] = work["host_nowww"].astype(str).str[:n].str.lower()

        def eval_pre(pre: ColumnTransformer, cols: list[str]) -> dict:
            out = {}
            for name, clf in (
                ("logreg", LogisticRegression(max_iter=1000, random_state=SEED)),
                ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=14)),
            ):
                pipe = Pipeline([("pre", pre), ("clf", clf)])
                r = cross_validate(pipe, work[cols], y, cv=folds, scoring=scoring, n_jobs=1)
                out[name] = {
                    k: {"mean": round(float(np.mean(r[f"test_{k}"])), 4), "std": round(float(np.std(r[f"test_{k}"])), 4)}
                    for k in scoring
                }
            return out

        res: dict = {}
        all_ok = True
        if include_shape:
            shape_cols = ["norm_len", "path_depth", "has_path", "has_query", "host_num_subdomains"]
            ext_num_cols = shape_cols + ["is_login", "is_c"]
            ext_cols = ext_num_cols + ["id_bucket"]
            r_sh = eval_pre(ColumnTransformer([("num", StandardScaler(), shape_cols)]), shape_cols)
            r_ex = eval_pre(
                ColumnTransformer([
                    ("num", StandardScaler(), ext_num_cols),
                    ("idb", OneHotEncoder(handle_unknown="ignore"), ["id_bucket"]),
                ]),
                ext_cols,
            )
            ms = max(m["roc_auc"]["mean"] for m in r_sh.values())
            me = max(m["roc_auc"]["mean"] for m in r_ex.values())
            res["shape_only"] = {"max_roc_auc": ms, "limit": 0.70, "pass": ms <= 0.70, "models": r_sh}
            res["shape_login_c_idbucket"] = {"max_roc_auc": me, "limit": 0.72, "pass": me <= 0.72, "models": r_ex}
            all_ok = all_ok and (ms <= 0.70) and (me <= 0.72)

        for n, lim in prefix_limits.items():
            col = f"pref_{n}"
            rp = eval_pre(ColumnTransformer([("pf", OneHotEncoder(handle_unknown="ignore", min_frequency=5), [col])]), [col])
            mp = max(m["roc_auc"]["mean"] for m in rp.values())
            res[f"prefix_{n}_char"] = {"max_roc_auc": mp, "limit": lim, "pass": mp <= lim, "models": rp}
            all_ok = all_ok and (mp <= lim)
        res["all_pass"] = bool(all_ok)
        return res

    full_res = eval_subset(df, {1: 0.58, 2: 0.62, 3: 0.65}, include_shape=True)
    sub_all = df[(df["is_phishing"] == 0) | (df["source"] == "phishing_all")].reset_index(drop=True)
    all_res = eval_subset(sub_all, {1: 0.60, 2: 0.65, 3: 0.70}, include_shape=False)
    return {
        "full_dataset": full_res,
        "legit_vs_phishing_all": all_res,
        "all_gates_pass": bool(full_res["all_pass"] and all_res["all_pass"]),
    }


def main() -> None:
    rng = random.Random(SEED)
    sha = hashlib.sha256(ALL_PHISH_LST.read_bytes()).hexdigest()
    assert sha == EXPECTED_ALL_PHISH_SHA256, f"ALL-phishing-links.lst SHA-256 mismatch: {sha}"

    stats_before: Counter = Counter()
    dropped_ip: Counter = Counter()
    dropped_non_page: Counter = Counter()
    dropped_non_page_by_host: Counter = Counter()
    dropped_group_ab: Counter = Counter()
    dropped_static: Counter = Counter()
    dropped_spam: list[str] = []
    dropped_id_non_id = 0
    dropped_id_c_banned = 0
    dropped_global_pages_it = 0
    dropped_overlap_regular = 0
    dropped_overlap_top10k = 0
    rescued_top10k_rds: set[str] = set()

    print("1) Loading CrUX lists...", flush=True)
    crux_id, crux_global, top10k_rds = _load_crux()
    print(f"   CrUX id={len(crux_id):,}, global={len(crux_global):,}, top10k_rds={len(top10k_rds):,}", flush=True)

    # --- Phishing sources (A3: shuffle ENTIRE ALL-phishing-links.lst before ANY capping!)
    print("2) Loading & shuffling FULL ALL-phishing-links.lst + PhiUSIIL TRAIN phishing...", flush=True)
    all_ph_lines = [l.strip() for l in open(ALL_PHISH_LST, encoding="utf-8", errors="replace") if l.strip()]
    rng.shuffle(all_ph_lines)
    phi_ph_lines = pd.read_csv(ROOT / "data" / "processed" / "urls_clean.csv").query("split=='train' and is_phishing==1")["url"].tolist()
    rng.shuffle(phi_ph_lines)

    stats_before["phishing_all"] = len(all_ph_lines)
    stats_before["phiusiil_train_phish"] = len(phi_ph_lines)

    # Build full exclusion sets from ALL phishing URLs (no subsampling for overlap check!).
    seen_ph: set[str] = set()
    ph_rds: set[str] = set()
    ph_c_hosts: set[str] = set()
    ph_top_sub_hosts: set[str] = set()
    ph_all_dedup: list[dict] = []
    ph_phi_dedup: list[dict] = []

    # Mix raw lists cleanly before dedupe so overlapping URLs don't favor one source.
    combined_ph = [("phishing_all", u) for u in all_ph_lines] + [("phiusiil_train_phish", u) for u in phi_ph_lines]
    rng.shuffle(combined_ph)
    for src_name, u in combined_ph:
        c = canonicalize_url(u)
        if not c:
            continue
        if c["is_ip"]:
            dropped_ip[src_name] += 1
            continue
        np_tag = _is_non_page_host(c["host_nowww"])
        if np_tag:
            dropped_non_page[src_name] += 1
            dropped_non_page_by_host[f"phish:{np_tag}"] += 1
            continue
        if c["group"] in ("A", "B"):
            dropped_group_ab[src_name] += 1
            continue
        if _is_static_or_robots(c["path"]):
            dropped_static[src_name] += 1
            continue
        if c["canon"] in seen_ph:
            continue
        seen_ph.add(c["canon"])
        if c["is_c"]:
            ph_c_hosts.add(c["host_nowww"])
        elif c["registered_domain"]:
            ph_rds.add(c["registered_domain"])
            if c["registered_domain"] in top10k_rds and c["has_sub"]:
                ph_top_sub_hosts.add(c["host_nowww"])
        c.update(source=src_name, is_phishing=1, id_bucket=_id_bucket(c["raw_tld"]))
        if src_name == "phishing_all":
            ph_all_dedup.append(c)
        else:
            ph_phi_dedup.append(c)

    print(
        f"   Phishing deduped: all={len(ph_all_dedup):,} (my.id={sum(r['id_bucket']=='my.id' for r in ph_all_dedup):,}, "
        f"web.id={sum(r['id_bucket']=='web.id' for r in ph_all_dedup):,}, id_other={sum(r['id_bucket']=='id_other' for r in ph_all_dedup):,}, "
        f"c={sum(r['is_c'] for r in ph_all_dedup):,}); "
        f"phi={len(ph_phi_dedup):,} (my.id={sum(r['id_bucket']=='my.id' for r in ph_phi_dedup):,}, "
        f"web.id={sum(r['id_bucket']=='web.id' for r in ph_phi_dedup):,}, id_other={sum(r['id_bucket']=='id_other' for r in ph_phi_dedup):,}, "
        f"c={sum(r['is_c'] for r in ph_phi_dedup):,})",
        flush=True,
    )

    def should_drop_overlap(r: dict) -> bool:
        nonlocal dropped_overlap_regular, dropped_overlap_top10k
        if r["is_c"]:
            if r["host_nowww"] in ph_c_hosts:
                dropped_overlap_regular += 1
                return True
            return False
        rd = r["registered_domain"]
        if rd in ph_rds:
            if rd in top10k_rds:
                if r["canon"] in seen_ph or (r["has_sub"] and r["host_nowww"] in ph_top_sub_hosts):
                    dropped_overlap_top10k += 1
                    return True
                rescued_top10k_rds.add(rd)
                return False
            dropped_overlap_regular += 1
            return True
        return False

    seen_lg: set[str] = set()
    lg_all_raw: list[dict] = []

    def add_legit(raw_u: str, src_name: str, from_crux_id_only: bool = False) -> None:
        nonlocal dropped_id_c_banned, dropped_id_non_id, dropped_global_pages_it
        c = canonicalize_url(raw_u)
        if not c:
            return
        if c["is_ip"]:
            dropped_ip[src_name] += 1
            return
        np_tag = _is_non_page_host(c["host_nowww"])
        if np_tag:
            dropped_non_page[src_name] += 1
            dropped_non_page_by_host[f"legit:{np_tag}"] += 1
            return
        if c["group"] in ("A", "B"):
            dropped_group_ab[src_name] += 1
            return
        if _is_static_or_robots(c["path"]):
            dropped_static[src_name] += 1
            return
        h = c["host_nowww"]
        is_pages_or_it = (h.endswith(".pages.dev") or h == "pages.dev" or h.endswith(".it.com") or h == "it.com")
        if src_name == "crux_id_origin":
            if c["is_c"]:
                dropped_id_c_banned += 1
                return
            if not c["is_id_tld"]:
                dropped_id_non_id += 1
                return
        if src_name == "crux_global_origin" and is_pages_or_it:
            dropped_global_pages_it += 1
            return
        if (from_crux_id_only or h in crux_id) and is_pages_or_it:
            dropped_id_c_banned += 1
            return
        if (
            is_gambling_or_adult(c["canon"], c["registered_domain"])
            or _HOST_JUDOL_RE.search(h)
            or (c["is_c"] and _GROUP_C_EXTRA_RE.search(h))
        ):
            dropped_spam.append(c["url"])
            return
        if c["canon"] in seen_lg or c["canon"] in seen_ph:
            return
        if should_drop_overlap(c):
            return
        seen_lg.add(c["canon"])
        c.update(source=src_name, is_phishing=0, id_bucket=_id_bucket(c["raw_tld"]))
        lg_all_raw.append(c)

    print("3) Adding previous 601-block CC candidates...", flush=True)
    with gzip.open(RAW / "commoncrawl" / "cc_candidates.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            stats_before["cc_601_cands"] += 1
            add_legit(
                item["url"], "cc_601_cands",
                from_crux_id_only=bool(item.get("in_crux_id") and not item.get("in_crux_global")),
            )

    print("4) Scanning cluster.idx SURT keys against CrUX...", flush=True)
    with open(CLUSTER_IDX, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stats_before["cc_surt_lines"] += 1
            surt = line.split(" ", 1)[0]
            u = _surt_to_url(surt)
            if not u:
                continue
            try:
                h = (urlsplit(u).hostname or "").rstrip(".").lower()
            except ValueError:
                continue
            hb = h[4:] if h.startswith("www.") else h
            in_id = hb in crux_id
            in_gl = hb in crux_global
            if not (in_id or in_gl):
                continue
            stats_before["cc_surt_crux_match"] += 1
            add_legit(u, "cc_surt", from_crux_id_only=(in_id and not in_gl))

    print("5) Adding CrUX global origins...", flush=True)
    for h in sorted(crux_global):
        stats_before["crux_global_origin"] += 1
        add_legit(f"https://{h}/", "crux_global_origin", from_crux_id_only=False)

    print("6) Adding CrUX ID origins (.id Group D only)...", flush=True)
    for h in sorted(crux_id):
        if h in crux_global:
            continue
        stats_before["crux_id_origin"] += 1
        add_legit(f"https://{h}/", "crux_id_origin", from_crux_id_only=True)

    phi_lg = pd.read_csv(ROOT / "data" / "processed" / "urls_clean.csv").query("split=='train' and is_phishing==0")["url"].tolist()
    stats_before["phiusiil_train_legit"] = len(phi_lg)
    rng.shuffle(phi_lg)
    for u in phi_lg[:20_000]:
        add_legit(u, "phiusiil_train_legit", from_crux_id_only=False)

    # Site/platform caps separately per phishing source AND legit pools (keeping PhiUSIIL legit <= 5%)
    lg_non_phi = [r for r in lg_all_raw if r["source"] != "phiusiil_train_legit"]
    lg_phi = [r for r in lg_all_raw if r["source"] == "phiusiil_train_legit"]
    lg_pool = _cap_per_site_and_platform(lg_non_phi, rng) + _cap_per_site_and_platform(lg_phi, rng)[: int(TARGET_PER_CLASS * MAX_PHIUSIIL_LEGIT_SHARE)]
    # Cap each phishing source cleanly (shared site/platform caps applied across combined shuffled phishing)
    ph_all_cap = _cap_per_site_and_platform(ph_all_dedup, rng, max_per_plat=MAX_PER_PLATFORM)
    ph_phi_cap = _cap_per_site_and_platform(ph_phi_dedup, rng, max_per_plat=MAX_PER_PLATFORM)

    # Wait: ensure combined MAX_PER_SITE=3 across the two phishing sources as well!
    site_cnt: Counter = Counter()
    ph_all_final_pool, ph_phi_final_pool = [], []
    mix_pools = [("a", r) for r in ph_all_cap] + [("p", r) for r in ph_phi_cap]
    rng.shuffle(mix_pools)
    for tag, r in mix_pools:
        if site_cnt[r["group_key"]] >= MAX_PER_SITE:
            continue
        site_cnt[r["group_key"]] += 1
        if tag == "a":
            ph_all_final_pool.append(r)
        else:
            ph_phi_final_pool.append(r)

    # Apply 2-char prefix quota (digits -> '#') to phishing_all ONLY (never PhiUSIIL), separately for d_home/d_path/c_home/c_path.
    print("7) Quota-resampling phishing_all by 2-char prefix to match legit distribution...", flush=True)
    ph_all_quota_pool, quota_report = _quota_resample_phishing_all(lg_pool, ph_all_final_pool, rng)
    print(json.dumps(quota_report, indent=2), flush=True)

    print(
        f"Pools after prefix quota: legit={len(lg_pool):,} (c={sum(r['is_c'] for r in lg_pool):,}, "
        f"my.id={sum(r['id_bucket']=='my.id' for r in lg_pool):,}, web.id={sum(r['id_bucket']=='web.id' for r in lg_pool):,}, "
        f"id_other={sum(r['id_bucket']=='id_other' for r in lg_pool):,}); "
        f"ph_all={len(ph_all_quota_pool):,} (c={sum(r['is_c'] for r in ph_all_quota_pool):,}, "
        f"my.id={sum(r['id_bucket']=='my.id' for r in ph_all_quota_pool):,}); "
        f"ph_phi={len(ph_phi_final_pool):,} (c={sum(r['is_c'] for r in ph_phi_final_pool):,}, "
        f"my.id={sum(r['id_bucket']=='my.id' for r in ph_phi_final_pool):,})",
        flush=True,
    )

    # --- 7. Balanced stratum matching (with id_bucket split: other, my.id, web.id, id_other)
    def stratum(r: dict) -> tuple:
        return (
            r["has_path"],
            min(r["path_depth"], 4),
            r["has_query"],
            r["has_sub"],
            _len_bucket(r["norm_len"]),
            r["is_c"],
            r["is_login"],
            r["id_bucket"],
        )

    def is_homepage_stratum(st: tuple) -> bool:
        return st[0] == 0 and st[2] == 0

    lg_by_s: dict[tuple, list[dict]] = defaultdict(list)
    pha_by_s: dict[tuple, list[dict]] = defaultdict(list)
    php_by_s: dict[tuple, list[dict]] = defaultdict(list)
    for r in lg_pool:
        lg_by_s[stratum(r)].append(r)
    for r in ph_all_quota_pool:
        pha_by_s[stratum(r)].append(r)
    for r in ph_phi_final_pool:
        php_by_s[stratum(r)].append(r)

    common_strata = sorted(set(lg_by_s) & (set(pha_by_s) | set(php_by_s)))
    avail = {st: min(len(lg_by_s[st]), len(pha_by_s[st]) + len(php_by_s[st])) for st in common_strata}

    id_non_home = [st for st in common_strata if st[7] != "other" and not is_homepage_stratum(st)]
    c_non_home = [st for st in common_strata if st[7] == "other" and st[5] == 1 and not is_homepage_stratum(st)]
    d_non_home = [st for st in common_strata if st[7] == "other" and st[5] == 0 and not is_homepage_stratum(st)]

    id_home = [st for st in common_strata if st[7] != "other" and is_homepage_stratum(st)]
    c_home = [st for st in common_strata if st[7] == "other" and st[5] == 1 and is_homepage_stratum(st)]
    d_home = [st for st in common_strata if st[7] == "other" and st[5] == 0 and is_homepage_stratum(st)]

    def alloc(strata: list[tuple], budget: int) -> dict[tuple, int]:
        if budget <= 0 or not strata:
            return {}
        total = sum(avail[st] for st in strata)
        if total <= budget:
            return {st: avail[st] for st in strata}
        scale = budget / total
        out = {st: int(avail[st] * scale) for st in strata}
        rem = budget - sum(out.values())
        for st in sorted(strata, key=lambda s: -(avail[s] - out[s])):
            if rem <= 0:
                break
            if out[st] < avail[st]:
                out[st] += 1
                rem -= 1
        return out

    alloc_map: dict[tuple, int] = {}
    nh_target = int(TARGET_PER_CLASS * (1.0 - MAX_HOMEPAGE_SHARE))  # 10,000 non-homepages
    max_c_budget = int(TARGET_PER_CLASS * TARGET_GROUP_C_SHARE)     # 4,000 Group C (20%)
    max_id_nh = int(nh_target * MAX_ID_SHARE)                       # up to 1,500 .id non-home
    max_id_hp = int((TARGET_PER_CLASS - nh_target) * MAX_ID_SHARE)  # up to 1,500 .id home

    # Step 1: non-homepage strata (10,000)
    alloc_map.update(alloc(id_non_home, max_id_nh))
    used_c = sum(v for st, v in alloc_map.items() if st[5] == 1)
    alloc_map.update(alloc(c_non_home, min(max(0, nh_target - sum(alloc_map.values())), max(0, max_c_budget - used_c))))
    used_nh = sum(alloc_map.values())
    alloc_map.update(alloc(d_non_home, max(0, nh_target - used_nh)))
    used_nh = sum(alloc_map.values())

    # Step 2: homepage strata (<= 10,000 and <= used_nh => homepage <= 50%)
    hp_budget = min(used_nh, max(0, TARGET_PER_CLASS - used_nh))
    alloc_map.update(alloc(id_home, min(hp_budget, max_id_hp)))
    used_hp = sum(v for st, v in alloc_map.items() if is_homepage_stratum(st))
    est_total = used_nh + min(hp_budget, sum(avail[st] for st in id_home + c_home + d_home))
    c_cap_total = int(est_total * TARGET_GROUP_C_SHARE)
    used_c = sum(v for st, v in alloc_map.items() if st[5] == 1)
    alloc_map.update(alloc(c_home, min(max(0, hp_budget - used_hp), max(0, c_cap_total - used_c))))
    used_hp = sum(v for st, v in alloc_map.items() if is_homepage_stratum(st))
    alloc_map.update(alloc(d_home, max(0, hp_budget - used_hp)))

    # Pick legit (prioritizing cc_601_cands/cc_surt for Group C) and phishing (~50/50 ALL vs PhiUSIIL per stratum!).
    final_lg, final_ph = [], []
    flip = 0
    for st, k in sorted(alloc_map.items()):
        if k <= 0:
            continue
        l_items = list(lg_by_s[st])
        pa_items = list(pha_by_s[st])
        pp_items = list(php_by_s[st])
        rng.shuffle(l_items)
        rng.shuffle(pa_items)
        rng.shuffle(pp_items)
        if st[5] == 1:
            l_items.sort(key=lambda r: 0 if r["source"] in ("cc_601_cands", "cc_surt") else 1)

        half_a = (k + flip) // 2
        flip = 1 - flip if (k % 2 == 1) else flip
        take_a = min(len(pa_items), half_a)
        take_p = min(len(pp_items), k - take_a)
        if take_a + take_p < k:
            extra_a = min(len(pa_items) - take_a, k - take_a - take_p)
            take_a += extra_a
            extra_p = min(len(pp_items) - take_p, k - take_a - take_p)
            take_p += extra_p
        assert take_a + take_p == k
        final_lg.extend(l_items[:k])
        final_ph.extend(pa_items[:take_a] + pp_items[:take_p])

    df = pd.DataFrame(final_lg + final_ph)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, te_idx = next(sgkf.split(df, df["is_phishing"], groups=df["group_key"]))
    df["split"] = "train"
    df.loc[te_idx, "split"] = "test"
    assert not (set(df.loc[df["split"] == "train", "group_key"]) & set(df.loc[df["split"] == "test", "group_key"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "dataset_v3.csv", index=False)

    df_lg = df[df["is_phishing"] == 0]
    df_ph = df[df["is_phishing"] == 1]

    # Save audit samples (defanged, git-ignored)
    gc_pool = df_lg[df_lg["is_c"] == 1]
    gd_hp_pool = df_lg[(df_lg["is_c"] == 0) & (df_lg["has_path"] == 0) & (df_lg["has_query"] == 0)]
    my_id_pool = df_lg[df_lg["id_bucket"] == "my.id"]
    for fname, pool, k in (
        ("group_c_samples_100.json", gc_pool, 100),
        ("group_d_homepages_100.json", gd_hp_pool, 100),
        ("legit_my_id_50.json", my_id_pool, 50),
    ):
        smp = [defang(u) for u in pool.sample(n=min(k, len(pool)), random_state=SEED)["url"].tolist()]
        (OUT_DIR / fname).write_text(json.dumps(smp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rng.shuffle(dropped_spam)
    (OUT_DIR / "dropped_spam_30.json").write_text(
        json.dumps({"total_dropped": len(dropped_spam), "sample_30": [defang(u) for u in dropped_spam[:30]]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("8) Running Gate D + first-char shortcut tests...", flush=True)
    gates = _gate_tests(df)

    ph_home = df_ph[(df_ph["has_path"] == 0) & (df_ph["has_query"] == 0)]
    ph_non_home = df_ph[~((df_ph["has_path"] == 0) & (df_ph["has_query"] == 0))]

    summary = {
        "all_phishing_links_sha256": sha,
        "all_phishing_links_note": (
            "Full ALL-phishing-links.lst (shuffled before capping; resampled per 2-char prefix matching legit); "
            "contains both active and old/inactive links, and is an alphabetically/scheme-truncated concatenation "
            "(https dominated by digits/a/b; http drops steeply after 'r')."
        ),
        "phishing_all_prefix_quota_report": quota_report,
        "counts_before_cleaning": dict(stats_before),
        "dropped_ip_hosts": dict(dropped_ip),
        "dropped_ip_hosts_total": int(sum(dropped_ip.values())),
        "dropped_non_page_hosts": dict(dropped_non_page),
        "dropped_non_page_by_host": dict(dropped_non_page_by_host),
        "dropped_group_ab": dict(dropped_group_ab),
        "dropped_static_or_robots": dict(dropped_static),
        "dropped_crux_id_non_id": dropped_id_non_id,
        "dropped_crux_id_group_c_or_pages_it": dropped_id_c_banned,
        "dropped_crux_global_pages_dev_or_it_com": dropped_global_pages_it,
        "dropped_legit_gambling_adult_spam": len(dropped_spam),
        "legit_overlap_dropped_regular": dropped_overlap_regular,
        "legit_overlap_dropped_top10k": dropped_overlap_top10k,
        "crux_top10k_domains_rescued": len(rescued_top10k_rds),
        "counts_final_by_source": {k: int(v) for k, v in df["source"].value_counts().items()},
        "phishing_source_split_by_shape": {
            "homepage": {k: int(v) for k, v in ph_home["source"].value_counts().items()},
            "non_homepage_path_or_query": {k: int(v) for k, v in ph_non_home["source"].value_counts().items()},
        },
        "shape_distribution": {"legit": _dist_stats(df_lg), "phishing": _dist_stats(df_ph)},
        "group_c_sources_legit": {k: int(v) for k, v in gc_pool["source"].value_counts().items()},
        "group_d_home_sources_legit": {k: int(v) for k, v in gd_hp_pool["source"].value_counts().items()},
        "id_bucket_breakdown": {
            "legit": {k: int(v) for k, v in df_lg["id_bucket"].value_counts().items()},
            "phishing": {k: int(v) for k, v in df_ph["id_bucket"].value_counts().items()},
        },
        "first_char_distribution_by_source": _first_char_table(df),
        "split_counts": {
            "train": int((df["split"] == "train").sum()),
            "test": int((df["split"] == "test").sum()),
            "shared_groups": 0,
        },
        "gate_tests": gates,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
