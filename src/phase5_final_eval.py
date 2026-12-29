"""Langkah 2 Fase 5: Evaluasi akhir SATU KALI pada Wikipedia Indonesia externallinks (5.000 URL).

- Tidak pernah membuka atau me-resolve URL apa pun.
- Mengecualikan seluruh registered_domain yang ada di dataset_v3.csv (train + test).
- Maksimal 1 URL per registered_domain, seed tetap.
- Menulis rencana pengujian + hash SHA-256 terlebih dahulu, lalu mengunci dengan
  reports/.phase5_final_eval_done agar hanya berjalan SATU KALI.
- Feed komunitas OpenPhish TIDAK dijalankan karena ketentuan OpenPhish melarang penggunaan
  untuk pengembangan produk/perlindungan pengguna komersial (dilaporkan apa adanya).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.canonical import canonicalize_url, extract_v2_features, threshold_group  # noqa: E402
from src.features import url_parts  # noqa: E402
from src.hybrid import assess, base_tier, load_config, load_verified_model  # noqa: E402
from src.presentation import defang  # noqa: E402

SEED = 20261229
SAMPLE_SIZE = 5000
DUMP_PATH = ROOT / "data" / "raw" / "idwiki" / "idwiki-latest-externallinks.sql.gz"
V3_CSV = ROOT / "data" / "raw" / "phase2_v3" / "dataset_v3.csv"
PLAN_PATH = ROOT / "reports" / "phase5_final_eval_plan.json"
OUT_PATH = ROOT / "reports" / "phase5_final_eval_report.json"
LOCK_PATH = ROOT / "reports" / ".phase5_final_eval_done"

_COL_RE = re.compile(r"^\s*`([^`]+)`\s+", re.MULTILINE)
_VALUES_MARKER = "VALUES "


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def summarize_tiers(tiers: list[str]) -> dict:
    n = len(tiers)
    c = Counter(tiers)
    out = {"n": n}
    for t in ("Low", "Medium", "High", "Unknown"):
        k = c[t]
        out[t] = {
            "count": k,
            "pct": round(k / max(n, 1) * 100.0, 2),
            "ci95_pct": wilson_ci_95(k, n),
        }
    return out


def _unescape_sql(s: str) -> str:
    out = []
    i = 0
    ln = len(s)
    while i < ln:
        ch = s[i]
        if ch == "\\" and i + 1 < ln:
            nxt = s[i + 1]
            out.append({"n": "\n", "r": "\r", "t": "\t", "'": "'", '"': '"', "\\": "\\"}.get(nxt, nxt))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _iter_sql_rows(values_str: str):
    """Parse MySQL INSERT VALUES (...),(...); tuples linearly."""
    i = 0
    n = len(values_str)
    while i < n:
        while i < n and values_str[i] != "(":
            i += 1
        if i >= n:
            break
        i += 1  # skip '('
        fields = []
        while i < n:
            while i < n and values_str[i] in " \t":
                i += 1
            if i >= n:
                break
            if values_str[i] == "'":
                i += 1
                buf_start = i
                escaped = False
                while i < n:
                    c = values_str[i]
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == "'":
                        break
                    i += 1
                raw = values_str[buf_start:i]
                fields.append(_unescape_sql(raw) if "\\" in raw else raw)
                i += 1  # skip closing '\''
            else:
                buf_start = i
                while i < n and values_str[i] not in ",)":
                    i += 1
                fields.append(values_str[buf_start:i].strip())
            while i < n and values_str[i] in " \t":
                i += 1
            if i < n and values_str[i] == ",":
                i += 1
                continue
            if i < n and values_str[i] == ")":
                i += 1
                yield fields
                break
            i += 1


def _domain_index_to_url(dom_idx: str, path: str) -> str | None:
    if "://" not in dom_idx:
        return None
    scheme, rev = dom_idx.split("://", 1)
    scheme = scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if rev.startswith(("V4.", "V6.", "v4.", "v6.")):
        return None
    parts = [p for p in rev.strip(".").split(".") if p]
    if len(parts) < 2:
        return None
    host = ".".join(reversed(parts))
    if path and not path.startswith(("/", "?", "#")):
        path = "/" + path
    return f"{scheme}://{host}{path}"


def load_idwiki_pool(excluded_rds: set[str], rng: random.Random) -> tuple[list[str], dict]:
    """Reservoir-sample up to 1 URL per unseen registered_domain from externallinks.sql.gz."""
    in_create = False
    in_insert = False
    col_names: list[str] = []
    mode = ""
    idx_di = idx_pa = idx_to = -1
    total_rows = 0
    valid_http = 0
    excluded_overlap = 0
    # Cache dom_idx -> registered_domain (empty string = invalid/IP/excluded) for ~50x speedup.
    dom_cache: dict[str, str] = {}
    by_rd: dict[str, str] = {}
    rd_seen_count: dict[str, int] = {}

    def _process_row(row: list[str]) -> None:
        nonlocal total_rows, valid_http, excluded_overlap
        total_rows += 1
        if mode == "new":
            if max(idx_di, idx_pa) >= len(row):
                return
            dom_idx = row[idx_di]
            path = row[idx_pa]
            if dom_idx in dom_cache:
                cached = dom_cache[dom_idx]
                if not cached:
                    return
                if cached == "__EXCLUDED__":
                    valid_http += 1
                    excluded_overlap += 1
                    return
                u = _domain_index_to_url(dom_idx, path)
                if not u:
                    return
                rd = cached
            else:
                u = _domain_index_to_url(dom_idx, path)
                if not u:
                    dom_cache[dom_idx] = ""
                    return
                p = url_parts(u)
                if p.parse_error or p.is_ip or not p.registered_domain:
                    dom_cache[dom_idx] = ""
                    return
                rd = p.registered_domain.lower()
                if rd in excluded_rds:
                    dom_cache[dom_idx] = "__EXCLUDED__"
                    valid_http += 1
                    excluded_overlap += 1
                    return
                dom_cache[dom_idx] = rd
        else:
            if idx_to >= len(row):
                return
            u = row[idx_to]
            if not u.lower().startswith(("http://", "https://")):
                return
            p = url_parts(u)
            if p.parse_error or p.is_ip or not p.registered_domain:
                return
            rd = p.registered_domain.lower()
            if rd in excluded_rds:
                valid_http += 1
                excluded_overlap += 1
                return

        valid_http += 1
        c = rd_seen_count.get(rd, 0) + 1
        rd_seen_count[rd] = c
        if c == 1 or rng.randrange(c) == 0:
            by_rd[rd] = u

    with gzip.open(DUMP_PATH, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not mode:
                if "CREATE TABLE `externallinks`" in line:
                    in_create = True
                    continue
                if in_create:
                    if line.lstrip().startswith(")"):
                        in_create = False
                        if "el_to_domain_index" in col_names and "el_to_path" in col_names:
                            mode = "new"
                            idx_di = col_names.index("el_to_domain_index")
                            idx_pa = col_names.index("el_to_path")
                        elif "el_to" in col_names:
                            mode = "old"
                            idx_to = col_names.index("el_to")
                        else:
                            raise RuntimeError(f"Skema externallinks tidak dikenal: {col_names}")
                        continue
                    m = _COL_RE.match(line)
                    if m:
                        col_names.append(m.group(1))
                    continue

            if line.startswith("INSERT INTO `externallinks`"):
                vpos = line.find("VALUES")
                if vpos == -1:
                    continue
                rest = line[vpos + 6:].strip()
                if rest:
                    for row in _iter_sql_rows(rest):
                        _process_row(row)
                    if rest.endswith(";"):
                        in_insert = False
                    else:
                        in_insert = True
                else:
                    in_insert = True
                continue

            if in_insert:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("("):
                    for row in _iter_sql_rows(s):
                        _process_row(row)
                if s.endswith(";"):
                    in_insert = False
                continue

    rds = sorted(by_rd.keys())
    rng.shuffle(rds)
    chosen = [by_rd[rd] for rd in rds[:SAMPLE_SIZE]]
    stats = {
        "schema_mode": mode,
        "columns": col_names,
        "total_sql_rows": total_rows,
        "valid_public_http_rows": valid_http,
        "excluded_overlap_v3_rows": excluded_overlap,
        "unique_unseen_domains": len(by_rd),
        "sampled_urls": len(chosen),
    }
    return chosen, stats


def main() -> None:
    if LOCK_PATH.exists():
        sys.exit(f"Final evaluation already executed and locked: {LOCK_PATH.read_text(encoding='utf-8').strip()}")
    if not DUMP_PATH.exists():
        sys.exit(f"Missing dump: {DUMP_PATH}")

    cfg = load_config()
    model_path = ROOT / cfg["model_path"]
    bundle = load_verified_model(model_path, expected_sha256=cfg["model_sha256"])

    print("Computing SHA-256 hashes for plan...", flush=True)
    dump_sha = sha256_file(DUMP_PATH)
    v3_sha = sha256_file(V3_CSV)
    cfg_sha = sha256_file(ROOT / "src" / "hybrid_config_v3_selected.json")
    model_sha = cfg["model_sha256"]

    plan = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "sample_size_target": SAMPLE_SIZE,
        "max_per_registered_domain": 1,
        "legit_source": "Wikipedia Indonesia externallinks (dumps.wikimedia.org/idwiki/latest/idwiki-latest-externallinks.sql.gz)",
        "legit_dump_sha256": dump_sha,
        "legit_dump_bytes": DUMP_PATH.stat().st_size,
        "excluded_overlap_file": "data/raw/phase2_v3/dataset_v3.csv (all splits: train + test)",
        "excluded_overlap_sha256": v3_sha,
        "model_version": bundle["version"],
        "model_sha256": model_sha,
        "config_version": cfg["version"],
        "config_sha256": cfg_sha,
        "openphish_status": "NOT_RUN_TERMS_RESTRICTED",
        "openphish_reason": (
            "Ketentuan OpenPhish Community Feed melarang penggunaan untuk pengembangan produk atau "
            "perlindungan pelanggan komersial dan melarang redistribusi feed mentah. Karena TahanKlik "
            "dirancang sebagai layanan web publik, feed tidak diunduh tanpa izin/keputusan pemilik proyek, "
            "dan tidak ada sumber pengganti yang dipilih sendiri."
        ),
    }
    PLAN_PATH.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Lock BEFORE running evaluation so it executes strictly once.
    LOCK_PATH.write_text(
        f"locked {plan['created_at_utc']} dump_sha256={dump_sha} model_sha256={model_sha} seed={SEED}\n",
        encoding="utf-8",
    )

    print("Loading excluded registered domains from dataset_v3.csv...", flush=True)
    v3_df = pd.read_csv(V3_CSV, usecols=["registered_domain"])
    excluded_rds = set(v3_df["registered_domain"].dropna().astype(str).str.lower())
    print(f"Excluded v3 domains: {len(excluded_rds):,}", flush=True)

    print("Streaming & reservoir sampling idwiki externallinks...", flush=True)
    rng = random.Random(SEED)
    urls, pool_stats = load_idwiki_pool(excluded_rds, rng)
    print(json.dumps(pool_stats, indent=2), flush=True)

    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    cp_map = cfg["cut_points_by_group"]

    buckets_h: dict[str, list[str]] = {"semua": [], "tld_id": [], "homepage": [], "ber_path": []}
    buckets_m: dict[str, list[str]] = {"semua": [], "tld_id": [], "homepage": [], "ber_path": []}
    false_high: list[dict] = []
    false_med: list[dict] = []

    print(f"Evaluating {len(urls):,} unseen legit URLs...", flush=True)
    for u in urls:
        p = url_parts(u)
        c = canonicalize_url(u)
        if c is None:
            continue
        vf = extract_v2_features(c)
        vf["host_for_ngram"] = c["host_for_ngram"]
        vf["path_for_ngram"] = c["path_for_ngram"]
        X = pd.DataFrame([vf])[cols]
        X["tld"] = X["tld"].astype(str)
        score = float(pipe.predict_proba(X)[0, 1])
        gp = cp_map[threshold_group(c)]
        mt = base_tier(score, gp["low"], gp["high"])

        a = assess(u, bundle=bundle, config=cfg)
        ht = a.tier

        is_id = (p.suffix or "").lower() == "id" or (p.suffix or "").lower().endswith(".id")
        is_home = (not p.path or p.path == "/") and not p.query

        for name, cond in (
            ("semua", True),
            ("tld_id", is_id),
            ("homepage", is_home),
            ("ber_path", not is_home),
        ):
            if cond:
                buckets_h[name].append(ht)
                buckets_m[name].append(mt)

        if ht == "High":
            false_high.append({
                "url_defanged": defang(u),
                "host_group": a.host_group,
                "model_tier": mt,
                "rules": [h.name for h in a.rule_hits],
            })
        elif ht == "Medium":
            false_med.append({
                "url_defanged": defang(u),
                "host_group": a.host_group,
                "model_tier": mt,
                "rules": [h.name for h in a.rule_hits],
            })

    report = {
        "plan": plan,
        "pool_stats": pool_stats,
        "legit_idwiki_hybrid": {k: summarize_tiers(v) for k, v in buckets_h.items()},
        "legit_idwiki_model_only": {k: summarize_tiers(v) for k, v in buckets_m.items()},
        "wrong_legit_examples_high_defanged": false_high[:20],
        "wrong_legit_examples_medium_defanged": false_med[:20],
        "total_false_high": len(false_high),
        "total_false_medium": len(false_med),
        "phishing_eval": {
            "status": "NOT_RUN_TERMS_RESTRICTED",
            "note": plan["openphish_reason"],
        },
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "pool_stats": pool_stats,
        "hybrid_semua": report["legit_idwiki_hybrid"]["semua"],
        "model_only_semua": report["legit_idwiki_model_only"]["semua"],
        "total_false_high": len(false_high),
        "total_false_medium": len(false_med),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
