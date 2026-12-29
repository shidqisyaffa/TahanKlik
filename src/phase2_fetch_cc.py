"""Phase 2 Stage 1: fetch URL-only candidates from Common Crawl CC-MAIN-2026-51 CDX blocks.

Reads cluster.idx locally and fetches small HTTP byte-Range slices directly from
data.commoncrawl.org (no hammering index.commoncrawl.org, no WARC page content fetched,
no URL inside the data is ever opened or resolved).

Filters strictly to origins present in CrUX Indonesia (2026-11) or Global (2026-11),
excludes obvious gambling/adult spam from CrUX, and excludes domains/hosts seen in
Phishing.Database or PhiUSIIL TRAIN phishing.

Hard download budget for CDX blocks: 200 MB (keeps total Stage 1 downloads well under 1 GB).
Outputs (git-ignored under data/raw/commoncrawl/):
    cc_candidates.jsonl.gz
    fetch_manifest.json
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CC_DIR = RAW / "commoncrawl"
CRAWL_ID = "CC-MAIN-2026-51"
CLUSTER_IDX = CC_DIR / f"{CRAWL_ID}-cluster.idx"
OUT_JSONL = CC_DIR / "cc_candidates.jsonl.gz"
MANIFEST = CC_DIR / "fetch_manifest.json"

MAX_CDX_BYTES = 200 * 1024 * 1024   # 200 MB hard cap for CDX blocks
MAX_PER_SITE = 25                   # cap candidate URLs stored per registered domain / C host
SEED = 42
PAUSE_SEC = 0.08
USER_AGENT = "TahanKlik-ID-Research/0.1 (URL-only academic/public phishing defense prototype)"

sys.path.insert(0, str(ROOT))
from src.features import url_parts  # noqa: E402
from src.rules import classify_host  # noqa: E402

# Obvious gambling / adult spam patterns frequently seen in CrUX Indonesia.
# Distinctive words matched as substring (catches menujuabutogel.com, pakbostogel-home.com, stunbokep.com).
_SPAM_DISTINCT_RE = re.compile(
    r"(togel|gacor|maxwin|sbobet|judol|judionline|bokep|xnxx|porn|hentai|xhamster|xvideos|"
    r"redtube|youporn|spankbang|chaturbate|stripchat|onlyfans|brazzers|pragmaticplay|"
    r"mixparlay|parlay|mahjongways|livecasino|linkalternatif|jackpot|javhd|javxxx|javsubindo)",
    re.IGNORECASE,
)
_SPAM_DELIM_RE = re.compile(
    r"(?:^|[.\-_0-9/])("
    r"slot|toto|bola|bet|poker|casino|roulette|judi|bandar|taruhan|rtp|"
    r"depo|zeus|mahjong|scatter|pragmatic|seks|xxx|jav"
    r")(?:[.\-_0-9/]|$)",
    re.IGNORECASE,
)
_SPAM_COMBO_RE = re.compile(
    r"(?:"
    r"(?:toto|togel|result|keluaran|prediksi|data|angka|live)[.\-_]?(?:hk|sgp|sdy|macau|cambodia)"
    r"|(?:mega|super|raja|dewa|bos|hoki|cuan|win|zone|king|vip|situs|agen|resmi|login|online|live|max|depo|jitu|pola|info|warna|kebun|penida|pulau|kobo|4d|77|88|99|138|188|303|777|999)[.\-_]?(?:slot|toto|bet|rtp|judi|casino|poker)"
    r"|(?:slot|toto|bet|rtp|judi|casino|poker)[.\-_]?(?:win|zone|hoki|cuan|max|gacor|jitu|depo|login|online|live|resmi|vip|king|bos|next|satu|spin|play|4d|77|88|99|138|188|303|777|999)"
    r")",
    re.IGNORECASE,
)


def _is_spam_noise(text: str) -> bool:
    return bool(
        _SPAM_DISTINCT_RE.search(text)
        or _SPAM_DELIM_RE.search(text)
        or _SPAM_COMBO_RE.search(text)
    )

# Login / account path or host keywords (for C5 coverage tracking & priority retention).
_LOGIN_RE = re.compile(
    r"(?:^|[/?#&._\-])(login|signin|sign-in|log-in|masuk|akun|account|accounts|sso|oauth|auth|daftar|register|signup|myaccount)(?:[/?#&._\-]|$)",
    re.IGNORECASE,
)

# Target SURT prefixes for balanced sampling.
ID_PREFIXES = ("id,co,", "id,go,", "id,ac,", "id,sch,", "id,or,", "id,web,", "id,")
HOSTING_PREFIXES = (
    "io,github,", "app,vercel,", "app,netlify,", "com,blogspot,", "dev,pages,",
    "com,wixsite,", "com,weebly,", "app,web,", "com,firebaseapp,", "site,notion,",
    "io,webflow,", "site,square,", "io,pantheonsite,", "com,herokuapp,",
    "org,duckdns,", "io,readthedocs,", "com,jimdosite,", "com,weeblysite,",
    "com,wordpress,", "me,glitch,", "link,dweb,ipfs,", "com,cf-ipfs,",
)
# Also probe SURT blocks around major Indonesian/global login & bank subdomains.
LOGIN_PREFIXES = (
    "com,google)accounts", "com,microsoftonline)login", "com,github)/login",
    "com,apple)id", "com,yahoo)login", "com,paypal)/signin", "com,amazon)/ap/",
    "id,co,bca)", "id,co,bri)", "id,co,bni)", "id,co,bankmandiri)", "id,co,bankbsi)",
    "id,co,shopee)", "com,tokopedia)", "com,bukalapak)", "id,co,lazada)",
    "id,go,pajak)", "id,go,bpjs-kesehatan)", "id,go,bpjsketenagakerjaan)",
    "id,dana)", "id,ovo)", "id,co,gopay)", "id,co,jne)", "id,co,jet)", "id,co,posindonesia)",
    "com,sicepat)", "com,klikbca)", "com,cimbniaga", "id,co,cimbniaga)",
)


def _norm_origin_host(origin: str) -> str:
    try:
        h = (urlsplit(origin).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def load_crux() -> tuple[dict[str, str], dict[str, str]]:
    """Return (crux_id_hosts, crux_global_hosts) mapping host_nowww -> rank bucket."""
    out = []
    for name in ("id_202611.csv.gz", "global_202611.csv.gz"):
        m: dict[str, str] = {}
        with gzip.open(RAW / "crux" / name, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                h = _norm_origin_host(row["origin"])
                if h and not _is_spam_noise(h):
                    m[h] = row.get("rank", "")
        out.append(m)
    return out[0], out[1]


def load_phishing_exclusions() -> tuple[set[str], set[str]]:
    """Return (phish_registered_domains_non_c, phish_hosts_group_c)."""
    rds: set[str] = set()
    c_hosts: set[str] = set()
    ph_db = RAW / "phishing_db" / "phishing-links-ACTIVE1.txt"
    with open(ph_db, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            u = line.strip()
            if not u:
                continue
            p = url_parts(u)
            if p.parse_error:
                continue
            if classify_host(p) == "C":
                c_hosts.add(p.host_nowww.lower())
            elif p.registered_domain:
                rds.add(p.registered_domain.lower())
    df = pd.read_csv(ROOT / "data" / "processed" / "urls_clean.csv")
    phi = df[(df["split"] == "train") & (df["is_phishing"] == 1)]
    for u in phi["url"]:
        p = url_parts(u)
        if p.parse_error:
            continue
        if classify_host(p) == "C":
            c_hosts.add(p.host_nowww.lower())
        elif p.registered_domain:
            rds.add(p.registered_domain.lower())
    return rds, c_hosts


def parse_cluster_idx() -> list[tuple[str, str, int, int]]:
    rows = []
    with open(CLUSTER_IDX, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            key = parts[0].split(" ", 1)[0]
            rows.append((key, parts[1], int(parts[2]), int(parts[3])))
    return rows


def select_blocks(rows: list[tuple[str, str, int, int]], rng: random.Random) -> list[tuple[str, tuple[str, str, int, int]]]:
    """Select diverse (tag, (surt, filename, offset, length)) blocks within budget."""
    buckets: dict[str, list[tuple[str, str, int, int]]] = defaultdict(list)
    for row in rows:
        key = row[0]
        matched = False
        for lp in LOGIN_PREFIXES:
            if key.startswith(lp):
                buckets[f"login:{lp}"].append(row)
                matched = True
                break
        if matched:
            continue
        for hp in HOSTING_PREFIXES:
            if key.startswith(hp):
                buckets[f"host:{hp}"].append(row)
                matched = True
                break
        if matched:
            continue
        for ip in ID_PREFIXES:
            if key.startswith(ip):
                buckets[f"id:{ip}"].append(row)
                matched = True
                break
        if not matched:
            buckets["global"].append(row)

    selected: list[tuple[str, tuple[str, str, int, int]]] = []
    seen: set[tuple[str, int]] = set()

    def take(tag: str, items: list[tuple[str, str, int, int]], k: int) -> None:
        if not items:
            return
        pool = list(items)
        # Even stride for alphabetical diversity, jittered by rng.
        if len(pool) > k:
            step = len(pool) / k
            picks = [pool[min(len(pool) - 1, int(i * step + rng.random() * step))] for i in range(k)]
        else:
            picks = pool
        for r in picks:
            sig = (r[1], r[2])
            if sig not in seen:
                seen.add(sig)
                selected.append((tag, r))

    # Indonesian slices (~140 blocks)
    id_quotas = {
        "id,co,": 35, "id,go,": 20, "id,ac,": 25, "id,sch,": 10,
        "id,or,": 10, "id,web,": 8, "id,": 32,
    }
    for pref, q in id_quotas.items():
        take("cc_id", buckets.get(f"id:{pref}", []), q)

    # Public hosting Group C slices (~160 blocks)
    host_quotas = {
        "io,github,": 28, "app,vercel,": 16, "app,netlify,": 18, "com,blogspot,": 28,
        "dev,pages,": 10, "com,wixsite,": 14, "com,weebly,": 12, "app,web,": 14,
        "com,firebaseapp,": 10, "site,notion,": 2, "io,webflow,": 8, "site,square,": 6,
        "io,pantheonsite,": 8, "com,herokuapp,": 8, "org,duckdns,": 4,
        "io,readthedocs,": 10, "com,jimdosite,": 4, "com,weeblysite,": 4,
        "com,wordpress,": 2, "me,glitch,": 4, "link,dweb,ipfs,": 2, "com,cf-ipfs,": 2,
    }
    for pref, q in host_quotas.items():
        take("cc_public_hosting", buckets.get(f"host:{pref}", []), q)

    # Login / Indonesian major brand slices (~1 block per prefix, up to 3 for big ones)
    for lp in LOGIN_PREFIXES:
        take("cc_login_brand", buckets.get(f"login:{lp}", []), 2)

    # Global uniform slices (~260 blocks)
    take("cc_global", buckets.get("global", []), 260)

    return selected


def main() -> None:
    rng = random.Random(SEED)
    print("Loading CrUX lists...", flush=True)
    crux_id, crux_global = load_crux()
    print(f"CrUX clean origins: id={len(crux_id):,}, global={len(crux_global):,}", flush=True)
    print("Loading phishing exclusions (Phishing.Database + PhiUSIIL TRAIN)...", flush=True)
    ph_rds, ph_c_hosts = load_phishing_exclusions()
    print(f"Excluded phishing domains={len(ph_rds):,}, Group C hosts={len(ph_c_hosts):,}", flush=True)
    print("Parsing cluster.idx...", flush=True)
    rows = parse_cluster_idx()
    selected = select_blocks(rows, rng)
    print(f"Selected {len(selected)} CDX blocks to fetch (cap {MAX_CDX_BYTES/1e6:.0f} MB)", flush=True)

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    bytes_downloaded = 0
    lines_scanned = 0
    kept_html = 0
    kept_crux = 0
    dropped_phish_overlap = 0
    dropped_spam = 0
    blocks_fetched = 0
    blocks_failed = 0

    # site_key -> list of candidate dicts (prioritize diversity: login, query, subdomain, homepage)
    per_site: dict[str, list[dict]] = defaultdict(list)

    for tag, (surt, fname, offset, length) in selected:
        if bytes_downloaded + length > MAX_CDX_BYTES:
            print(f"Reached hard CDX byte cap ({bytes_downloaded/1e6:.1f} MB); stopping.", flush=True)
            break
        url = f"https://data.commoncrawl.org/cc-index/collections/{CRAWL_ID}/indexes/{fname}"
        headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
        data = None
        for attempt in range(3):
            try:
                r = sess.get(url, headers=headers, timeout=30)
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = float(r.headers.get("Retry-After", 1.5 * (attempt + 1)))
                    time.sleep(min(wait, 10.0))
                    continue
                if r.status_code not in (200, 206):
                    break
                data = r.content
                break
            except requests.RequestException:
                time.sleep(1.0 * (attempt + 1))
        if data is None:
            blocks_failed += 1
            continue
        blocks_fetched += 1
        bytes_downloaded += len(data)
        try:
            text = gzip.decompress(data).decode("utf-8", errors="replace")
        except OSError:
            blocks_failed += 1
            continue

        for line in text.splitlines():
            lines_scanned += 1
            jstart = line.find("{")
            if jstart == -1:
                continue
            try:
                meta = json.loads(line[jstart:])
            except json.JSONDecodeError:
                continue
            if meta.get("status") != "200":
                continue
            mime = (meta.get("mime-detected") or meta.get("mime") or "").lower()
            if "text/html" not in mime:
                continue
            raw_u = meta.get("url", "").strip()
            if not raw_u or len(raw_u) > 512:
                continue
            kept_html += 1
            p = url_parts(raw_u)
            if p.parse_error:
                continue
            h = p.host_nowww.lower()
            in_id = h in crux_id
            in_gl = h in crux_global
            if not (in_id or in_gl):
                continue
            if _is_spam_noise(raw_u):
                dropped_spam += 1
                continue
            kept_crux += 1
            grp = classify_host(p)
            if grp == "C":
                if h in ph_c_hosts:
                    dropped_phish_overlap += 1
                    continue
                site_key = f"C:{h}"
            else:
                rd = p.registered_domain.lower()
                if not rd or rd in ph_rds:
                    dropped_phish_overlap += 1
                    continue
                site_key = f"D:{rd}"

            is_login = bool(_LOGIN_RE.search(raw_u))
            has_path = p.path not in ("", "/")
            has_query = bool(p.query)
            has_sub = bool(p.subdomain)
            rec = {
                "url": raw_u,
                "source_tag": tag,
                "in_crux_id": in_id,
                "in_crux_global": in_gl,
                "rank": crux_id.get(h) or crux_global.get(h) or "",
                "group": grp,
                "site_key": site_key,
                "is_login": is_login,
                "has_path": has_path,
                "has_query": has_query,
                "has_sub": has_sub,
            }
            bucket = per_site[site_key]
            if len(bucket) < MAX_PER_SITE:
                bucket.append(rec)
            elif is_login or (has_query and not any(x["has_query"] for x in bucket)):
                # Replace a plain duplicate-shape non-login entry to keep rich shape diversity.
                for idx, old in enumerate(bucket):
                    if not old["is_login"] and not old["has_query"]:
                        bucket[idx] = rec
                        break

        if blocks_fetched % 50 == 0:
            total_cands = sum(len(v) for v in per_site.values())
            print(
                f"  blocks={blocks_fetched}/{len(selected)} bytes={bytes_downloaded/1e6:.1f}MB "
                f"scanned={lines_scanned:,} crux={kept_crux:,} sites={len(per_site):,} cands={total_cands:,}",
                flush=True,
            )
        time.sleep(PAUSE_SEC)

    all_cands = [rec for items in per_site.values() for rec in items]
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_JSONL, "wt", encoding="utf-8") as fh:
        for rec in all_cands:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out_sha = hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()
    manifest = {
        "crawl_id": CRAWL_ID,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "blocks_selected": len(selected),
        "blocks_fetched": blocks_fetched,
        "blocks_failed": blocks_failed,
        "cdx_bytes_downloaded": bytes_downloaded,
        "lines_scanned": lines_scanned,
        "kept_html_200": kept_html,
        "kept_crux_match": kept_crux,
        "dropped_spam_regex": dropped_spam,
        "dropped_phish_overlap": dropped_phish_overlap,
        "unique_sites": len(per_site),
        "candidates_saved": len(all_cands),
        "candidates_sha256": out_sha,
        "candidates_group_c": sum(1 for r in all_cands if r["group"] == "C"),
        "candidates_crux_id": sum(1 for r in all_cands if r["in_crux_id"]),
        "candidates_login": sum(1 for r in all_cands if r["is_login"]),
        "candidates_has_query": sum(1 for r in all_cands if r["has_query"]),
        "candidates_homepage": sum(1 for r in all_cands if not r["has_path"] and not r["has_query"]),
        "candidates_has_sub": sum(1 for r in all_cands if r["has_sub"]),
        "opt_out_note": (
            "Opt-Out Ledger Common Crawl BELUM DIPERIKSA langsung oleh skrip ini: /opt-out-ledger "
            "mengembalikan HTTP 404 dan Common Crawl mengarahkan permintaan daftar ke info@commoncrawl.org. "
            "Common Crawl sendiri menghormati robots.txt/CCBot saat crawling; hanya URL yang dibaca, tanpa isi WARC."
        ),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
