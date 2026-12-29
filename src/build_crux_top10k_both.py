"""Build src/crux_top10k_both.json: registered domains in BOTH CrUX global top-10k
AND CrUX Indonesia top-10k (excluding Group B/C and obvious gambling/adult/ad-popup domains).

Attribution: Chrome UX Report (CrUX) dataset (Google LLC), CC BY 4.0,
distributed via https://github.com/zakird/crux-top-lists (2026-11).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "crux"
OUT = ROOT / "src" / "crux_top10k_both.json"

sys.path.insert(0, str(ROOT))
from src.canonical import canonicalize_url  # noqa: E402
from src.features import url_parts  # noqa: E402
from src.phase2_build_v3 import _HOST_JUDOL_RE, is_gambling_or_adult  # noqa: E402
from src.rules import GROUP_B_CONTENT_DOMAINS, classify_host  # noqa: E402

# Extra adult/gambling/ad-popup patterns observed in the 1,286-domain intersection.
_EXTRA_EXCLUDE_RE = re.compile(
    r"(?:^|[.\-])(?:agen\d+|agam\d+|123av|7mmtv|91porn|beeg|pornhd|pornhub|xnxx|xvideos|xhamster|"
    r"hentai|nhentai|javguru|missav|jable|supjav|spankbang|chaturbate|stripchat|onlyfans|brazzers|"
    r"redtube|youporn|eporner|hqporner|txxx|motherless|xchina|avjoy|avple|netflav|sexvid|doodstream|"
    r"aceimg|aceimgo|acemgi|admmofyivg|acquaintjokinglyscoring)",
    re.IGNORECASE,
)
# Brand-impersonating or unofficial third-party brand-downloader domains found in manual audit.
_EXTRA_DOMAIN_EXCLUDES = frozenset({
    "googll.store",
    "mandiri.ink",
    "sssinstagram.com",
    "tiktokio.com",
})


def _norm(origin: str) -> str:
    try:
        h = (urlsplit(origin).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def _load_top10k(path: Path) -> set[str]:
    rds: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rk = int(r["rank"])
            except ValueError:
                continue
            if rk <= 10_000:
                c = canonicalize_url(_norm(r["origin"]))
                if c and c["registered_domain"]:
                    rds.add(c["registered_domain"])
    return rds


def main() -> None:
    gl = _load_top10k(RAW / "global_202611.csv.gz")
    idn = _load_top10k(RAW / "id_202611.csv.gz")
    both = sorted(gl & idn)
    kept, dropped_bc, dropped_spam = [], [], []
    for rd in both:
        grp = classify_host(url_parts(rd))
        if grp in ("B", "C") or rd in GROUP_B_CONTENT_DOMAINS:
            dropped_bc.append(rd)
        elif (rd in _EXTRA_DOMAIN_EXCLUDES
              or is_gambling_or_adult(rd, rd)
              or _HOST_JUDOL_RE.search(rd)
              or _EXTRA_EXCLUDE_RE.search(rd)):
            dropped_spam.append(rd)
        else:
            kept.append(rd)
    payload = {
        "_attribution": (
            "Derived from Google Chrome UX Report (CrUX) Top Lists (2026-11), CC BY 4.0, "
            "via https://github.com/zakird/crux-top-lists. Intersection of global rank <= 10,000 "
            "and Indonesia rank <= 10,000, excluding Group B/C and detected gambling/adult domains."
        ),
        "_note": (
            "Model-only High is capped at Medium on these domains; strong rules still escalate to High. "
            "Does NOT lower Medium to Low because some global ad/popup/adult domains remain unfiltered."
        ),
        "counts": {
            "global_top10k_rds": len(gl),
            "id_top10k_rds": len(idn),
            "intersection": len(both),
            "dropped_group_bc": len(dropped_bc),
            "dropped_spam_adult": len(dropped_spam),
            "kept": len(kept),
        },
        "domains": kept,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["counts"], indent=2))


if __name__ == "__main__":
    main()
