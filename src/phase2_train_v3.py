"""Phase 2 v3 training (two-stage so top 30 features are audited BEFORE opening test split).

Usage:
    python src/phase2_train_v3.py train       # TRAIN ONLY: 6 models, both OOF thresholds, top-30 features, cross-source test
    python src/phase2_train_v3.py eval-test   # ONE-TIME locked evaluation on dataset_v3.csv split='test' (after feature audit)

Does NOT overwrite v1 or v2 models, configs, reports, or lock files.
Leaves at least 2 CPU cores free (n_jobs = max(1, os.cpu_count() - 2)).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "raw" / "phase2_v3" / "dataset_v3.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
V3_MODEL_PATH = MODELS / "tahanklik_v3.joblib"
V3_CONFIG_PATH = ROOT / "src" / "hybrid_config_v3.json"
V3_TRAIN_REPORT = REPORTS / "phase2_v3_train_report.json"
V3_TEST_REPORT = REPORTS / "phase2_v3_test_report.json"
V3_TEST_LOCK = REPORTS / ".phase2_v3_test_evaluated"
V3_ERRORS_PATH = ROOT / "data" / "raw" / "phase2_v3" / "worst_errors_30.json"
TMP_DIR = ROOT / "data" / "raw" / "phase2_v3" / "tmp_models"

SEED = 42
N_FOLDS = 5
N_JOBS = max(1, (os.cpu_count() or 4) - 2)

sys.path.insert(0, str(ROOT))
from src.canonical import (  # noqa: E402
    V2_FULL_NUMERIC,
    V2_HOST_NUMERIC,
    canonicalize_url,
    extract_v2_features,
)
from src.presentation import defang  # noqa: E402


def _make_tld_enc() -> OneHotEncoder:
    return OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist", sparse_output=True)


def build_candidates() -> dict[str, tuple[str, list[str], Pipeline]]:
    host_num = list(V2_HOST_NUMERIC)
    full_num = list(V2_FULL_NUMERIC)

    def rf_pipe(num_cols: list[str], use_tld: bool) -> Pipeline:
        transformers = [("num", "passthrough", num_cols)]
        if use_tld:
            transformers.append(("tld", _make_tld_enc(), ["tld"]))
        pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=30, min_samples_leaf=3,
            class_weight="balanced", random_state=SEED, n_jobs=N_JOBS,
        )
        return Pipeline([("pre", pre), ("clf", clf)])

    def ngram_pipe(use_tld: bool) -> Pipeline:
        transformers = [
            ("h_ng", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30_000, min_df=3, sublinear_tf=True), "host_for_ngram"),
            ("p_ng", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30_000, min_df=3, sublinear_tf=True), "path_for_ngram"),
        ]
        if use_tld:
            transformers.append(("tld", _make_tld_enc(), ["tld"]))
        pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
        clf = LogisticRegression(max_iter=2000, C=2.0, random_state=SEED)
        return Pipeline([("pre", pre), ("clf", clf)])

    return {
        "rf_host_tld": ("rf_host", host_num + ["tld"], rf_pipe(host_num, True)),
        "rf_host_notld": ("rf_host", host_num, rf_pipe(host_num, False)),
        "rf_full_tld": ("rf_full", full_num + ["tld"], rf_pipe(full_num, True)),
        "rf_full_notld": ("rf_full", full_num, rf_pipe(full_num, False)),
        "logreg_ngram_tld": ("ngram", ["host_for_ngram", "path_for_ngram", "tld"], ngram_pipe(True)),
        "logreg_ngram_notld": ("ngram", ["host_for_ngram", "path_for_ngram"], ngram_pipe(False)),
    }


def _extract_matrix(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u in df["url"]:
        c = canonicalize_url(u)
        f = extract_v2_features(c)
        f["host_for_ngram"] = c["host_for_ngram"]
        f["path_for_ngram"] = c["path_for_ngram"]
        rows.append(f)
    X = pd.DataFrame(rows)
    X["tld"] = X["tld"].astype(str)
    return X


def _threshold_group_arr(df: pd.DataFrame) -> np.ndarray:
    is_c = df["is_c"].astype(int).to_numpy() == 1
    is_home = (df["has_path"].astype(int).to_numpy() == 0) & (df["has_query"].astype(int).to_numpy() == 0)
    return np.where(is_c, "group_c", np.where(is_home, "group_d_homepage", "group_d_path"))


def _single_threshold_group(c: dict) -> str:
    if c["is_c"]:
        return "group_c"
    if c["has_path"] == 0 and c["has_query"] == 0:
        return "group_d_homepage"
    return "group_d_path"


def _quantile_pair(legit_scores: np.ndarray) -> dict[str, float]:
    high = float(np.quantile(legit_scores, 0.95))
    low = float(np.quantile(legit_scores, 0.70))
    if low >= high:
        low = float(high - 1e-6)
    return {"low": round(low, 5), "high": round(high, 5)}


def _apply_global(scores: np.ndarray, pair: dict[str, float]) -> np.ndarray:
    return np.where(scores >= pair["high"], "High", np.where(scores < pair["low"], "Low", "Medium"))


def _apply_per_group(scores: np.ndarray, tg: np.ndarray, pairs: dict[str, dict[str, float]]) -> np.ndarray:
    out = np.empty(len(scores), dtype=object)
    for gname, pair in pairs.items():
        m = tg == gname
        out[m] = _apply_global(scores[m], pair)
    return out


def _tier_dist(y: np.ndarray, tiers: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    out = {}
    for cls_name, cls_val in (("legit", 0), ("phishing", 1)):
        t = tiers[mask & (y == cls_val)]
        n = len(t)
        if n == 0:
            out[cls_name] = {"n": 0}
            continue
        lo = int(np.sum(t == "Low"))
        md = int(np.sum(t == "Medium"))
        hi = int(np.sum(t == "High"))
        out[cls_name] = {
            "n": n, "Low": lo, "Medium": md, "High": hi,
            "Low_pct": round(lo / n * 100, 2),
            "Medium_pct": round(md / n * 100, 2),
            "High_pct": round(hi / n * 100, 2),
        }
    if out["phishing"]["n"] > 0:
        out["phishing_m_or_h_pct"] = round(out["phishing"]["Medium_pct"] + out["phishing"]["High_pct"], 2)
        out["phishing_high_pct"] = out["phishing"]["High_pct"]
    return out


def _full_eval_tiers(df: pd.DataFrame, y: np.ndarray, tiers: np.ndarray) -> dict:
    is_c = df["is_c"].astype(int).to_numpy() == 1
    has_path = df["has_path"].astype(int).to_numpy() == 1
    is_home = (df["has_path"].astype(int).to_numpy() == 0) & (df["has_query"].astype(int).to_numpy() == 0)
    tg = _threshold_group_arr(df)
    id_b = df["id_bucket"].astype(str).to_numpy()
    return {
        "overall": _tier_dist(y, tiers),
        "threshold_groups": {
            "group_d_homepage": _tier_dist(y, tiers, tg == "group_d_homepage"),
            "group_d_path": _tier_dist(y, tiers, tg == "group_d_path"),
            "group_c": _tier_dist(y, tiers, tg == "group_c"),
        },
        "slices": {
            "public_hosting_group_c": _tier_dist(y, tiers, is_c),
            "group_c_with_path": _tier_dist(y, tiers, is_c & has_path),
            "group_d_with_path": _tier_dist(y, tiers, (~is_c) & has_path),
            "group_d_homepage": _tier_dist(y, tiers, (~is_c) & is_home),
            "id_tld_all": _tier_dist(y, tiers, df["is_id_tld"].astype(int).to_numpy() == 1),
            "id_tld_my_id": _tier_dist(y, tiers, id_b == "my.id"),
            "id_tld_web_id": _tier_dist(y, tiers, id_b == "web.id"),
            "id_tld_other": _tier_dist(y, tiers, id_b == "id_other"),
            "login_pages": _tier_dist(y, tiers, df["is_login"].astype(int).to_numpy() == 1),
            "subdomains": _tier_dist(y, tiers, df["has_sub"].astype(int).to_numpy() == 1),
            "homepages": _tier_dist(y, tiers, is_home),
        },
    }


def _prefixed_feature_names(pre: ColumnTransformer) -> list[str]:
    fnames = []
    for tname, trans, tcols in pre.transformers_:
        if tname == "remainder" or trans == "drop":
            continue
        if trans == "passthrough":
            fnames.extend([f"{tname}__{col}" for col in tcols])
        else:
            fnames.extend([f"{tname}__{fn}" for fn in trans.get_feature_names_out()])
    return fnames


def _feature_summary(pipe: Pipeline, top_n: int = 30) -> dict:
    clf = pipe.named_steps["clf"]
    pre = pipe.named_steps["pre"]
    fnames = _prefixed_feature_names(pre)
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        return {
            "top_phishing": [{"feature": f, "coef": round(float(c), 4)} for f, c in sorted(zip(fnames, coefs), key=lambda x: -x[1])[:top_n]],
            "top_legit": [{"feature": f, "coef": round(float(c), 4)} for f, c in sorted(zip(fnames, coefs), key=lambda x: x[1])[:top_n]],
        }
    if hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
        return {
            "top_mdi": [{"feature": f, "importance": round(float(im), 4)} for f, im in sorted(zip(fnames, imps), key=lambda x: -x[1])[:top_n]],
        }
    return {}


def _cross_source_test(df: pd.DataFrame, X_all: pd.DataFrame, cols: list[str], proto_pipe: Pipeline) -> dict:
    """D3: Cross-source phishing generalization strictly inside TRAIN.
    Legit train and test halves are disjoint by group_key.
    """
    lg_idx = df.index[df["is_phishing"] == 0].to_numpy()
    lg_groups = sorted(set(df.loc[lg_idx, "group_key"].astype(str)))
    rng = np.random.default_rng(SEED)
    rng.shuffle(lg_groups)
    mid = len(lg_groups) // 2
    g_a = set(lg_groups[:mid])
    g_b = set(lg_groups[mid:])
    assert not (g_a & g_b)

    lg_a = df.index[(df["is_phishing"] == 0) & (df["group_key"].astype(str).isin(g_a))].to_numpy()
    lg_b = df.index[(df["is_phishing"] == 0) & (df["group_key"].astype(str).isin(g_b))].to_numpy()
    ph_phi = df.index[(df["is_phishing"] == 1) & (df["source"] == "phiusiil_train_phish")].to_numpy()
    ph_all = df.index[(df["is_phishing"] == 1) & (df["source"] == "phishing_all")].to_numpy()

    def run_dir(tr_lg: np.ndarray, tr_ph: np.ndarray, te_lg: np.ndarray, te_ph: np.ndarray) -> dict:
        tr_idx = np.concatenate([tr_lg, tr_ph])
        te_idx = np.concatenate([te_lg, te_ph])
        y_tr = df.loc[tr_idx, "is_phishing"].to_numpy(dtype=int)
        y_te = df.loc[te_idx, "is_phishing"].to_numpy(dtype=int)
        gr_tr = df.loc[tr_idx, "group_key"].astype(str).to_numpy()
        X_tr = X_all.loc[tr_idx, cols]
        X_te = X_all.loc[te_idx, cols]
        # Verify zero group overlap between cross-source train and test legit!
        assert not (set(df.loc[tr_lg, "group_key"]) & set(df.loc[te_lg, "group_key"]))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(cv.split(X_tr, y_tr, gr_tr))
        oof = cross_val_predict(clone(proto_pipe), X_tr, y_tr, cv=folds, method="predict_proba", n_jobs=1)[:, 1]
        pair = _quantile_pair(oof[y_tr == 0])
        est = clone(proto_pipe).fit(X_tr, y_tr)
        s_te = est.predict_proba(X_te)[:, 1]
        t_te = _apply_global(s_te, pair)
        td = _tier_dist(y_te, t_te)
        return {
            "n_train_legit": int(len(tr_lg)),
            "n_train_phish": int(len(tr_ph)),
            "n_test_legit": int(len(te_lg)),
            "n_test_phish": int(len(te_ph)),
            "thresholds_from_train_oof": pair,
            "pr_auc": round(float(average_precision_score(y_te, s_te)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, s_te)), 4),
            "distribution": td,
        }

    return {
        "train_phiusiil_test_all": run_dir(lg_a, ph_phi, lg_b, ph_all),
        "train_all_test_phiusiil": run_dir(lg_b, ph_all, lg_a, ph_phi),
    }


def cmd_train() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using n_jobs={N_JOBS} (total cores={os.cpu_count()}, leaving >=2 free)", flush=True)
    df_all = pd.read_csv(DATA_CSV, keep_default_na=False)
    assert (df_all["is_ip"].astype(int) == 0).all(), "IP hosts must be excluded from v3 dataset"
    # STRICTLY TRAIN ONLY — split='test' is NOT read or inspected here!
    df = df_all[df_all["split"] == "train"].reset_index(drop=True)
    print(f"Loaded v3 TRAIN ONLY: {len(df):,} rows (phish={(df['is_phishing']==1).sum():,}, legit={(df['is_phishing']==0).sum():,})", flush=True)

    t0 = time.perf_counter()
    X_all = _extract_matrix(df)
    print(f"Extracted v3 features in {time.perf_counter() - t0:.1f}s", flush=True)

    y = df["is_phishing"].to_numpy(dtype=int)
    groups = df["group_key"].astype(str).to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_all, y, groups))

    candidates = build_candidates()
    results = {}
    oofs = {}
    fitted_tmp: dict[str, Path] = {}

    for name, (kind, cols, pipe) in candidates.items():
        print(f"\n[train] {name} ({len(cols)} cols)...", flush=True)
        t_cv = time.perf_counter()
        oof = cross_val_predict(pipe, X_all[cols], y, cv=folds, method="predict_proba", n_jobs=1)[:, 1]
        cv_sec = time.perf_counter() - t_cv
        pr_folds = [float(average_precision_score(y[va], oof[va])) for _, va in folds]
        roc_folds = [float(roc_auc_score(y[va], oof[va])) for _, va in folds]
        pair = _quantile_pair(oof[y == 0])
        tdist = _tier_dist(y, _apply_global(oof, pair))

        t_fit = time.perf_counter()
        pipe.fit(X_all[cols], y)
        fit_sec = time.perf_counter() - t_fit
        tmp_path = TMP_DIR / f"{name}.joblib"
        joblib.dump(pipe, tmp_path, compress=3)
        size_mb = tmp_path.stat().st_size / 1e6

        sample_X = [X_all[cols].iloc[[i]] for i in range(200)]
        _ = pipe.predict_proba(sample_X[0])
        t_inf = time.perf_counter()
        for sx in sample_X:
            _ = pipe.predict_proba(sx)[0, 1]
        ms_per_url = (time.perf_counter() - t_inf) / len(sample_X) * 1000.0

        oofs[name] = oof
        fitted_tmp[name] = tmp_path
        results[name] = {
            "kind": kind,
            "uses_tld": "tld" in cols,
            "cv_pr_auc_mean": round(float(np.mean(pr_folds)), 4),
            "cv_pr_auc_std": round(float(np.std(pr_folds)), 4),
            "cv_roc_auc_mean": round(float(np.mean(roc_folds)), 4),
            "cv_roc_auc_std": round(float(np.std(roc_folds)), 4),
            "thresholds_oof": pair,
            "oof_distribution": tdist,
            "file_mb": round(size_mb, 2),
            "ms_per_url_single": round(ms_per_url, 3),
            "cv_seconds": round(cv_sec, 1),
            "fit_seconds": round(fit_sec, 1),
        }
        print(
            f"  PR-AUC={results[name]['cv_pr_auc_mean']:.4f}±{results[name]['cv_pr_auc_std']:.4f} "
            f"ROC={results[name]['cv_roc_auc_mean']:.4f} | legit H={tdist['legit']['High_pct']}% M={tdist['legit']['Medium_pct']}% "
            f"phish M+H={tdist['phishing_m_or_h_pct']}% H={tdist['phishing_high_pct']}% | {size_mb:.2f}MB | {ms_per_url:.2f}ms/URL",
            flush=True,
        )

    ranked = sorted(results.items(), key=lambda kv: (-kv[1]["cv_pr_auc_mean"], kv[1]["file_mb"]))
    winner_name, winner_res = ranked[0]
    winner_oof = oofs[winner_name]
    winner_cols = candidates[winner_name][1]
    winner_proto = build_candidates()[winner_name][2]
    winner_pipe = joblib.load(fitted_tmp[winner_name])

    tg_train = _threshold_group_arr(df)
    global_pair = _quantile_pair(winner_oof[y == 0])
    per_group_pairs = {
        gname: _quantile_pair(winner_oof[(y == 0) & (tg_train == gname)])
        for gname in ("group_d_homepage", "group_d_path", "group_c")
    }
    oof_tiers_a = _apply_global(winner_oof, global_pair)
    oof_tiers_b = _apply_per_group(winner_oof, tg_train, per_group_pairs)
    oof_eval_a = _full_eval_tiers(df, y, oof_tiers_a)
    oof_eval_b = _full_eval_tiers(df, y, oof_tiers_b)

    # D2: Top 30 features in each direction BEFORE touching test split!
    top30 = _feature_summary(winner_pipe, top_n=30)

    # D3: Cross-source test strictly on TRAIN!
    print("\n[cross-source] Running train-only cross-source test...", flush=True)
    cross_src = _cross_source_test(df, X_all, winner_cols, winner_proto)

    # Save versioned v3 bundle & config (NOT overwriting v1 or v2; selected_variant=None)
    MODELS.mkdir(exist_ok=True)
    bundle = {
        "pipeline": winner_pipe,
        "feature_columns": winner_cols,
        "schema": "v2",  # uses src/canonical.py canonicalization & v2 feature extractor
        "version": f"{winner_name}-v3",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "dataset": "data/raw/phase2_v3/dataset_v3.csv (split=train)",
        "dataset_sha256": hashlib.sha256(DATA_CSV.read_bytes()).hexdigest(),
        "cv_pr_auc": winner_res["cv_pr_auc_mean"],
        "use_subdomain_cap": False,
        "note": "Canonical URL; Group C masked to 'hosting'; IP hosts excluded; phishing = ALL-phishing-links.lst + PhiUSIIL TRAIN (~50/50).",
    }
    joblib.dump(bundle, V3_MODEL_PATH, compress=3)
    v3_sha = hashlib.sha256(V3_MODEL_PATH.read_bytes()).hexdigest()

    v3_cfg = {
        "version": "hybrid-v3",
        "model_version": bundle["version"],
        "model_sha256": v3_sha,
        "derived_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "use_subdomain_cap": False,
        "selected_variant": None,
        "cut_points": global_pair,
        "threshold_variants": {
            "a_global": global_pair,
            "b_per_group": per_group_pairs,
        },
        "method": {
            "a_global": "Single (low, high) = 70th / 95th percentile of ALL train OOF legitimate scores.",
            "b_per_group": "Separate (low, high) = 70th / 95th percentile of train OOF legitimate scores within each group (group_d_homepage, group_d_path, group_c).",
            "selection": "Model selected strictly by 5-fold StratifiedGroupKFold CV PR-AUC on train split. Threshold variant choice deferred to user.",
        },
        "train_oof_check": {
            "a_global": oof_eval_a["overall"],
            "b_per_group": oof_eval_b["overall"],
        },
    }
    V3_CONFIG_PATH.write_text(json.dumps(v3_cfg, indent=2) + "\n", encoding="utf-8")
    cfg_sha = hashlib.sha256(V3_CONFIG_PATH.read_bytes()).hexdigest()

    # Named real site scores (no test split touched)
    from src.hybrid import assess as hybrid_assess
    named_urls = [
        "https://www.google.com",
        "https://docs.python.org",
        "https://en.wikipedia.org",
        "https://github.com",
        "https://www.detik.com",
        "https://news.detik.com",
        "https://www.kompas.com",
        "https://www.blibli.com",
        "https://www.traveloka.com",
        "https://mail.google.com",
        "https://ibank.klikbca.com",
    ]
    named_scores = {}
    for nu in named_urls:
        c = canonicalize_url(nu)
        f = extract_v2_features(c)
        f["host_for_ngram"] = c["host_for_ngram"]
        f["path_for_ngram"] = c["path_for_ngram"]
        Xn = pd.DataFrame([f])[winner_cols]
        if "tld" in Xn:
            Xn["tld"] = Xn["tld"].astype(str)
        sc = float(winner_pipe.predict_proba(Xn)[0, 1])
        tg_name = _single_threshold_group(c)
        gp = per_group_pairs[tg_name]
        ha_a = hybrid_assess(nu, bundle=bundle, config={**v3_cfg, "cut_points": global_pair})
        ha_b = hybrid_assess(nu, bundle=bundle, config={**v3_cfg, "cut_points": gp})
        named_scores[nu] = {
            "score": round(sc, 4),
            "threshold_group": tg_name,
            "raw_tier_a_global": "High" if sc >= global_pair["high"] else ("Low" if sc < global_pair["low"] else "Medium"),
            "raw_tier_b_per_group": "High" if sc >= gp["high"] else ("Low" if sc < gp["low"] else "Medium"),
            "hybrid_v3_tier_a": ha_a.tier,
            "hybrid_v3_tier_b": ha_b.tier,
            "group": c["group"],
        }

    # 30 worst OOF errors per class (defanged, TRAIN only)
    leg_idx = np.where(y == 0)[0]
    phi_idx = np.where(y == 1)[0]
    worst_leg = leg_idx[np.argsort(-winner_oof[leg_idx])[:30]]
    worst_phi = phi_idx[np.argsort(winner_oof[phi_idx])[:30]]
    errors = {
        "worst_legit_30": [
            {
                "url_defanged": defang(df["url"].iloc[i]),
                "score": round(float(winner_oof[i]), 4),
                "source": df["source"].iloc[i],
                "group": df["group"].iloc[i],
                "threshold_group": str(tg_train[i]),
                "tier_a_global": str(oof_tiers_a[i]),
                "tier_b_per_group": str(oof_tiers_b[i]),
                "platform": df["platform"].iloc[i],
            }
            for i in worst_leg
        ],
        "worst_phishing_30": [
            {
                "url_defanged": defang(df["url"].iloc[i]),
                "score": round(float(winner_oof[i]), 4),
                "source": df["source"].iloc[i],
                "group": df["group"].iloc[i],
                "threshold_group": str(tg_train[i]),
                "tier_a_global": str(oof_tiers_a[i]),
                "tier_b_per_group": str(oof_tiers_b[i]),
                "platform": df["platform"].iloc[i],
            }
            for i in worst_phi
        ],
    }
    V3_ERRORS_PATH.write_text(json.dumps(errors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    train_report = {
        "n_train": int(len(df)),
        "n_jobs": N_JOBS,
        "models_comparison": results,
        "winner": winner_name,
        "winner_sha256": v3_sha,
        "config_sha256": cfg_sha,
        "threshold_variants": v3_cfg["threshold_variants"],
        "winner_oof_eval": {
            "a_global": oof_eval_a,
            "b_per_group": oof_eval_b,
        },
        "cross_source_train_only": cross_src,
        "named_site_scores_raw_model": named_scores,
        "winner_top30_features": top30,
        "test_split_touched": False,
    }
    V3_TRAIN_REPORT.write_text(json.dumps(train_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TRAIN COMPLETE: winner={winner_name}, test_split_touched=False ===", flush=True)
    print(json.dumps({"winner": winner_name, "winner_sha256": v3_sha, "config_sha256": cfg_sha,
                      "cross_source_train_only": cross_src, "winner_top30_features": top30}, indent=2), flush=True)


def cmd_eval_test() -> None:
    if V3_TEST_LOCK.exists():
        sys.exit(f"v3 test evaluation already locked: {V3_TEST_LOCK.read_text().strip()}")
    v3_sha = hashlib.sha256(V3_MODEL_PATH.read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256(V3_CONFIG_PATH.read_bytes()).hexdigest()
    cfg = json.loads(V3_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["model_sha256"] == v3_sha, "Model SHA-256 mismatch!"
    bundle = joblib.load(V3_MODEL_PATH)
    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    global_pair = cfg["threshold_variants"]["a_global"]
    per_group_pairs = cfg["threshold_variants"]["b_per_group"]

    df_all = pd.read_csv(DATA_CSV, keep_default_na=False)
    df_te = df_all[df_all["split"] == "test"].reset_index(drop=True)
    X_te = _extract_matrix(df_te)[cols]
    if "tld" in X_te.columns:
        X_te["tld"] = X_te["tld"].astype(str)
    y_te = df_te["is_phishing"].to_numpy(dtype=int)
    tg_te = _threshold_group_arr(df_te)
    s_te = pipe.predict_proba(X_te)[:, 1]

    V3_TEST_LOCK.write_text(
        f"evaluated {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        f"with {cfg['version']} / {bundle['version']} "
        f"model_sha256={v3_sha} config_sha256={cfg_sha}\n",
        encoding="utf-8",
    )
    te_tiers_a = _apply_global(s_te, global_pair)
    te_tiers_b = _apply_per_group(s_te, tg_te, per_group_pairs)
    report = {
        "n_test": int(len(df_te)),
        "model_version": bundle["version"],
        "model_sha256": v3_sha,
        "config_sha256": cfg_sha,
        "pr_auc": round(float(average_precision_score(y_te, s_te)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, s_te)), 4),
        "a_global": _full_eval_tiers(df_te, y_te, te_tiers_a),
        "b_per_group": _full_eval_tiers(df_te, y_te, te_tiers_b),
    }
    V3_TEST_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["train"]:
        cmd_train()
    elif cmd == ["eval-test"]:
        cmd_eval_test()
    else:
        sys.exit("usage: python src/phase2_train_v3.py train | eval-test")
