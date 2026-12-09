"""Schizophrenia PFC & PBMC Transcriptomic Pipeline (v4: IPW + Dual-Cohort + Linear Benchmarks)."""
import json
import os
import re
import shutil
import subprocess
import time
import warnings
from collections import Counter

import GEOparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

for cat in (FutureWarning, ConvergenceWarning, UserWarning):
    warnings.filterwarnings("ignore", category=cat)

# ==============================================================================
# Configuration
# ==============================================================================
QUICK = globals().get("QUICK", os.environ.get("QUICK", "1") == "1")
SEED = 42
OUT, GEO_DIR, CEL_DIR, RMA_DIR = "/content/out_v4", "/content/geo", "/content/cel", "/content/rma"
DATASETS = ["GSE17612", "GSE53987", "GSE21138", "GSE27383"]
MODEL_NAMES = ["GA_SVM_Single", "GA_SVM_Ensemble", "L2_Ridge", "ElasticNet"]
C_GRIDS = {
    "GA": [0.005, 0.01, 0.02, 0.05, 0.1],
    "L2_Ridge": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
    "ElasticNet": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0],
}
CFG = dict(
    QUICK=bool(QUICK), SEED=SEED, MIN_FEAT=5, MAX_FEAT=20,
    LAMBDA=0.05, ALPHA_SD=0.25, ALPHA_CONF=0.15,
    K_GENE=50 if QUICK else 150, R=1 if QUICK else 5,
    POP=12 if QUICK else 36, GENS=5 if QUICK else 25,
    BOOT=200 if QUICK else 2000, NULL_SETS=10 if QUICK else 100,
)

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for d in (OUT, GEO_DIR, CEL_DIR, RMA_DIR):
    os.makedirs(d, exist_ok=True)
LOG_PATH = os.path.join(OUT, "run_log.txt")


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


with open(os.path.join(OUT, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CFG, f, indent=2)
log(f"Starting v4 pipeline | QUICK={CFG['QUICK']} | Config={CFG}")


# ==============================================================================
# Statistical & Preprocessing Helpers
# ==============================================================================
def safe_auc(y_true, y_score, sample_weight=None) -> float:
    y_true = np.asarray(y_true)
    return 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, y_score, sample_weight=sample_weight))


def boot_auc_ci(y_true, y_score, n_boot=CFG["BOOT"], seed=SEED):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    auc_obs = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    aucs = [
        roc_auc_score(y_true[idx], y_score[idx])
        for idx in (
            np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
            for _ in range(n_boot)
        )
    ]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auc_obs, float(lo), float(hi)


def cohens_d(x1, x0) -> float:
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return 0.0 if sp == 0 else float((np.mean(x1) - np.mean(x0)) / sp)


def parse_numeric(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() == 0 and s.dropna().shape[0] > 0:
        num2 = pd.to_numeric(s.astype(str).str.extract(r"([-+]?\d*\.?\d+)", expand=False), errors="coerce")
        if num2.notna().sum() > 0:
            return num2
    return num


def match_col(cols, pattern):
    return sorted([c for c in cols if re.search(pattern, re.sub(r"[_]+", " ", str(c).lower()).strip())], key=lambda x: len(str(x)))


def zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=0)) / df.std(axis=0, ddof=0).replace(0, 1.0)


def compute_singscore(expr_df: pd.DataFrame, pw_idx_map: dict) -> pd.DataFrame:
    vals = expr_df.values
    n_s, n_g = vals.shape
    ranks = np.apply_along_axis(lambda r: stats.rankdata(r, method="average"), 1, vals)
    mid = (n_g + 1.0) / 2.0
    pws = list(pw_idx_map.keys())
    scores = np.column_stack([
        (ranks[:, pw_idx_map[pw]].mean(axis=1) - mid) / max(n_g - len(pw_idx_map[pw]), 1)
        for pw in pws
    ])
    return pd.DataFrame(scores, index=expr_df.index, columns=pws)


def compute_ipw(y_vec: np.ndarray, pheno_df: pd.DataFrame, covs=("age", "sex", "pH", "PMI")) -> np.ndarray:
    """Within-cohort stabilized IPW to neutralize postmortem/demographic confounding."""
    y_vec = np.asarray(y_vec, int)
    n = len(y_vec)
    cols = [
        (pheno_df[c].values.astype(float) - pheno_df[c].mean()) / pheno_df[c].std()
        for c in covs
        if c in pheno_df.columns and pheno_df[c].std() > 1e-8 and not pheno_df[c].isna().any()
    ]
    if not cols or len(np.unique(y_vec)) < 2:
        w = np.ones(n, float)
    else:
        lr = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(np.column_stack(cols), y_vec)
        p_hat = np.clip(lr.predict_proba(np.column_stack(cols))[:, 1], 0.05, 0.95)
        p_bar = float(np.mean(y_vec))
        w = np.clip(np.where(y_vec == 1, p_bar / p_hat, (1.0 - p_bar) / (1.0 - p_hat)), 0.25, 4.0)
    for cls in (1, 0):
        msk = y_vec == cls
        if msk.sum() > 0:
            w[msk] *= (n / 2.0) / np.sum(w[msk])
    return w


def fit_logit_safe(y_vec, X_df):
    covs = [c for c in X_df.columns if c not in ("const", "score_z")]
    try:
        res = sm.Logit(y_vec, X_df).fit(disp=False, maxiter=200)
        if not res.mle_retvals.get("converged", True):
            raise RuntimeError("not converged")
        ci = res.conf_int().loc["score_z"]
        return dict(method="MLE_Logit", covariates=covs, or_score_z=float(np.exp(res.params["score_z"])),
                    or_ci_low=float(np.exp(ci[0])), or_ci_high=float(np.exp(ci[1])), p_value=float(res.pvalues["score_z"]), note="converged")
    except Exception as exc:
        try:
            res_r = sm.Logit(y_vec, X_df).fit_regularized(alpha=0.1, disp=False)
            return dict(method="Regularized_Logit", covariates=covs, or_score_z=float(np.exp(res_r.params["score_z"])),
                        or_ci_low=None, or_ci_high=None, p_value=None, note=f"regularized: {exc}")
        except Exception:
            res_s = sm.Logit(y_vec, X_df[["const", "score_z"]]).fit(disp=False)
            ci = res_s.conf_int().loc["score_z"]
            return dict(method="Score_Only_Logit", covariates=[], or_score_z=float(np.exp(res_s.params["score_z"])),
                        or_ci_low=float(np.exp(ci[0])), or_ci_high=float(np.exp(ci[1])), p_value=float(res_s.pvalues["score_z"]), note="score-only")


def make_linear_clf(model_type: str, c_val: float):
    if model_type == "L2_Ridge":
        return LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000, random_state=SEED)
    try:
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=c_val, tol=1e-3, max_iter=1000, random_state=SEED)
    except TypeError:
        return LogisticRegression(solver="saga", l1_ratio=0.5, C=c_val, tol=1e-3, max_iter=1000, random_state=SEED)


# ==============================================================================
# A. GEO Metadata, Pre-RMA Filtering & affy::justRMA
# ==============================================================================
def prepare_cel_rma(gse_id: str, gsm_list: list, rma_name: str = None) -> pd.DataFrame:
    rma_csv = os.path.join(RMA_DIR, rma_name or f"rma_{gse_id}.csv")
    if os.path.exists(rma_csv):
        log(f"{gse_id}: using cached RMA {rma_csv}")
        df_rma = pd.read_csv(rma_csv, index_col=0)
        if all(g in df_rma.columns for g in gsm_list):
            return df_rma[gsm_list]

    cel_dir = os.path.join(CEL_DIR, gse_id)
    os.makedirs(cel_dir, exist_ok=True)
    tar_path = os.path.join(cel_dir, f"{gse_id}_RAW.tar")
    if not os.path.exists(tar_path) or os.path.getsize(tar_path) < 10000:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse_id[:-3]}nnn/{gse_id}/suppl/{gse_id}_RAW.tar"
        log(f"{gse_id}: downloading {url}")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", tar_path, url], check=True)
    subprocess.run(["tar", "-xf", tar_path, "-C", cel_dir], check=True)

    gsm_to_cel = {}
    for root, _, files in os.walk(cel_dir):
        for fn in sorted(files):
            if re.search(r"\.cel(\.gz)?$", fn, re.I):
                m = re.search(r"(GSM\d+)", fn)
                if m and m.group(1) not in gsm_to_cel:
                    gsm_to_cel[m.group(1)] = os.path.join(root, fn)

    manifest = os.path.join(OUT, f"manifest_{gse_id}.csv")
    pd.DataFrame({"gsm": gsm_list, "cel_path": [gsm_to_cel[g] for g in gsm_list]}).to_csv(manifest, index=False)
    res = subprocess.run(["Rscript", "/content/rma_preprocess.R", manifest, rma_csv], capture_output=True, text=True, check=True)
    for line in res.stdout.strip().splitlines():
        log(f"[{gse_id} R] {line}")
    return pd.read_csv(rma_csv, index_col=0)[gsm_list]


def parse_pheno_and_labels(gse, gse_id: str):
    rows = []
    for gsm_id in sorted(gse.gsms.keys()):
        meta = gse.gsms[gsm_id].metadata
        row = {"gsm": gsm_id, "title": " | ".join(meta.get("title", [])), "source_name_ch1": " | ".join(meta.get("source_name_ch1", []))}
        for idx, item in enumerate(meta.get("characteristics_ch1", []), 1):
            if ":" in item:
                k, v = [x.strip() for x in item.split(":", 1)]
                row[k] = f"{row[k]}; {v}" if (k in row and row[k] != v) else v
            else:
                row[f"char_unkeyed_{idx}"] = item.strip()
        row["characteristics_all"] = " | ".join(meta.get("characteristics_ch1", []))
        rows.append(row)
    raw_df = pd.DataFrame(rows).set_index("gsm")

    diag_cols = match_col(raw_df.columns, r"diagnos|disease|disorder|status" if gse_id == "GSE53987" else r"diagnos|disease")
    kept, labels = [], []
    for gsm_id, srow in raw_df.iterrows():
        full_txt = " ".join(str(v) for v in srow.values if pd.notna(v)).lower()
        if gse_id == "GSE53987":
            if not (re.search(r"prefrontal|\bpfc\b|ba46|dlpfc", full_txt) and not re.search(r"hippocamp|striat", full_txt)):
                continue
        d_txt = " ".join(str(srow[c]) for c in diag_cols if pd.notna(srow[c])).lower() if diag_cols else full_txt
        if gse_id == "GSE53987" and re.search(r"bipolar|depress|\bmdd\b", d_txt):
            continue
        has_scz = "schizo" in d_txt or (gse_id != "GSE53987" and not diag_cols and "schizo" in full_txt)
        has_ctrl = any(t in d_txt for t in ("control", "normal", "healthy"))
        if not (has_scz or has_ctrl) and gse_id != "GSE53987":
            has_scz, has_ctrl = "schizo" in full_txt, any(t in full_txt for t in ("control", "normal", "healthy"))
        if has_scz != has_ctrl:
            kept.append(gsm_id)
            labels.append(1 if has_scz else 0)
        elif gse_id != "GSE53987":
            raise ValueError(f"Ambiguous diagnosis in {gse_id}: {gsm_id}")

    raw_df = raw_df.loc[kept].copy()
    raw_df.to_csv(os.path.join(OUT, f"phenotype_raw_{gse_id}.csv"))
    clean_df = pd.DataFrame({"diagnosis": labels}, index=raw_df.index)
    cov_pats = {"age": r"\bage\b", "sex": r"sex|gender", "pH": r"\bph\b", "PMI": r"pmi|post.?mortem", "RIN": r"\brin\b",
                "illness_duration": r"duration|doi|stage|illness", "medication": r"medicat|antipsych|drug|naive", "clinical_status": r"status|acute|remit|psychotic"}
    char_cols = [c for c in raw_df.columns if c not in ("title", "source_name_ch1", "characteristics_all")]
    all_cols = [c for c in raw_df.columns if c != "characteristics_all"]

    for col, pat in cov_pats.items():
        m = match_col(char_cols, pat) or (match_col(all_cols, pat) if col in ("clinical_status", "medication", "illness_duration") else [])
        if not m:
            continue
        if col in ("age", "pH", "PMI", "RIN"):
            vals = parse_numeric(raw_df[m[0]])
            if vals.notna().sum() > 0:
                clean_df[col] = vals.fillna(float(vals.median()))
        elif col == "sex":
            s_ser = pd.Series([1.0 if (v in ("m", "male", "1", "man") or v.startswith("male")) else (0.0 if (v in ("f", "female", "0", "woman") or v.startswith("female")) else np.nan)
                               for v in raw_df[m[0]].astype(str).str.strip().str.lower()], index=raw_df.index)
            if s_ser.notna().sum() > 0:
                clean_df["sex"] = s_ser.fillna(float(s_ser.mode().iloc[0]))
        else:
            clean_df[col] = raw_df[m[0]].astype(str) if len(m) == 1 else raw_df[m].astype(str).agg(" | ".join, axis=1)

    if gse_id == "GSE27383":
        clean_df["raw_text_all"] = raw_df["title"].astype(str) + " | " + raw_df["source_name_ch1"].astype(str) + " | " + raw_df["characteristics_all"].astype(str)
    clean_df.to_csv(os.path.join(OUT, f"phenotype_clean_{gse_id}.csv"))
    return clean_df


gse_objs, expr_raw, pheno_clean, qc_summary = {}, {}, {}, {}
for gse_id in DATASETS:
    gse = GEOparse.get_GEO(geo=gse_id, destdir=GEO_DIR, silent=True)
    gse_objs[gse_id] = gse
    clean_df = parse_pheno_and_labels(gse, gse_id)
    pheno_clean[gse_id] = clean_df
    expr = prepare_cel_rma(gse_id, list(clean_df.index), "rma_GSE53987_pfc.csv" if gse_id == "GSE53987" else None)
    expr_raw[gse_id] = expr
    qc_entry = {"normalization": "affy::justRMA", "n_samples": int(expr.shape[1]), "n_probes": int(expr.shape[0]),
                "n_cases": int((clean_df["diagnosis"] == 1).sum()), "n_controls": int((clean_df["diagnosis"] == 0).sum()),
                "median_rma_log2": float(np.nanmedian(expr.values)), "q99_rma_log2": float(np.nanpercentile(expr.values, 99))}
    if "pH" in clean_df.columns:
        y_t = clean_df["diagnosis"].values
        qc_entry["neg_pH_auc_unweighted"] = safe_auc(y_t, -clean_df["pH"].values)
        qc_entry["neg_pH_auc_ipw_weighted"] = safe_auc(y_t, -clean_df["pH"].values, compute_ipw(y_t, clean_df))
    qc_summary[gse_id] = qc_entry
    log(f"{gse_id} QC: n={qc_entry['n_samples']} (case={qc_entry['n_cases']}, ctrl={qc_entry['n_controls']})")


# ==============================================================================
# B. Clean Brain Coding Universe & Curated CNS MSigDB Pathways
# ==============================================================================
gpl_tbl = gse_objs["GSE17612"].gpls["GPL570"].table.copy()
sym_col = "Gene Symbol" if "Gene Symbol" in gpl_tbl.columns else match_col(gpl_tbl.columns, r"symbol")[0]
gpl_tbl["ID"] = gpl_tbl["ID"].astype(str).str.strip()
gpl_tbl[sym_col] = gpl_tbl[sym_col].astype(str).str.strip()
valid_map = gpl_tbl[(gpl_tbl[sym_col] != "") & (~gpl_tbl[sym_col].isin(["nan", "---"])) & (~gpl_tbl[sym_col].str.contains("///", regex=False))][["ID", sym_col]].drop_duplicates("ID")
probe_to_gene = dict(zip(valid_map["ID"], valid_map[sym_col]))

expr_gene = {}
for gse_id in DATASETS:
    df = expr_raw[gse_id].copy()
    df.index = df.index.astype(str).str.strip()
    df = df.loc[[p for p in df.index if p in probe_to_gene]].copy()
    df["__g__"] = [probe_to_gene[p] for p in df.index]
    df["__m__"] = df.drop(columns=["__g__"]).mean(axis=1)
    expr_gene[gse_id] = df.sort_values("__m__", ascending=False).drop_duplicates("__g__").set_index("__g__").drop(columns=["__m__"])

common_genes = sorted(set.intersection(*(set(expr_gene[g].index) for g in DATASETS)))
noise_pat = re.compile(r"^(LOC\d+|LINC\d+|RP\d+-|AC\d+\.\d+|AL\d+\.\d+|AP\d+\.\d+|CT[A-D]-|FLJ\d+|DKFZp|OR\d+[A-Z]|MIR\d+|SNOR|RNU\d+|RN7S)|-AS\d*$|-IT\d*$")
ann_genes = [g for g in common_genes if not noise_pat.search(g)]
mat17 = expr_gene["GSE17612"].loc[ann_genes]
mat17_e = mat17.loc[mat17.mean(axis=1) >= 5.5]
iqr17 = mat17_e.quantile(0.75, axis=1) - mat17_e.quantile(0.25, axis=1)
iqr_cut = float(np.percentile(iqr17.values, 25))
clean_genes = sorted(iqr17[iqr17 >= iqr_cut].index.tolist())

cns_csv = os.path.join(OUT, "cns_msigdb_raw.csv")
subprocess.run(["Rscript", "/content/export_cns_sets_v4.R", cns_csv], check=True)
cns_df = pd.read_csv(cns_csv)
clean_set, g2i = set(clean_genes), {g: i for i, g in enumerate(clean_genes)}
raw_pws = {pw: set(grp["gene"].astype(str)) & clean_set for pw, grp in cns_df.groupby("pathway") if 15 <= len(set(grp["gene"].astype(str)) & clean_set) <= 200}

prio = {"HALLMARK_": 0, "KEGG_": 1, "REACTOME_": 2, "WP_": 3}
sorted_pws = sorted(raw_pws, key=lambda n: (next((v for k, v in prio.items() if n.startswith(k)), 4), len(raw_pws[n]), n))
kept_pws, kept_sets = [], []
for nm in sorted_pws:
    s = raw_pws[nm]
    if not any(len(s & sp) / len(s | sp) >= 0.70 for sp in kept_sets):
        kept_pws.append(nm)
        kept_sets.append(s)
    if len(kept_pws) >= 200:
        break
pw_names = sorted(kept_pws)
pw_idx_map = {pw: sorted([g2i[g] for g in raw_pws[pw]]) for pw in pw_names}
log(f"Clean genes={len(clean_genes)}, Curated CNS pathways={len(pw_names)}")

qc_summary["clean_universe"] = {"common_genes_4cohorts": len(common_genes), "clean_brain_genes": len(clean_genes), "cns_pathways_dedup_kept": len(pw_names)}
with open(os.path.join(OUT, "qc_summary_v4.json"), "w", encoding="utf-8") as f:
    json.dump(qc_summary, f, indent=2)

expr_clean_raw, expr_clean_z, sing_raw, sing_z = {}, {}, {}, {}
for gse_id in DATASETS:
    mat = expr_gene[gse_id].loc[clean_genes].T.loc[pheno_clean[gse_id].index]
    expr_clean_raw[gse_id], expr_clean_z[gse_id] = mat, zscore_df(mat)
    sing_raw[gse_id] = compute_singscore(mat, pw_idx_map)
    sing_z[gse_id] = zscore_df(sing_raw[gse_id])

for gid in ("GSE17612", "GSE53987"):
    expr_clean_raw[gid].T.to_csv(os.path.join(OUT, f"clean_expr_{gid}.csv"))


# ==============================================================================
# C. Outer Folds, Within-Cohort IPW & limma_ipw_v4.R
# ==============================================================================
def prepare_folds_and_pools(cohorts: list, mode: str):
    ph_disc = pd.concat([pheno_clean[c].assign(cohort=c) for c in cohorts], axis=0)
    y_disc = ph_disc["diagnosis"].values.astype(int)
    strat = (ph_disc["cohort"] + "_" + ph_disc["diagnosis"].astype(str)).values if len(cohorts) > 1 else y_disc
    folds, split_rows = [], []

    for r in range(CFG["R"]):
        for f, (tr_i, va_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(np.zeros(len(y_disc)), strat)):
            fk, tr_df = f"r{r}_f{f}", ph_disc.iloc[tr_i]
            w_tr = np.ones(len(tr_i), float)
            for c in cohorts:
                m = (tr_df["cohort"] == c).values
                w_tr[m] = compute_ipw(tr_df.loc[m, "diagnosis"].values, tr_df.loc[m])
            folds.append({"fk": fk, "r": r, "f": f, "tr_i": tr_i, "va_i": va_i, "w_tr": w_tr})
            for pos, idx_s in enumerate(tr_i):
                split_rows.append({"fold_key": fk, "cohort": ph_disc.iloc[idx_s]["cohort"], "gsm": ph_disc.index[idx_s], "ipw_weight": float(w_tr[pos])})

    w_full = np.concatenate([compute_ipw(pheno_clean[c]["diagnosis"].values, pheno_clean[c]) for c in cohorts])
    for pos, gsm in enumerate(ph_disc.index):
        split_rows.append({"fold_key": "FULL", "cohort": ph_disc.iloc[pos]["cohort"], "gsm": gsm, "ipw_weight": float(w_full[pos])})

    splits_csv = os.path.join(OUT, f"splits_{mode}_v4.csv")
    pools_csv = os.path.join(OUT, f"limma_pools_{mode}_v4.csv")
    pd.DataFrame(split_rows).to_csv(splits_csv, index=False)

    cmd = ["Rscript", "/content/limma_ipw_v4.R", mode]
    for c in cohorts:
        cmd.extend([os.path.join(OUT, f"clean_expr_{c}.csv"), os.path.join(OUT, f"phenotype_clean_{c}.csv")])
    cmd.extend([splits_csv, str(CFG["K_GENE"]), pools_csv])
    subprocess.run(cmd, check=True)
    return ph_disc, strat, folds, w_full, pd.read_csv(pools_csv)


ph_s, strat_s, folds_s, w_s_full, pools_s_df = prepare_folds_and_pools(["GSE17612"], "single")
ph_d, strat_d, folds_d, w_d_full, pools_d_df = prepare_folds_and_pools(["GSE17612", "GSE53987"], "dual")


# ==============================================================================
# D. GA-SVM & Linear Benchmark Training
# ==============================================================================
def eval_ga_candidates(pre_splits, X_tr_std, y_tr, w_tr, conf_z, mask, c_val, n_feat):
    cols = mask == 1
    aucs = [
        safe_auc(y_va, SVC(kernel="linear", C=c_val, tol=1e-3, random_state=SEED).fit(Xs_tr[:, cols], y_s, sample_weight=w_s).decision_function(Xs_va[:, cols]), w_va)
        for Xs_tr, y_s, w_s, Xs_va, y_va, w_va in pre_splits
    ]
    mean_auc, sd_auc = float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    pen = CFG["LAMBDA"] * ((int(mask.sum()) - CFG["MIN_FEAT"]) / float(max(CFG["MAX_FEAT"] - CFG["MIN_FEAT"], 1)))
    conf_r = 0.0
    if conf_z:
        sc = SVC(kernel="linear", C=c_val, tol=1e-3, random_state=SEED).fit(X_tr_std[:, cols], y_tr, sample_weight=w_tr).decision_function(X_tr_std[:, cols])
        if np.std(sc) > 1e-8:
            sc_z = (sc - np.mean(sc)) / np.std(sc)
            conf_r = max(abs(float(np.dot(sc_z, cz) / len(sc_z))) for cz in conf_z)
    return mean_auc - CFG["ALPHA_SD"] * sd_auc - pen - CFG["ALPHA_CONF"] * conf_r


def run_ga_svm_v4(X_tr, y_tr, w_tr, strat_tr, ph_tr_df, fold_seed):
    n_f, rng = X_tr.shape[1], np.random.default_rng(fold_seed)
    chrom_len = n_f + 3
    X_tr_std = StandardScaler().fit_transform(X_tr)
    conf_z = [(ph_tr_df[c].values.astype(float) - ph_tr_df[c].mean()) / ph_tr_df[c].std()
              for c in ("pH", "PMI") if c in ph_tr_df.columns and ph_tr_df[c].std() > 1e-8]

    def decode_c(bits):
        return C_GRIDS["GA"][(int(bits[0]) * 4 + int(bits[1]) * 2 + int(bits[2])) % len(C_GRIDS["GA"])]

    pop = []
    for _ in range(CFG["POP"]):
        ch = np.zeros(chrom_len, np.uint8)
        ch[rng.choice(n_f, int(rng.integers(min(CFG["MIN_FEAT"], n_f), min(15, n_f, CFG["MAX_FEAT"]) + 1)), False)] = 1
        ch[n_f:] = rng.integers(0, 2, 3, np.uint8)
        pop.append(ch)

    last_fits = np.zeros(CFG["POP"])
    for gen in range(CFG["GENS"]):
        splits = list(StratifiedKFold(5, shuffle=True, random_state=fold_seed * 1000 + gen).split(X_tr, strat_tr))
        pre = [(StandardScaler().fit(X_tr[ti]).transform(X_tr[ti]), y_tr[ti], w_tr[ti],
                StandardScaler().fit(X_tr[ti]).transform(X_tr[vi]), y_tr[vi], w_tr[vi]) for ti, vi in splits]
        cache = {}
        fits = np.array([
            cache.setdefault((ch[:n_f].tobytes(), decode_c(ch[n_f:])),
                             -1.0 if not (CFG["MIN_FEAT"] <= int(ch[:n_f].sum()) <= CFG["MAX_FEAT"])
                             else eval_ga_candidates(pre, X_tr_std, y_tr, w_tr, conf_z, ch[:n_f], decode_c(ch[n_f:]), n_f))
            for ch in pop
        ])
        last_fits = fits
        if gen == CFG["GENS"] - 1:
            break
        order = np.argsort(fits)[::-1]
        next_pop = [pop[order[0]].copy(), pop[order[1]].copy()]
        while len(next_pop) < CFG["POP"]:
            p1, p2 = [pop[c[np.argmax(fits[c])]].copy() for c in (rng.choice(CFG["POP"], min(3, CFG["POP"]), False), rng.choice(CFG["POP"], min(3, CFG["POP"]), False))]
            cx = rng.random(chrom_len) < 0.5
            kids = (np.where(cx, p1, p2), np.where(cx, p2, p1)) if rng.random() < 0.8 else (p1.copy(), p2.copy())
            for ch in kids:
                ch[:n_f] ^= (rng.random(n_f) < 1.0 / n_f).astype(np.uint8)
                ch[n_f:] ^= (rng.random(3) < 0.15).astype(np.uint8)
                ones, zeros = np.where(ch[:n_f] == 1)[0], np.where(ch[:n_f] == 0)[0]
                if len(ones) > CFG["MAX_FEAT"]:
                    ch[rng.choice(ones, len(ones) - CFG["MAX_FEAT"], False)] = 0
                elif len(ones) < CFG["MIN_FEAT"]:
                    ch[rng.choice(zeros, CFG["MIN_FEAT"] - len(ones), False)] = 1
                next_pop.append(ch)
                if len(next_pop) >= CFG["POP"]:
                    break
        pop = next_pop

    seen, cands = set(), []
    for idx in np.argsort(last_fits)[::-1]:
        key = (pop[idx][:n_f].tobytes(), decode_c(pop[idx][n_f:]))
        if key not in seen:
            seen.add(key)
            cands.append(pop[idx].copy())
        if len(cands) >= 5:
            break

    rob_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=fold_seed + 999).split(X_tr, strat_tr))
    rob_pre = [(StandardScaler().fit(X_tr[ti]).transform(X_tr[ti]), y_tr[ti], w_tr[ti],
                StandardScaler().fit(X_tr[ti]).transform(X_tr[vi]), y_tr[vi], w_tr[vi]) for ti, vi in rob_splits]
    scores = [eval_ga_candidates(rob_pre, X_tr_std, y_tr, w_tr, conf_z, c[:n_f], decode_c(c[n_f:]), n_f) for c in cands]
    best = cands[int(np.argmax(scores))]
    return best[:n_f], decode_c(best[n_f:]), float(max(scores))


def fit_tuned_linear(X_tr, y_tr, w_tr, strat_tr, model_type: str, seed_offset: int):
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED + seed_offset).split(X_tr, strat_tr))
    best_c, best_auc = C_GRIDS[model_type][0], -np.inf
    for c_val in C_GRIDS[model_type]:
        aucs = []
        for ti, vi in splits:
            sc = StandardScaler().fit(X_tr[ti])
            clf = make_linear_clf(model_type, c_val).fit(sc.transform(X_tr[ti]), y_tr[ti], sample_weight=w_tr[ti])
            aucs.append(safe_auc(y_tr[vi], clf.decision_function(sc.transform(X_tr[vi])), w_tr[vi]))
        if np.mean(aucs) > best_auc:
            best_auc, best_c = float(np.mean(aucs)), c_val
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", make_linear_clf(model_type, best_c))])
    pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    return pipe, best_c


def eval_single_outer_fold(fk, r, f, X_tr_df, X_va_df, pool, y_tr, y_va, w_tr, strat_tr, ph_tr_sub):
    mask, c_ga, best_fit = run_ga_svm_v4(X_tr_df.values, y_tr, w_tr, strat_tr, ph_tr_sub, SEED + r * 100 + f)
    sel = [pool[i] for i in np.where(mask == 1)[0]]
    pipe_ga = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="linear", C=c_ga, random_state=SEED))]).fit(X_tr_df[sel].values, y_tr, svc__sample_weight=w_tr)
    tr_sc = pipe_ga.decision_function(X_tr_df[sel].values)
    ga_auc = safe_auc(y_va, pipe_ga.decision_function(X_va_df[sel].values))

    pipe_r, c_r = fit_tuned_linear(X_tr_df.values, y_tr, w_tr, strat_tr, "L2_Ridge", r * 10 + f)
    pipe_e, c_e = fit_tuned_linear(X_tr_df.values, y_tr, w_tr, strat_tr, "ElasticNet", r * 10 + f)
    r_auc, e_auc = safe_auc(y_va, pipe_r.decision_function(X_va_df.values)), safe_auc(y_va, pipe_e.decision_function(X_va_df.values))

    return dict(
        fk=fk, sel_feats=sel, c_ga=c_ga, ridge_auc=r_auc, enet_auc=e_auc, ga_outer_auc=ga_auc, c_ridge=c_r, c_enet=c_e,
        ensemble_entry={"sel_feats": sel, "pipe": pipe_ga, "tr_mean": float(np.mean(tr_sc)), "tr_sd": float(np.std(tr_sc)) if np.std(tr_sc) > 1e-8 else 1.0},
        fold_record={"r": r, "fold": f, "k_ga": len(sel), "ga_C": c_ga, "ga_inner_fit": best_fit, "ga_outer_auc": ga_auc,
                     "ridge_C": c_r, "ridge_outer_auc": r_auc, "enet_C": c_e, "enet_outer_auc": e_auc, "ga_features": ";".join(sel)},
    )


# ==============================================================================
# E. External Evaluation & Track Runner
# ==============================================================================
master_rows = []


def eval_external(ph_ext: pd.DataFrame, scores: dict, include_stage: bool = False):
    y_ext = ph_ext["diagnosis"].values.astype(int)
    covs = [c for c in ("age", "sex", "pH", "PMI") if c in ph_ext.columns]

    metrics = {}
    for m, sc in scores.items():
        auc, lo, hi = boot_auc_ci(y_ext, sc)
        pred = (sc >= 0).astype(int)
        X_lg = pd.DataFrame({"score_z": (sc - np.mean(sc)) / (np.std(sc) or 1.0)}, index=ph_ext.index)
        for c in covs:
            if np.std(ph_ext[c].values.astype(float)) > 1e-8:
                X_lg[c] = (ph_ext[c].values.astype(float) - ph_ext[c].mean()) / ph_ext[c].std()
        metrics[m] = {
            "auc": auc, "ci_low": lo, "ci_high": hi,
            "sensitivity_at_0": float(((pred == 1) & (y_ext == 1)).sum() / max((y_ext == 1).sum(), 1)),
            "specificity_at_0": float(((pred == 0) & (y_ext == 0)).sum() / max((y_ext == 0).sum(), 1)),
            "logistic_regression": fit_logit_safe(y_ext, sm.add_constant(X_lg, has_constant="add")),
        }

    male_sens = {}
    if "sex" in ph_ext.columns and (ph_ext["sex"] == 1).sum() > 5 and len(np.unique(y_ext[ph_ext["sex"] == 1])) == 2:
        msk = (ph_ext["sex"] == 1).values
        male_sens = {"n_total": int(msk.sum()), **{m: {"auc": a, "ci": [l, h]} for m, sc in scores.items() for a, l, h in [boot_auc_ci(y_ext[msk], sc[msk])]}}

    stage_rows, conf_rows = [], []
    if include_stage:
        if "illness_duration" in ph_ext.columns:
            cats = ph_ext["illness_duration"].astype(str).str.strip().str.lower()
            for st in ("short", "intermediate", "long"):
                st_c, st_k = (y_ext == 1) & cats.str.contains(st).values, (y_ext == 0) & cats.str.contains(st).values
                for cmp_m, c_msk in (("matched_controls", st_k), ("all_controls", y_ext == 0)):
                    if int(st_c.sum()) >= 2 and int(c_msk.sum()) >= 2:
                        sub = st_c | c_msk
                        row = {"stage": st, "comparison": cmp_m, "n_cases": int(st_c.sum()), "n_controls": int(c_msk.sum())}
                        for m, sc in scores.items():
                            row[f"{m}_auc"], row[f"{m}_ci_low"], row[f"{m}_ci_high"] = boot_auc_ci(y_ext[sub], sc[sub])
                        stage_rows.append(row)
        for cov in ("pH", "PMI", "age"):
            if cov in ph_ext.columns:
                for gname, msk in (("all", np.ones(len(y_ext), bool)), ("controls_only", y_ext == 0)):
                    rc = {"covariate": cov, "group": gname, "n": int(msk.sum())}
                    for m, sc in scores.items():
                        rho, pv = stats.spearmanr(sc[msk], ph_ext.loc[msk, cov].values)
                        rc[f"{m}_rho"], rc[f"{m}_p"] = float(rho), float(pv)
                    conf_rows.append(rc)
    return metrics, male_sens, stage_rows, conf_rows


def plot_roc(y_true, scores: dict, title: str, out_png: str, extra: tuple = None):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    if extra:
        fpr, tpr, _ = roc_curve(y_true, extra[1])
        ax.plot(fpr, tpr, lw=2, label=f"{extra[0]} (AUC={extra[2]:.3f})")
    for m, ls in zip(MODEL_NAMES, ["-", "-.", "--", ":"]):
        fpr, tpr, _ = roc_curve(y_true, scores[m])
        ax.plot(fpr, tpr, lw=1.9, linestyle=ls, label=f"{m} (AUC={roc_auc_score(y_true, scores[m]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set(xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Sensitivity)", title=title)
    ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def standardize_split(raw_map, cohorts, ph_df, tr_i, va_i, pool=None):
    comb = pd.concat([raw_map[c][pool] if pool else raw_map[c] for c in cohorts], axis=0)
    tr_df, va_df = comb.iloc[tr_i].copy(), comb.iloc[va_i].copy()
    if len(cohorts) == 1:
        mu, sd = tr_df.mean(axis=0), tr_df.std(axis=0, ddof=0).replace(0, 1.0)
        return (tr_df - mu) / sd, (va_df - mu) / sd
    tr_c, va_c = ph_df.iloc[tr_i]["cohort"].values, ph_df.iloc[va_i]["cohort"].values
    for ch in cohorts:
        mt, mv = tr_c == ch, va_c == ch
        mu, sd = tr_df.iloc[mt].mean(axis=0), tr_df.iloc[mt].std(axis=0, ddof=0).replace(0, 1.0)
        tr_df.iloc[mt] = (tr_df.iloc[mt] - mu) / sd
        if mv.sum() > 0:
            va_df.iloc[mv] = (va_df.iloc[mv] - mu) / sd
    return tr_df, va_df


def run_track_v4(track_name, cohorts, feat_type, folds_meta, ph_disc, strat_disc, w_full, pools_df):
    is_dual = len(cohorts) > 1
    log(f"================ Running Track {track_name} ================")
    y_disc = ph_disc["diagnosis"].values.astype(int)
    raw_map = sing_raw if feat_type == "pathway" else expr_clean_raw
    z_map = sing_z if feat_type == "pathway" else expr_clean_z
    universe = pw_names if feat_type == "pathway" else clean_genes

    jobs = []
    for fm in folds_meta:
        pool = pw_names if feat_type == "pathway" else pools_df.loc[pools_df["fold_key"] == fm["fk"], "gene"].tolist()
        X_tr_df, X_va_df = standardize_split(raw_map, cohorts, ph_disc, fm["tr_i"], fm["va_i"], None if feat_type == "pathway" else pool)
        jobs.append((fm["fk"], fm["r"], fm["f"], X_tr_df, X_va_df, pool, y_disc[fm["tr_i"]], y_disc[fm["va_i"]], fm["w_tr"], strat_disc[fm["tr_i"]], ph_disc.iloc[fm["tr_i"]]))

    results = Parallel(n_jobs=-1, backend="loky")(delayed(eval_single_outer_fold)(*j) for j in jobs)
    feat_counts = Counter(ft for res in results for ft in res["sel_feats"])
    folds_df = pd.DataFrame([r["fold_record"] for r in results])
    folds_df.to_csv(os.path.join(OUT, f"nested_cv_folds_{track_name}.csv"), index=False)

    freq_df = pd.DataFrame({"feature": universe, "count": [feat_counts[ft] for ft in universe], "freq": [feat_counts[ft] / len(results) for ft in universe]}).sort_values(["freq", "feature"], ascending=[False, True])
    freq_df.to_csv(os.path.join(OUT, f"feature_frequency_{track_name}.csv"), index=False)
    max_freq = float(freq_df["freq"].max())
    final_feats = (freq_df[freq_df["freq"] >= 0.30]["feature"].tolist() or freq_df.head(10)["feature"].tolist())
    if len(final_feats) < 5:
        final_feats = freq_df.head(10)["feature"].tolist()
    final_feats = final_feats[:20]
    final_C = sorted(Counter(r["c_ga"] for r in results).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    X_disc_df = pd.concat([z_map[c] for c in cohorts], axis=0)
    X_21_df, X_27_df = z_map["GSE21138"], z_map["GSE27383"]
    X_53_df = None if is_dual else z_map["GSE53987"]
    full_pool = pw_names if feat_type == "pathway" else pools_df.loc[pools_df["fold_key"] == "FULL", "gene"].tolist()

    pipe_ga = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="linear", C=final_C, random_state=SEED))]).fit(X_disc_df[final_feats].values, y_disc, svc__sample_weight=w_full)
    coef_ga = pipe_ga.named_steps["svc"].coef_[0]
    Xs = pipe_ga.named_steps["scaler"].transform(X_disc_df[final_feats].values)
    shap = np.mean(np.abs((Xs - Xs.mean(axis=0)) * coef_ga), axis=0)

    ph_27 = pheno_clean["GSE27383"]
    y_bl = ph_27["diagnosis"].values.astype(int)
    brain_eff = X_disc_df.loc[y_disc == 1, final_feats].mean() - X_disc_df.loc[y_disc == 0, final_feats].mean()
    blood_eff = X_27_df.loc[y_bl == 1, final_feats].mean() - X_27_df.loc[y_bl == 0, final_feats].mean()
    fmap = dict(zip(freq_df["feature"], freq_df["freq"]))
    pd.DataFrame({"feature": final_feats, "freq": [fmap[f] for f in final_feats], "coef": coef_ga, "mean_abs_shap": shap,
                  "brain_effect": [float(brain_eff[f]) for f in final_feats], "blood_effect": [float(blood_eff[f]) for f in final_feats]}
                 ).sort_values("mean_abs_shap", ascending=False).to_csv(os.path.join(OUT, f"final_model_{track_name}.csv"), index=False)

    pipe_ridge, c_ridge = fit_tuned_linear(X_disc_df[full_pool].values, y_disc, w_full, strat_disc, "L2_Ridge", 777)
    pipe_enet, c_enet = fit_tuned_linear(X_disc_df[full_pool].values, y_disc, w_full, strat_disc, "ElasticNet", 888)
    ens_models = [r["ensemble_entry"] for r in results]

    def score_all(X_df):
        ens = np.mean(np.vstack([(em["pipe"].decision_function(X_df[em["sel_feats"]].values) - em["tr_mean"]) / em["tr_sd"] for em in ens_models]), axis=0)
        return {"GA_SVM_Single": pipe_ga.decision_function(X_df[final_feats].values), "GA_SVM_Ensemble": ens,
                "L2_Ridge": pipe_ridge.decision_function(X_df[full_pool].values), "ElasticNet": pipe_enet.decision_function(X_df[full_pool].values)}

    # Aim 2
    ph_21 = pheno_clean["GSE21138"]
    sc21 = score_all(X_21_df)
    ext21, male21, st21, cf21 = eval_external(ph_21, sc21, include_stage=True)
    pd.DataFrame(st21).to_csv(os.path.join(OUT, f"aim2_stage_{track_name}.csv"), index=False)
    pd.DataFrame(cf21).to_csv(os.path.join(OUT, f"aim2_confound_{track_name}.csv"), index=False)
    ext53 = None if X_53_df is None else eval_external(pheno_clean["GSE53987"], score_all(X_53_df))[0]
    plot_roc(ph_21["diagnosis"].values, sc21, f"Aim 2 ({track_name}): GSE21138 (BA46, n=59)", os.path.join(OUT, f"roc_aim2_{track_name}.png"))

    ga_m, ga_sd = float(folds_df["ga_outer_auc"].mean()), float(folds_df["ga_outer_auc"].std(ddof=1))
    r_m, r_sd = float(folds_df["ridge_outer_auc"].mean()), float(folds_df["ridge_outer_auc"].std(ddof=1))
    e_m, e_sd = float(folds_df["enet_outer_auc"].mean()), float(folds_df["enet_outer_auc"].std(ddof=1))

    with open(os.path.join(OUT, f"aim2_metrics_{track_name}.json"), "w", encoding="utf-8") as f:
        json.dump({"track": track_name, "is_dual": is_dual, "nested_cv": {"n_folds": len(results), "ga_outer_auc_mean": ga_m, "ga_outer_auc_sd": ga_sd,
                   "max_feature_freq": max_freq, "final_n_features": len(final_feats), "final_C_ga": final_C, "ridge_outer_auc_mean": r_m,
                   "ridge_outer_auc_sd": r_sd, "full_ridge_C": c_ridge, "enet_outer_auc_mean": e_m, "enet_outer_auc_sd": e_sd, "full_enet_C": c_enet},
                   "gse21138": ext21, "gse21138_male_sensitivity": male21, "gse53987_zero_shot": ext53}, f, indent=2)

    # Aim 3
    sc27 = score_all(X_27_df)
    match_all = int(np.sum(np.sign(brain_eff.values) == np.sign(blood_eff.values)))
    binom_all = stats.binomtest(match_all, len(final_feats), 0.5, "greater")
    dir_sc = np.mean(X_27_df[final_feats].values * np.sign(brain_eff.values), axis=1)
    dir_auc, dir_lo, dir_hi = boot_auc_ci(y_bl, dir_sc)
    mw_dir = stats.mannwhitneyu(dir_sc[y_bl == 1], dir_sc[y_bl == 0], alternative="two-sided")
    dir27 = {m: dict(zip(("auc", "ci_low", "ci_high"), boot_auc_ci(y_bl, sc))) for m, sc in sc27.items()}

    def eval_blood(X_mat):
        aucs = [roc_auc_score(y_bl[vi], Pipeline([("s", StandardScaler()), ("c", SVC(kernel="linear", C=final_C, random_state=SEED))]).fit(X_mat[ti], y_bl[ti]).decision_function(X_mat[vi]))
                for ti, vi in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X_mat, y_bl)]
        return float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    obs_bl, obs_sd = eval_blood(X_27_df[final_feats].values)
    rng_n = np.random.default_rng(SEED)
    nulls = [eval_blood(X_27_df.values[:, rng_n.choice(X_27_df.shape[1], len(final_feats), False)])[0] for _ in range(CFG["NULL_SETS"])]
    emp_p = float((np.sum(np.array(nulls) >= obs_bl) + 1) / (CFG["NULL_SETS"] + 1))

    txt_bl = ph_27["raw_text_all"].str.lower() if "raw_text_all" in ph_27.columns else pd.Series("", index=ph_27.index)
    sub_rows = []
    for name, tok in (("Acute vs Control", "acute"), ("Remitted vs Control", "remit")):
        msk = (y_bl == 1) & txt_bl.str.contains(tok).values
        if msk.sum() >= 2:
            comb = msk | (y_bl == 0)
            a, l, h = boot_auc_ci(y_bl[comb], dir_sc[comb])
            sub_rows.append({"subgroup": name, "n_cases": int(msk.sum()), "n_controls": int((y_bl == 0).sum()), "dir_score_auc": a,
                             "ci_low": l, "ci_high": h, "cohens_d": cohens_d(dir_sc[msk], dir_sc[y_bl == 0]), "mw_p": float(stats.mannwhitneyu(dir_sc[msk], dir_sc[y_bl == 0]).pvalue)})
    sub_df = pd.DataFrame(sub_rows)
    if len(sub_df) > 0:
        sub_df["mw_p_fdr"] = multipletests(sub_df["mw_p"].values, method="fdr_bh")[1]
    sub_df.to_csv(os.path.join(OUT, f"aim3_subgroups_{track_name}.csv"), index=False)

    with open(os.path.join(OUT, f"aim3_metrics_{track_name}.json"), "w", encoding="utf-8") as f:
        json.dump({"track": track_name, "direction_match_all": {"matched": match_all, "total": len(final_feats), "binom_p": float(binom_all.pvalue)},
                   "directional_score": {"auc": dir_auc, "ci_low": dir_lo, "ci_high": dir_hi, "mann_whitney_p": float(mw_dir.pvalue)},
                   "direct_zero_shot": dir27, "retrained_blood_cv": {"mean_auc": obs_bl, "sd_auc": obs_sd, "null_sets": CFG["NULL_SETS"], "null_mean_auc": float(np.mean(nulls)), "empirical_p": emp_p}}, f, indent=2)
    plot_roc(y_bl, sc27, f"Aim 3 ({track_name}): PBMC (GSE27383)", os.path.join(OUT, f"roc_aim3_{track_name}.png"), ("Directional Score", dir_sc, dir_auc))

    omap = {"GA_SVM_Single": (ga_m, ga_sd, max_freq), "GA_SVM_Ensemble": (ga_m, ga_sd, max_freq), "L2_Ridge": (r_m, r_sd, np.nan), "ElasticNet": (e_m, e_sd, np.nan)}
    for m in MODEL_NAMES:
        master_rows.append({"track": track_name, "model": m, "aim1_outer_auc": omap[m][0], "aim1_outer_sd": omap[m][1], "max_feat_freq": omap[m][2],
                            "aim2_21138_auc": ext21[m]["auc"], "aim2_21138_ci_low": ext21[m]["ci_low"], "aim2_21138_ci_high": ext21[m]["ci_high"],
                            "aim2_21138_or": ext21[m]["logistic_regression"]["or_score_z"], "aim2_21138_or_p": ext21[m]["logistic_regression"]["p_value"],
                            "aim2_53987_auc": ext53[m]["auc"] if ext53 else np.nan,
                            "aim3_27383_direct_auc": dir27[m]["auc"], "aim3_27383_ci_low": dir27[m]["ci_low"], "aim3_27383_ci_high": dir27[m]["ci_high"]})
    log(f"[{track_name}] Done | GSE21138: " + " | ".join(f"{m}={ext21[m]['auc']:.4f}" for m in MODEL_NAMES))


# ==============================================================================
# F. Execute All 4 Tracks & Package
# ==============================================================================
for tname, cohs, ftype, fmeta, ph, st, wf, pldf in [
    ("4A_Single_CNS_Pathway", ["GSE17612"], "pathway", folds_s, ph_s, strat_s, w_s_full, pools_s_df),
    ("4B_Single_Clean_Gene", ["GSE17612"], "gene", folds_s, ph_s, strat_s, w_s_full, pools_s_df),
    ("4C_Dual_CNS_Pathway", ["GSE17612", "GSE53987"], "pathway", folds_d, ph_d, strat_d, w_d_full, pools_d_df),
    ("4D_Dual_Clean_Gene", ["GSE17612", "GSE53987"], "gene", folds_d, ph_d, strat_d, w_d_full, pools_d_df),
]:
    run_track_v4(tname, cohs, ftype, fmeta, ph, st, wf, pldf)

pd.DataFrame(master_rows).to_csv(os.path.join(OUT, "master_comparison_v4.csv"), index=False)
shutil.make_archive("/content/out_v4", "zip", OUT)
log("Packaged /content/out_v4.zip")
print("DONE", flush=True)
