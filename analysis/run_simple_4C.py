"""
思覺失調症前額葉轉錄體分析 — 極簡核心版（Track 4C：雙腦庫 + CNS 路徑 + IPW + K-Fold + ElasticNet & GA-SVM）
====================================================================================================
設計目標：
  保留 v4 表現最佳且方法最嚴謹的核心流程，移除對照支線（4A/4B/4D）與多餘輔助分析，
  讓組員只要讀這支約 170 行的程式，就能看懂完整邏輯：
    1. 讀取雙發現腦庫（GSE17612 n=51 + GSE53987 n=34，合計 85 人）與 200 條 CNS 腦神經路徑
    2. compute_ipw()：針對 age, sex, pH, PMI 計算逆機率權重，防止模型偷看 pH 作弊
    3. compute_singscore()：將 12,483 個基因壓縮成 200 條神經路徑分數（消除跨實驗室尺度落差）
    4. Repeated Stratified K-Fold 交互驗證：只在發現集內部做 5-Fold CV（不混入外部測試庫以防批次洩漏）
    5. 訓練兩個核心模型：ElasticNet（全路徑加權基準）與 GA-SVM（基因演算法挑 5~20 條關鍵路徑）
"""
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output_v4")


# ==============================================================================
# 1. 核心輔助函式：IPW 防作弊加權 & singscore 路徑分數
# ==============================================================================
def compute_ipw(y_vec: np.ndarray, pheno_df: pd.DataFrame, covs=("age", "sex", "pH", "PMI")) -> np.ndarray:
    """依據臨床共變項估算傾向分數，給予『逆流樣本』較高權重，迫使模型不依賴 pH/PMI 作弊。"""
    y_vec = np.asarray(y_vec, dtype=int)
    cols = [
        (pheno_df[c].values.astype(float) - pheno_df[c].mean()) / pheno_df[c].std()
        for c in covs
        if c in pheno_df.columns and pheno_df[c].std() > 1e-8 and not pheno_df[c].isna().any()
    ]
    if not cols or len(np.unique(y_vec)) < 2:
        return np.ones(len(y_vec), dtype=float)

    X_cov = np.column_stack(cols)
    p_hat = np.clip(LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(X_cov, y_vec).predict_proba(X_cov)[:, 1], 0.05, 0.95)
    p_bar = float(np.mean(y_vec))
    w = np.clip(np.where(y_vec == 1, p_bar / p_hat, (1.0 - p_bar) / (1.0 - p_hat)), 0.25, 4.0)
    for cls in (1, 0):
        msk = y_vec == cls
        if msk.sum() > 0:
            w[msk] *= (len(y_vec) / 2.0) / np.sum(w[msk])
    return w


def compute_singscore(expr_df: pd.DataFrame, pw_idx_map: dict) -> pd.DataFrame:
    """將單一樣本內所有基因依表現量排序，計算每條 CNS 路徑的平均相對排名（範圍約 -0.5 ~ +0.5）。"""
    vals = expr_df.values
    n_genes = vals.shape[1]
    ranks = np.apply_along_axis(lambda r: stats.rankdata(r, method="average"), 1, vals)
    mid = (n_genes + 1.0) / 2.0
    pws = list(pw_idx_map.keys())
    scores = np.column_stack([
        (ranks[:, pw_idx_map[pw]].mean(axis=1) - mid) / max(n_genes - len(pw_idx_map[pw]), 1)
        for pw in pws
    ])
    return pd.DataFrame(scores, index=expr_df.index, columns=pws)


def zscore_within_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """各自在單一腦庫內部做 Z-score 標準化，避免跨腦庫基準線差異混入。"""
    return (df - df.mean(axis=0)) / df.std(axis=0, ddof=0).replace(0, 1.0)


# ==============================================================================
# 2. 精簡版 GA-SVM（基因演算法挑選 5~20 條路徑 + 線性 SVM）
# ==============================================================================
def run_ga_svm(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, seed: int = SEED,
               pop_size: int = 24, n_gens: int = 15, min_feat: int = 5, max_feat: int = 20):
    """在訓練集內用 3-Fold 加權 AUC 當適應度，演化出最穩定且精簡的 CNS 路徑子集。"""
    rng = np.random.default_rng(seed)
    n_feat = X_tr.shape[1]
    cv_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cache = {}

    def fitness(mask: np.ndarray):
        key = mask.tobytes()
        if key in cache:
            return cache[key]
        idx = np.where(mask)[0]
        if len(idx) < min_feat or len(idx) > max_feat:
            return -1.0
        aucs = []
        for tr_i, va_i in cv_inner.split(X_tr, y_tr):
            clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="linear", C=0.05, random_state=seed))])
            clf.fit(X_tr[tr_i][:, idx], y_tr[tr_i], svm__sample_weight=w_tr[tr_i])
            aucs.append(roc_auc_score(y_tr[va_i], clf.decision_function(X_tr[va_i][:, idx]), sample_weight=w_tr[va_i]))
        score = float(np.mean(aucs) - 0.002 * len(idx))  # 微幅懲罰過多特徵，鼓勵精簡
        cache[key] = score
        return score

    # 初始化族群（每條染色體隨機選 8~16 條路徑）
    pop = []
    for _ in range(pop_size):
        m = np.zeros(n_feat, dtype=bool)
        m[rng.choice(n_feat, size=int(rng.integers(8, min(17, n_feat + 1))), replace=False)] = True
        pop.append(m)

    for _ in range(n_gens):
        fits = np.array([fitness(m) for m in pop])
        elite = [pop[i].copy() for i in np.argsort(fits)[::-1][:2]]  # 保留前 2 名菁英
        next_pop = list(elite)
        while len(next_pop) < pop_size:
            p1 = pop[max(rng.choice(pop_size, 3, replace=False), key=lambda i: fits[i])]
            p2 = pop[max(rng.choice(pop_size, 3, replace=False), key=lambda i: fits[i])]
            cx = rng.random(n_feat) < 0.5
            child = np.where(cx, p1, p2)
            mut = rng.random(n_feat) < (1.5 / n_feat)
            child = np.logical_xor(child, mut)
            if child.sum() < min_feat:
                child[rng.choice(np.where(~child)[0], min_feat - child.sum(), replace=False)] = True
            elif child.sum() > max_feat:
                child[rng.choice(np.where(child)[0], child.sum() - max_feat, replace=False)] = False
            next_pop.append(child)
        pop = next_pop

    best_mask = max(pop, key=fitness)
    best_idx = np.where(best_mask)[0]
    final_svm = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="linear", C=0.05, random_state=seed))])
    final_svm.fit(X_tr[:, best_idx], y_tr, svm__sample_weight=w_tr)
    return final_svm, best_idx


# ==============================================================================
# 3. 主流程：雙腦庫整合 -> K-Fold 交互驗證 -> 訓練 ElasticNet & GA-SVM
# ==============================================================================
def main():
    # 讀取兩個發現腦庫的表現矩陣（基因 x 樣本 -> 轉置為 樣本 x 基因）
    e17 = pd.read_csv(os.path.join(OUT_DIR, "clean_expr_GSE17612.csv"), index_col=0).T
    p17 = pd.read_csv(os.path.join(OUT_DIR, "phenotype_clean_GSE17612.csv"), index_col=0).loc[e17.index]
    e53 = pd.read_csv(os.path.join(OUT_DIR, "clean_expr_GSE53987.csv"), index_col=0).T
    p53 = pd.read_csv(os.path.join(OUT_DIR, "phenotype_clean_GSE53987.csv"), index_col=0).loc[e53.index]

    common_genes = sorted(set(e17.columns) & set(e53.columns))
    e17, e53 = e17[common_genes], e53[common_genes]
    gene_to_idx = {g: i for i, g in enumerate(common_genes)}

    # 讀取 200 條精選 CNS 腦神經路徑
    sel_pws = pd.read_csv(os.path.join(OUT_DIR, "cns_pathways_selected.csv"))["pathway"].tolist()
    msig = pd.read_csv(os.path.join(OUT_DIR, "cns_msigdb_raw.csv"))
    pw_idx_map = {}
    for pw in sel_pws:
        g_idx = [gene_to_idx[g] for g in msig.loc[msig["pathway"] == pw, "gene"] if g in gene_to_idx]
        if len(g_idx) >= 5:
            pw_idx_map[pw] = np.array(g_idx, dtype=int)

    # 計算樣本內路徑分數（singscore）並各自於腦庫內 Z-score 標準化
    X17 = zscore_within_cohort(compute_singscore(e17, pw_idx_map))
    X53 = zscore_within_cohort(compute_singscore(e53, pw_idx_map))
    w17 = compute_ipw(p17["diagnosis"].values, p17)
    w53 = compute_ipw(p53["diagnosis"].values, p53)

    X_disc = np.vstack([X17.values, X53.values])
    y_disc = np.concatenate([p17["diagnosis"].values, p53["diagnosis"].values]).astype(int)
    w_disc = np.concatenate([w17, w53])
    cohort_tag = np.array(["GSE17612"] * len(X17) + ["GSE53987"] * len(X53))
    pw_names = list(pw_idx_map.keys())
    print(f"[載入完成] 發現集 n={len(y_disc)} (GSE17612={len(X17)}, GSE53987={len(X53)}), 路徑特徵數={len(pw_names)}")

    # --- 發現集內部 5-Fold × 3 次重複交互驗證（依腦庫×診斷分層，不混入外部測試庫） ---
    strat_key = [f"{c}_{y}" for c, y in zip(cohort_tag, y_disc)]
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    en_aucs, ga_aucs = [], []
    for tr_idx, va_idx in rskf.split(X_disc, strat_key):
        # ElasticNet
        en = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.25, max_iter=1500, random_state=SEED)),
        ])
        en.fit(X_disc[tr_idx], y_disc[tr_idx], clf__sample_weight=w_disc[tr_idx])
        en_aucs.append(roc_auc_score(y_disc[va_idx], en.predict_proba(X_disc[va_idx])[:, 1]))

        # GA-SVM
        ga_model, ga_idx = run_ga_svm(X_disc[tr_idx], y_disc[tr_idx], w_disc[tr_idx], seed=SEED)
        ga_aucs.append(roc_auc_score(y_disc[va_idx], ga_model.decision_function(X_disc[va_idx][:, ga_idx])))

    print(f"[5-Fold×3 CV 內部交互驗證] ElasticNet AUC = {np.mean(en_aucs):.4f} ± {np.std(en_aucs):.4f}")
    print(f"[5-Fold×3 CV 內部交互驗證] GA-SVM     AUC = {np.mean(ga_aucs):.4f} ± {np.std(ga_aucs):.4f}")

    # --- 使用完整 85 人發現集訓練最終雙模型 ---
    final_en = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.25, max_iter=1500, random_state=SEED)),
    ])
    final_en.fit(X_disc, y_disc, clf__sample_weight=w_disc)
    final_ga, final_ga_idx = run_ga_svm(X_disc, y_disc, w_disc, seed=SEED)

    en_coef = pd.Series(final_en.named_steps["clf"].coef_[0], index=pw_names)
    top_en = en_coef[en_coef != 0].reindex(en_coef[en_coef != 0].abs().sort_values(ascending=False).index)
    print(f"[最終模型] ElasticNet 非零權重路徑={len(top_en)} 條（前 5 條：{list(top_en.index[:5])}）")
    print(f"[最終模型] GA-SVM 精選路徑={len(final_ga_idx)} 條：{[pw_names[i] for i in final_ga_idx]}")


if __name__ == "__main__":
    main()
