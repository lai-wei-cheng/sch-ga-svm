"""Monte Carlo Simulations for v4:
1) 10,000-iteration Monte Carlo Label-Permutation Null Test for GSE21138 External AUCs.
2) 200-rep Parametric Monte Carlo Simulation: Sample Size (n=50..500) x pH Confound Control (Naive vs OLS Residual vs IPW).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_v4")
os.makedirs(OUT, exist_ok=True)


# ==============================================================================
# Part 1: 10,000-Iteration Monte Carlo Permutation Null Test (GSE21138: 30 vs 29)
# ==============================================================================
def run_mc_permutation(n_iter: int = 10000):
    rng = np.random.default_rng(SEED)
    n1, n0 = 30, 29
    n_tot = n1 + n0
    scores_dummy = np.arange(n_tot, dtype=float)  # continuous rank-equivalent scores
    y_base = np.array([1] * n1 + [0] * n0)

    null_aucs = np.empty(n_iter, dtype=float)
    for b in range(n_iter):
        y_perm = rng.permutation(y_base)
        null_aucs[b] = roc_auc_score(y_perm, scores_dummy)

    obs_models = [
        ("4C_Dual_CNS_Pathway", "GA_SVM_Single", 0.6230),
        ("4C_Dual_CNS_Pathway", "GA_SVM_Ensemble", 0.6310),
        ("4C_Dual_CNS_Pathway", "L2_Ridge", 0.6356),
        ("4C_Dual_CNS_Pathway", "ElasticNet", 0.6874),
        ("4D_Dual_Clean_Gene", "GA_SVM_Ensemble", 0.6207),
        ("4D_Dual_Clean_Gene", "ElasticNet", 0.6161),
    ]
    rows = []
    for track, model, auc_obs in obs_models:
        mc_p_one = float((np.sum(null_aucs >= auc_obs) + 1) / (n_iter + 1))
        mc_p_two = float((np.sum(np.abs(null_aucs - 0.5) >= abs(auc_obs - 0.5)) + 1) / (n_iter + 1))
        rows.append(
            {
                "track": track,
                "model": model,
                "observed_auc": auc_obs,
                "null_mean": float(np.mean(null_aucs)),
                "null_sd": float(np.std(null_aucs, ddof=1)),
                "null_p95": float(np.percentile(null_aucs, 95)),
                "mc_p_one_sided": mc_p_one,
                "mc_p_two_sided": mc_p_two,
                "n_iter": n_iter,
            }
        )
    df_perm = pd.DataFrame(rows)
    df_perm.to_csv(os.path.join(OUT, "monte_carlo_permutation_v4.csv"), index=False)
    print("=== Part 1: Monte Carlo Permutation Null (B=10,000, n=30 vs 29) ===")
    print(df_perm.to_string(index=False))
    return null_aucs, df_perm


# ==============================================================================
# Part 2: Parametric Monte Carlo Simulation (Sample Size x pH Confound Control)
# ==============================================================================
def simulate_cohort(rng, n_samples, p_feat, beta_true, gamma_ph, ph_shift, batch_sd=0.35):
    n1 = n_samples // 2
    n0 = n_samples - n1
    y = np.array([1] * n1 + [0] * n0, dtype=int)
    # pH: lower in cases when ph_shift > 0 (e.g. GSE17612 has -pH AUC ~0.85)
    ph = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    ph[y == 1] -= ph_shift
    ph = (ph - ph.mean()) / (ph.std() + 1e-8)

    # Polygenic disease signal + pH transcriptional effect + correlated noise
    X = rng.normal(0.0, 1.0, size=(n_samples, p_feat))
    X += np.outer(y - 0.5, beta_true)
    X += np.outer(ph, gamma_ph)
    # Add cohort-level random shift/noise per feature
    X += rng.normal(0.0, batch_sd, size=(1, p_feat))
    # Independent per-cohort z-score
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    return X, y, ph


def compute_ipw_1d(y, ph):
    lr = LogisticRegression(C=0.5, max_iter=500).fit(ph.reshape(-1, 1), y)
    p_hat = np.clip(lr.predict_proba(ph.reshape(-1, 1))[:, 1], 0.05, 0.95)
    p_bar = np.mean(y)
    w = np.clip(np.where(y == 1, p_bar / p_hat, (1.0 - p_bar) / (1.0 - p_hat)), 0.25, 4.0)
    w[y == 1] *= (len(y) / 2.0) / w[y == 1].sum()
    w[y == 0] *= (len(y) / 2.0) / w[y == 0].sum()
    return w


def run_mc_parametric(n_reps: int = 200):
    rng = np.random.default_rng(SEED)
    p_feat = 200
    n_causal = 30
    n_ext = 59

    # Fixed sparse polygenic true signal + strong pH effect on 50% of features
    beta_true = np.zeros(p_feat)
    beta_true[:n_causal] = rng.choice([-1.0, 1.0], size=n_causal) * rng.uniform(0.18, 0.30, size=n_causal)
    gamma_ph = rng.normal(0.0, 0.35, size=p_feat)

    sample_sizes = [50, 85, 150, 300, 500]
    methods = ["Naive (No Control)", "OLS Residual (v3-like)", "Stabilized IPW (v4)"]
    records = []

    for n_tr in sample_sizes:
        # Discovery has strong pH imbalance (ph_shift=1.4 -> -pH AUC ~ 0.84)
        # External validation is pH-balanced (ph_shift=0.2 -> -pH AUC ~ 0.56)
        res_ext = {m: [] for m in methods}
        res_int = {m: [] for m in methods}

        for rep in range(n_reps):
            X_tr, y_tr, ph_tr = simulate_cohort(rng, n_tr, p_feat, beta_true, gamma_ph, ph_shift=1.4, batch_sd=0.30)
            X_ex, y_ex, ph_ex = simulate_cohort(rng, n_ext, p_feat, beta_true, gamma_ph, ph_shift=0.2, batch_sd=0.30)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)

            # 1. Naive
            int_aucs = []
            for ti, vi in skf.split(X_tr, y_tr):
                sc = StandardScaler().fit(X_tr[ti])
                clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc.transform(X_tr[ti]), y_tr[ti])
                int_aucs.append(roc_auc_score(y_tr[vi], clf.decision_function(sc.transform(X_tr[vi]))))
            sc_full = StandardScaler().fit(X_tr)
            clf_full = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc_full.transform(X_tr), y_tr)
            res_int["Naive (No Control)"].append(np.mean(int_aucs))
            res_ext["Naive (No Control)"].append(roc_auc_score(y_ex, clf_full.decision_function(sc_full.transform(X_ex))))

            # 2. OLS Residual (jointly fit y + ph on train, subtract beta_ph * ph)
            int_aucs_ols = []
            for ti, vi in skf.split(X_tr, y_tr):
                D = np.column_stack([np.ones(len(ti)), y_tr[ti] - y_tr[ti].mean(), ph_tr[ti] - ph_tr[ti].mean()])
                B, _, _, _ = np.linalg.lstsq(D, X_tr[ti], rcond=None)
                beta_ph = B[2, :]
                X_ti_res = X_tr[ti] - np.outer(ph_tr[ti] - ph_tr[ti].mean(), beta_ph)
                X_vi_res = X_tr[vi] - np.outer(ph_tr[vi] - ph_tr[ti].mean(), beta_ph)
                sc = StandardScaler().fit(X_ti_res)
                clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc.transform(X_ti_res), y_tr[ti])
                int_aucs_ols.append(roc_auc_score(y_tr[vi], clf.decision_function(sc.transform(X_vi_res))))
            D_f = np.column_stack([np.ones(n_tr), y_tr - y_tr.mean(), ph_tr - ph_tr.mean()])
            B_f, _, _, _ = np.linalg.lstsq(D_f, X_tr, rcond=None)
            beta_ph_f = B_f[2, :]
            X_tr_res = X_tr - np.outer(ph_tr - ph_tr.mean(), beta_ph_f)
            X_ex_res = X_ex - np.outer(ph_ex - ph_ex.mean(), beta_ph_f)
            sc_ols = StandardScaler().fit(X_tr_res)
            clf_ols = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc_ols.transform(X_tr_res), y_tr)
            res_int["OLS Residual (v3-like)"].append(np.mean(int_aucs_ols))
            res_ext["OLS Residual (v3-like)"].append(roc_auc_score(y_ex, clf_ols.decision_function(sc_ols.transform(X_ex_res))))

            # 3. Stabilized IPW (v4)
            int_aucs_ipw = []
            for ti, vi in skf.split(X_tr, y_tr):
                w_ti = compute_ipw_1d(y_tr[ti], ph_tr[ti])
                sc = StandardScaler().fit(X_tr[ti])
                clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc.transform(X_tr[ti]), y_tr[ti], sample_weight=w_ti)
                int_aucs_ipw.append(roc_auc_score(y_tr[vi], clf.decision_function(sc.transform(X_tr[vi]))))
            w_f = compute_ipw_1d(y_tr, ph_tr)
            sc_ipw = StandardScaler().fit(X_tr)
            clf_ipw = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500).fit(sc_ipw.transform(X_tr), y_tr, sample_weight=w_f)
            res_int["Stabilized IPW (v4)"].append(np.mean(int_aucs_ipw))
            res_ext["Stabilized IPW (v4)"].append(roc_auc_score(y_ex, clf_ipw.decision_function(sc_ipw.transform(X_ex))))

        for m in methods:
            arr_e, arr_i = np.array(res_ext[m]), np.array(res_int[m])
            records.append(
                {
                    "n_train": n_tr,
                    "method": m,
                    "internal_cv_mean": float(arr_i.mean()),
                    "internal_cv_sd": float(arr_i.std(ddof=1)),
                    "external_auc_mean": float(arr_e.mean()),
                    "external_auc_sd": float(arr_e.std(ddof=1)),
                    "external_p05": float(np.percentile(arr_e, 5)),
                    "external_p95": float(np.percentile(arr_e, 95)),
                    "prob_auc_ge_065": float(np.mean(arr_e >= 0.65)),
                }
            )

    df_sim = pd.DataFrame(records)
    df_sim.to_csv(os.path.join(OUT, "monte_carlo_simulation_v4.csv"), index=False)
    print("\n=== Part 2: Parametric Monte Carlo Simulation (200 reps per cell) ===")
    print(df_sim.round(4).to_string(index=False))
    return df_sim


# ==============================================================================
# Part 3: Combined Visualization
# ==============================================================================
def plot_mc(null_aucs, df_perm, df_sim):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    p_ens = df_perm.loc[df_perm["model"] == "GA_SVM_Ensemble", "mc_p_one_sided"].iloc[0]
    p_enet = df_perm.loc[df_perm["model"] == "ElasticNet", "mc_p_one_sided"].iloc[0]

    # Left: Permutation Null
    ax = axes[0]
    ax.hist(null_aucs, bins=32, density=True, color="#b0c4de", edgecolor="#4a6fa5", alpha=0.85, label="Monte Carlo Null (B=10,000)")
    ax.axvline(0.50, color="black", linestyle="--", lw=1.2, label="Random Chance (0.500)")
    ax.axvline(0.6310, color="#1f77b4", linestyle="-", lw=2.2, label=f"4C GA-SVM Ensemble (0.631, p={p_ens:.4f})")
    ax.axvline(0.6874, color="#d62728", linestyle="-", lw=2.2, label=f"4C ElasticNet (0.687, p={p_enet:.4f})")
    ax.set_xlabel("External ROC-AUC on GSE21138 (n=30 vs 29)")
    ax.set_ylabel("Density")
    ax.set_title("A. Monte Carlo Label-Permutation Null Test")
    ax.legend(loc="upper left", fontsize=8.2)

    # Right: Learning Curve by Sample Size & Confound Control
    ax2 = axes[1]
    styles = {
        "Naive (No Control)": ("#7f7f7f", ":"),
        "OLS Residual (v3-like)": ("#ff7f0e", "--"),
        "Stabilized IPW (v4)": ("#2ca02c", "-"),
    }
    for m, (col, ls) in styles.items():
        sub = df_sim[df_sim["method"] == m]
        ax2.plot(sub["n_train"], sub["external_auc_mean"], marker="o", color=col, linestyle=ls, lw=2.2, label=m)
        ax2.fill_between(
            sub["n_train"],
            sub["external_auc_mean"] - sub["external_auc_sd"],
            sub["external_auc_mean"] + sub["external_auc_sd"],
            color=col,
            alpha=0.12,
        )
    # Mark empirical v4 points
    ax2.scatter([51, 85], [0.5460, 0.6874], color="#d62728", s=70, zorder=5, label="Observed v4 ElasticNet (n=51, n=85)")
    ax2.set_xlabel("Discovery Training Sample Size (n)")
    ax2.set_ylabel("External Validation ROC-AUC (Mean +/- 1 SD)")
    ax2.set_title("B. Parametric Monte Carlo: Sample Size & pH Control")
    ax2.set_ylim(0.45, 0.90)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    out_png = os.path.join(OUT, "monte_carlo_v4.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"\nSaved {out_png}")


if __name__ == "__main__":
    null_aucs, df_perm = run_mc_permutation(10000)
    df_sim = run_mc_parametric(200)
    plot_mc(null_aucs, df_perm, df_sim)
    print("MONTE_CARLO_DONE")
