# 思覺失調症前額葉基因表現特徵與活體血液轉譯潛力分析（第五組）

本專案使用死後人類大腦前額葉皮質（PFC）微陣列轉錄體資料（發現集 `GSE17612` + `GSE53987`, $n=85$；外部驗證集 `GSE21138`, $n=59$；活體周邊血 `GSE27383`, $n=72$），透過 **IPW 臨床干擾加權**、**CNS 腦神經路徑聚合（`singscore`）** 與 **K-Fold 交互驗證**，比較 **ElasticNet** 與 **GA-SVM** 的跨腦庫泛化能力與活體血液轉譯極限。

---

## 組員快速閱讀順序（建議從這裡看起）

1. **看完整圖文報告**：
   - 直接開啟 [`report_v4.html`](report_v4.html)（單一獨立網頁檔，內含流程圖、SHAP 解釋、`clusterProfiler` 富集、ROC 曲線、蒙地卡羅模擬與 Mistry QC 稽核），或閱讀原始碼 [`report_v4.qmd`](report_v4.qmd)。
2. **看精簡好懂版核心程式**（推薦先看這支）：
   - [`analysis/run_simple_4C.py`](analysis/run_simple_4C.py)：約 170 行、附完整中文註解，保留表現最好的 **Track 4C（雙腦庫 + 200 條 CNS 路徑）+ IPW 防作弊加權 + Repeated 5-Fold CV + ElasticNet & GA-SVM**，適合快速理解演算法邏輯與本機重現。
3. **看完整實驗與補充驗證程式**（進階查閱）：
   - 前處理與批次檢查：[`analysis/rma_preprocess.R`](analysis/rma_preprocess.R)、[`analysis/cel_scandate_probe.py`](analysis/cel_scandate_probe.py)
   - 完整四軌道（4A–4D）主流程：[`analysis/run_pipeline_v4.py`](analysis/run_pipeline_v4.py)、[`analysis/limma_ipw_v4.R`](analysis/limma_ipw_v4.R)
   - 蒙地卡羅置換／學習曲線模擬：[`analysis/run_monte_carlo_v4.py`](analysis/run_monte_carlo_v4.py)
   - 跨腦庫品質稽核（ScanDate / IAC 離群值 / Age-pH 重疊）：[`analysis/run_qc_audit_v4.R`](analysis/run_qc_audit_v4.R)、[`analysis/run_iac_sensitivity_v4.R`](analysis/run_iac_sensitivity_v4.R)、[`analysis/run_posthoc_confound_audit_v4.R`](analysis/run_posthoc_confound_audit_v4.R)

---

## 核心結果摘要（Track 4C：雙腦庫聯合 + CNS 路徑）

| 模型 | 外部大腦驗證 `GSE21138` AUC | 萬次蒙地卡羅單尾 $p$ 值 | 備註 |
|---|---:|---:|---|
| **`ElasticNet`** | **`0.6874`** (95% CI: `0.538–0.816`) | `0.0069` | 全場最佳，納入多基因微效應 |
| **`L2_Ridge`** | `0.6356` | `0.0408` | 基準線性模型 |
| **`GA_SVM_Ensemble`** | `0.6310` | `0.0459` | 基因演算法精簡特徵集成 |

---

## 資料夾結構說明

- `analysis/output_v4/`：`v4` 最新正式數據（`master_comparison_v4.csv`、ROC 圖、SHAP 圖、蒙地卡羅模擬圖、Mistry QC 稽核表）。
- `analysis/output/`、`output_v2/`、`output_v3/` 與 `analysis/archive/`：歷史改版留存紀錄，閱讀報告不需進入這些資料夾。
