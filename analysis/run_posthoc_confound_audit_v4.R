# Post-hoc Confounder Overlap Audit (Age & pH sensitivity in Discovery Cohorts)
out_dir <- "C:/Users/laiweicheng/.gemini/antigravity/scratch/personal-hub/schizophrenia-ga-svm/analysis/output_v4"

e17 <- read.csv(file.path(out_dir, "clean_expr_GSE17612.csv"), row.names = 1, check.names = FALSE)
p17 <- read.csv(file.path(out_dir, "phenotype_clean_GSE17612.csv"), row.names = 1, check.names = FALSE)
e53 <- read.csv(file.path(out_dir, "clean_expr_GSE53987.csv"), row.names = 1, check.names = FALSE)
p53 <- read.csv(file.path(out_dir, "phenotype_clean_GSE53987.csv"), row.names = 1, check.names = FALSE)

m17 <- as.matrix(e17[, rownames(p17), drop = FALSE])
m53 <- as.matrix(e53[, rownames(p53), drop = FALSE])

# Compute Pearson r and p-value against pH and age across all 12,483 clean genes
cor_p <- function(mat, vec) {
  r <- apply(mat, 1, function(x) cor(x, vec, use = "complete.obs"))
  n <- sum(!is.na(vec))
  tval <- r * sqrt((n - 2) / pmax(1e-12, 1 - r^2))
  pval <- 2 * pt(-abs(tval), df = n - 2)
  fdr <- p.adjust(pval, method = "BH")
  data.frame(r = r, p = pval, fdr = fdr)
}

ph17 <- cor_p(m17, p17$pH)
ag17 <- cor_p(m17, p17$age)
ph53 <- cor_p(m53, p53$pH)
ag53 <- cor_p(m53, p53$age)

cat(sprintf("All 12483 clean genes FDR<0.1: GSE17612 pH=%d, age=%d | GSE53987 pH=%d, age=%d\n",
            sum(ph17$fdr < 0.1), sum(ag17$fdr < 0.1), sum(ph53$fdr < 0.1), sum(ag53$fdr < 0.1)))

fm4d <- read.csv(file.path(out_dir, "final_model_4D_Dual_Clean_Gene.csv"), stringsAsFactors = FALSE)
genes4d <- unique(fm4d$feature)
audit_df <- data.frame(
  gene = genes4d,
  r_pH_17612 = ph17[genes4d, "r"], fdr_pH_17612 = ph17[genes4d, "fdr"],
  r_age_17612 = ag17[genes4d, "r"], fdr_age_17612 = ag17[genes4d, "fdr"],
  r_pH_53987 = ph53[genes4d, "r"], fdr_pH_53987 = ph53[genes4d, "fdr"],
  r_age_53987 = ag53[genes4d, "r"], fdr_age_53987 = ag53[genes4d, "fdr"]
)
audit_df$any_confound_fdr_lt_01 <- with(audit_df,
  fdr_pH_17612 < 0.1 | fdr_age_17612 < 0.1 | fdr_pH_53987 < 0.1 | fdr_age_53987 < 0.1)
write.csv(audit_df, file.path(out_dir, "qc_posthoc_confound_4D_v4.csv"), row.names = FALSE)
cat(sprintf("4D final unique genes=%d | confounded (FDR<0.1 in either discovery cohort)=%d\n",
            nrow(audit_df), sum(audit_df$any_confound_fdr_lt_01)))
print(audit_df[audit_df$any_confound_fdr_lt_01, c("gene", "fdr_pH_17612", "fdr_age_17612", "fdr_pH_53987", "fdr_age_53987")])
